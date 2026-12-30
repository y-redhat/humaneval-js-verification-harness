# v3/next_modules/check_clean2_gates.py — data_clean2 用ゲート（読み取り専用・実行しない）
#   既存ファイルは一切変更しない。既定では data_clean1 の 3 ファイルを基線として監査し、
#   将来の data_clean2_*.jsonl は --data で追加して同じゲートを通す。
# ゲート:
#   G1 eval_hash_overlap   : normalize_spec 後の spec / composition_expr の SHA-256 が
#                            eval_hashes.json (1616) と1件でも一致したら不合格
#   G2 dangling_tail       : spec が機能語・冠詞等で不自然に切れている「可能性」をヒューリスティックに検出
#                            （監査対象。data_clean1 の実測値を基線とする）
#   G3 prims_over_max      : primitives が max_primitives=5 を超える行（engine.compose の TOO_COMPLEX 相当）
#   G4 nonreject_no_empty_io: 非 reject 行で io が空（validate_data_clean1 の既存ゲータと同義）
#   G5 schema              : 必須キー (spec/task/mode?) と task 語彙の検査
# 効果の事前断定はしない: G2 はヒューリスティックのため、検出行は必ずサンプルを付けて人手レビューする。
"""Read-only gate checks for data_clean2 (audits data_clean1 as baseline by default).

Usage::

    python check_clean2_gates.py                       # data_clean1 3ファイルを基線監査
    python check_clean2_gates.py --data <new.jsonl>    # 将来の data_clean2 を監査
    python check_clean2_gates.py --json out.json       # 結果を JSON 保存
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
sys.path.insert(0, str(HERE))

from feedback_to_train import load_eval_hashes, normalize_spec   # noqa: E402

DEFAULT_TARGETS = [
    V3 / 'data_clean1' / 'data_clean1_fix.jsonl',
    V3 / 'data_clean1' / 'data_clean1_aug.jsonl',
    V3 / 'data_clean1' / 'data_clean1_aug_io.jsonl',
]
MAX_PRIMITIVES = 5                     # engine.py:19 と同値
MAX_SAMPLES = 10                       # 監査報告のサンプル上限
TASKS = ('known', 'think', 'why', 'reject')

# ---- G2 dangling_tail ヒューリスティック ------------------------------------
# 「文末が機能語・冠詞・接続詞等で終わっている」→ 切り詰めの可能性。
#   -文末単語が FUNCTION_TAIL（apply/then/return/...）なら強く疑う
#   - 文末が冠詞・前置詞・接続詞（a/the/to/...）なら弱く疑う（FP 多め）
# 偽陽性 (FP) の既知型: "the letter a" のような「文末が a で正しい」用例。
#   → SUSPECT_SINGLE で区別し、FP-疑いとして別カウントする。
FUNCTION_TAIL = {
    'apply', 'then', 'first', 'next', 'using', 'given', 'with', 'without',
    'into', 'onto', 'return', 'returns', 'make', 'create', 'write', 'implement',
    'produce', 'generate', 'handle', 'ensure', 'following', 'based', 'using',
}
WEAK_TAIL = {'a', 'an', 'the', 'to', 'of', 'in', 'on', 'for', 'and', 'or', 'is',
             'are', 'be', 'as', 'that', 'this', 'it', 'i', 'we', 'you', 'my', 'your'}
# FP-疑い: 単語1文字/不定冠詞で終わっており、直前が「冠詞+名詞」構造に見える場合
# (例: "the letter a")。実運用では人手レビューの優先度を下げるための分類。
SINGLE_CHAR = {'a', 'i'}

_TOKEN = re.compile(r"[a-z0-9']+")


def load_rows(path) -> List[dict]:
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def gate_eval_hash(rows: Sequence[Mapping[str, object]], eval_hashes: set) -> Dict[str, object]:
    hits = []
    for i, r in enumerate(rows):
        for field in ('spec', 'composition_expr'):
            v = r.get(field)
            if not v:
                continue
            h = hashlib.sha256(normalize_spec(str(v)).encode('utf-8')).hexdigest()
            if h in eval_hashes:
                hits.append({'row': i, 'field': field, 'task': r.get('task'),
                             'spec': str(r.get('spec'))[:80]})
                break
    return {'name': 'G1_eval_hash_overlap', 'pass': not hits,
            'n_hits': len(hits), 'hits': hits[:MAX_SAMPLES],
            'eval_hashes_size': len(eval_hashes)}


def _tail_tokens(spec: str) -> List[str]:
    return _TOKEN.findall((spec or '').lower())


def gate_dangling_tail(rows: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    flagged: List[dict] = []
    fp_suspect: List[dict] = []
    n = 0
    for i, r in enumerate(rows):
        spec = str(r.get('spec') or '')
        if not spec.strip():
            continue
        n += 1
        toks = _tail_tokens(spec)
        if not toks:
            continue
        last = toks[-1]
        strong = last in FUNCTION_TAIL
        weak = last in WEAK_TAIL
        if not (strong or weak):
            continue
        rec = {'row': i, 'task': r.get('task'), 'spec': spec,
               'last_token': last, 'strength': 'strong' if strong else 'weak'}
        if last in SINGLE_CHAR and len(toks) >= 3:
            # "the letter a" 型の FP 疑い (冠詞+名詞+単語1文字)
            rec['fp_suspect'] = True
            fp_suspect.append(rec)
        flagged.append(rec)
    strong_n = sum(1 for f in flagged if f['strength'] == 'strong')
    weak_n = len(flagged) - strong_n
    # G2 は監査ゲート: 強検出が0件なら pass、強検出があれば pass=False で人手レビュー要求
    return {'name': 'G2_dangling_tail', 'pass': strong_n == 0,
            'n_rows': n, 'n_flagged': len(flagged), 'n_strong': strong_n,
            'n_weak': weak_n, 'n_fp_suspect': len(fp_suspect),
            'fp_rate_suspect': round(len(fp_suspect) / len(flagged), 3) if flagged else None,
            'rate': round(len(flagged) / n, 4) if n else None,
            'samples_strong': [f for f in flagged if f['strength'] == 'strong'][:MAX_SAMPLES],
            'samples_weak': [f for f in flagged if f['strength'] == 'weak'][:MAX_SAMPLES],
            'samples_fp_suspect': fp_suspect[:MAX_SAMPLES],
            'note': 'heuristic: manual review required; FP type = article/letter ending'}


def gate_prims_over_max(rows: Sequence[Mapping[str, object]],
                        max_primitives: int = MAX_PRIMITIVES) -> Dict[str, object]:
    over = []
    n = 0
    for i, r in enumerate(rows):
        prims = r.get('primitives')
        if not isinstance(prims, list):
            continue
        n += 1
        if len(prims) > max_primitives:
            over.append({'row': i, 'task': r.get('task'), 'n_prims': len(prims),
                         'primitives': [str(p) for p in prims],
                         'spec': str(r.get('spec'))[:80]})
    return {'name': 'G3_prims_over_max', 'pass': not over, 'n_with_prims': n,
            'n_over': len(over), 'max_primitives': max_primitives,
            'samples': over[:MAX_SAMPLES]}


def gate_nonreject_empty_io(rows: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    bad = []
    for i, r in enumerate(rows):
        if r.get('task') == 'reject':
            continue
        if not str(r.get('io') or '').strip():
            bad.append({'row': i, 'task': r.get('task'), 'spec': str(r.get('spec'))[:80]})
    return {'name': 'G4_nonreject_no_empty_io', 'pass': not bad,
            'n_bad': len(bad), 'samples': bad[:MAX_SAMPLES]}


def gate_schema(rows: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    issues: List[dict] = []
    tasks_seen: Dict[str, int] = {}
    for i, r in enumerate(rows):
        if 'spec' not in r or not str(r.get('spec') or '').strip():
            issues.append({'row': i, 'why': 'empty_spec'})
        task = r.get('task')
        tasks_seen[str(task)] = tasks_seen.get(str(task), 0) + 1
        if task not in TASKS:
            issues.append({'row': i, 'why': f'unknown_task:{task}'})
        if task in ('known', 'think', 'why') and 'primitives' not in r:
            issues.append({'row': i, 'why': 'missing_primitives'})
        if task == 'why' and 'target' not in r:
            issues.append({'row': i, 'why': 'missing_target'})
    return {'name': 'G5_schema', 'pass': not issues,
            'n_issues': len(issues), 'by_task': tasks_seen,
            'samples': issues[:MAX_SAMPLES]}


GATES = (gate_eval_hash, gate_dangling_tail, gate_prims_over_max,
         gate_nonreject_empty_io, gate_schema)


def audit_file(path, eval_hashes: set, max_primitives: int = MAX_PRIMITIVES) -> Dict[str, object]:
    t0 = time.perf_counter()
    rows = load_rows(path)
    t_load = time.perf_counter() - t0
    results = []
    times = {}
    for g in GATES:
        t = time.perf_counter()
        if g is gate_eval_hash:
            res = g(rows, eval_hashes)
        elif g is gate_prims_over_max:
            res = g(rows, max_primitives)
        else:
            res = g(rows)
        times[res['name']] = round(time.perf_counter() - t, 4)
        results.append(res)
    return {'file': str(path), 'n_rows': len(rows),
            'load_sec': round(t_load, 4), 'gate_sec': times,
            'total_sec': round(time.perf_counter() - t0, 4),
            'all_pass': all(r['pass'] for r in results),
            'gates': results}


def audit(paths: Sequence[Path], eval_hashes_path=None,
          max_primitives: int = MAX_PRIMITIVES) -> Dict[str, object]:
    eval_hashes = load_eval_hashes(eval_hashes_path)
    t0 = time.perf_counter()
    files = [audit_file(p, eval_hashes, max_primitives) for p in paths]
    return {'n_files': len(files), 'eval_hashes_size': len(eval_hashes),
            'wall_sec': round(time.perf_counter() - t0, 4), 'files': files}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='data_clean2 ゲート監査 (読み取り専用)')
    ap.add_argument('--data', action='append', default=[],
                    help='監査対象 jsonl (複数指定可)。未指定時は data_clean1 3ファイル')
    ap.add_argument('--eval-hashes', default=None)
    ap.add_argument('--max-primitives', type=int, default=MAX_PRIMITIVES)
    ap.add_argument('--json', default=None, help='結果の JSON 出力先')
    a = ap.parse_args(list(argv) if argv is not None else None)
    paths = [Path(p) for p in a.data] if a.data else list(DEFAULT_TARGETS)
    rep = audit(paths, a.eval_hashes, a.max_primitives)
    if a.json:
        out = Path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    # 人間向け要約
    for f in rep['files']:
        print(f"== {Path(f['file']).name}  rows={f['n_rows']}  "
              f"all_pass={f['all_pass']}  total={f['total_sec']}s")
        for g in f['gates']:
            extra = ''
            if g['name'].startswith('G1'):
                extra = f" hits={g['n_hits']}"
            elif g['name'].startswith('G2'):
                extra = (f" flagged={g['n_flagged']} (strong={g['n_strong']} "
                         f"weak={g['n_weak']} fp_suspect={g['n_fp_suspect']})")
            elif g['name'].startswith('G3'):
                extra = f" over={g['n_over']}"
            elif g['name'].startswith('G4'):
                extra = f" bad={g['n_bad']}"
            elif g['name'].startswith('G5'):
                extra = f" issues={g['n_issues']} by_task={g['by_task']}"
            print(f"   [{('PASS' if g['pass'] else 'FAIL')}] {g['name']}{extra}  "
                  f"({f['gate_sec'].get(g['name'], '?')}s)")
    print(f"wall={rep['wall_sec']}s eval_hashes={rep['eval_hashes_size']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
