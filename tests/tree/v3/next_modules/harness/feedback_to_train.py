# v3/next_modules/feedback_to_train.py — cases/failures → 追加学習 JSONL の決定的生成
#   入力: v3/cases.jsonl (成功) / v3/failures.jsonl (失敗)
#   出力: data_clean1 と同一スキーマの行 (task = known / why / reject)
# 安全ゲート:
#   ① 正規化は validate_data_clean1.normalize_spec を **AST抽出して流用** (同モジュールは
#      import すると argparse+評価が走るため import できない。定義部だけを取り出す)。
#   ② data_clean1/eval_hashes.json の正規化 SHA-256 に一致する行は **必ず除外**。
#   ③ 非 reject 行の空 io は既存ゲータ nonreject_no_empty_io を守るため既定で書き込まない。
# 設計原則: 決定的 (乱数なし・時刻なし・ソート済み)。2 回実行してもバイト単位で同一。
"""Deterministic additional-training data builder with an eval-hash safety gate.

Usage::

    from next_modules.feedback_to_train import build_rows, load_eval_hashes, write_jsonl
    rows = build_rows()                       # ゲート通過後の行のみ
    write_jsonl(rows, 'next_modules/out.jsonl')
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    'V3_DIR', 'DEFAULT_CASES', 'DEFAULT_FAILURES', 'DEFAULT_EVAL_HASHES',
    'load_validator_functions', 'normalize_spec', 'compute_hash_key',
    'load_eval_hashes', 'hash_is_eval', 'build_rows', 'write_jsonl',
    'REJECT_TARGET', 'why_target', 'main',
]

V3_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CASES = V3_DIR / 'cases.jsonl'
DEFAULT_FAILURES = V3_DIR / 'failures.jsonl'
DEFAULT_EVAL_HASHES = V3_DIR / 'data_clean1' / 'eval_hashes.json'
VALIDATOR_PY = V3_DIR / 'data_clean1' / 'validate_data_clean1.py'

# validate_data_clean1.py:592-593 と同一の読み方 (dict の値を全てフラットに)
_FLAT_KEYS = ('normalize_spec', 'compute_hash_key', 'has_double_preamble',
              '_PREAMBLES', '_SECOND')

# data_clean1 の reject 行と同一テンプレート (build_planner_tasks.py:59-63 / 実データ確認済)
REJECT_TARGET = ('<PLAN> goal: unsupported required_capabilities: none '
                 'selected_primitives: none composition: none status: UNSUPPORTED </PLAN>')

# build_planner_tasks.py:42-47 と同一の WHY テンプレート
def why_for(prims: Sequence[str]) -> str:
    prims = list(prims)
    if len(prims) == 1:
        return f"{prims[0]} alone provides the required behavior, so no composition is needed."
    a, b = prims[0], prims[-1]
    return (f"{a} must run before {b} because {b} consumes the value {a} produces; "
            f"reversing the order would feed {b} the raw input instead of the prepared value.")


def why_target(prims: Sequence[str], caps: Sequence[str]) -> str:
    """build_planner_tasks.py:59-63 と同一の <PLAN> + <WHY> ターゲット。"""
    prims = list(prims)
    goal = prims[-1] if len(prims) == 1 else f'compose_{prims[0]}__{prims[-1]}'
    return ('<PLAN> goal: ' + goal + ' required_capabilities: ' + ', '.join(caps) +
            ' selected_primitives: ' + ', '.join(prims) +
            ' composition: ' + ' -> '.join(prims) +
            ' status: COMPOSABLE </PLAN> <WHY> ' + why_for(prims) + ' </WHY>')


# ---------------- validate_data_clean1.py からの定義抽出 (import しない) ----------------
def load_validator_functions(path=None, names: Sequence[str] = _FLAT_KEYS) -> Dict[str, object]:
    """validate_data_clean1.py から指定の定義だけを AST 抽出する。

    同モジュールはモジュールレベルで argparse / 評価 / sys.exit を実行するため
    `import validate_data_clean1` はできない。関数・代入文のノードだけを compile する。
    """
    p = Path(path) if path else VALIDATOR_PY
    src = p.read_text(encoding='utf-8')
    tree = ast.parse(src, filename=str(p))
    want = list(names)
    out: Dict[str, object] = {'re': re, 'hashlib': hashlib, 'json': json}
    for node in tree.body:
        hit = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in want:
                hit = node.name
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in want:
                    hit = t.id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in want:
                hit = node.target.id
        if hit is None:
            continue
        mod = ast.Module(body=[node], type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, str(p), 'exec'), out)   # noqa: S102 - 自前ソースの定義部のみ
    missing = [n for n in want if n not in out]
    if missing:
        raise KeyError(f'validate_data_clean1.py から定義を抽出できなかった: {missing}')
    return {n: out[n] for n in want}


_V = load_validator_functions()
normalize_spec = _V['normalize_spec']            # re.sub(r'\s+',' ', s.strip().lower())
compute_hash_key = _V['compute_hash_key']        # md5 % 10 分割
has_double_preamble = _V['has_double_preamble']


# ---------------- eval ハッシュ安全ゲート ----------------
def load_eval_hashes(path=None) -> set:
    """eval_hashes.json (ハッシュのみ) を flat な set にする。"""
    p = Path(path) if path else DEFAULT_EVAL_HASHES
    d = json.loads(p.read_text(encoding='utf-8'))
    if isinstance(d, dict):
        vals: List[str] = []
        for v in d.values():
            if isinstance(v, list):
                vals.extend(v)
            elif isinstance(v, str):
                vals.append(v)
        return set(vals)
    return set(d)


def hash_is_eval(spec: Optional[str], expr: Optional[str], eval_hashes: set) -> Tuple[bool, str]:
    """validate_data_clean1.py:596-597 と同一の照合 (spec / composition_expr の両方)。"""
    if spec:
        h = hashlib.sha256(normalize_spec(spec).encode('utf-8')).hexdigest()
        if h in eval_hashes:
            return True, 'spec'
    if expr:
        h = hashlib.sha256(normalize_spec(expr).encode('utf-8')).hexdigest()
        if h in eval_hashes:
            return True, 'composition_expr'
    return False, ''


def _load_jsonl(path) -> List[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    with open(p, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _io_from_catalog(prims: Sequence[str], catalog: Mapping[str, dict]) -> str:
    """単一原語の io をカタログ test_cases から決定的に組み立てる (実行しない)。

    旧 `tcs[:3]`（先頭 3 件のみ）と `tc["input"][0]`（第 1 引数のみ）の切り捨ては**撤廃**し、
    全テストケース・全引数を保持する（Section 2: 既定全量）。
    """
    if len(prims) != 1:
        return ''
    e = catalog.get(prims[0]) or {}
    tcs = e.get('test_cases') or []
    parts = []
    for tc in tcs:                                   # 全件（旧 [:3] 撤廃）
        args = tc.get('input')
        if isinstance(args, (list, tuple)):
            arg_s = ', '.join(str(a) for a in args)  # 全引数（旧 [0] のみ撤廃）
        else:
            arg_s = str(args)
        parts.append(f'{arg_s} => {tc.get("output")}')
    return ' ; '.join(parts)


def _row_key(r: Mapping[str, object]) -> Tuple[str, str, str, str]:
    return (normalize_spec(str(r.get('spec') or '')), str(r.get('task') or ''),
            str(r.get('target') or ''), str(r.get('io') or ''))


def build_rows(cases_path=None, failures_path=None, eval_hashes_path=None,
               catalog_path=None, exclude_paths: Sequence[str] = (),
               with_why: bool = True) -> Dict[str, object]:
    """追加学習行を決定的に生成する。

    戻り値: {'rows': [...], 'skipped': {...}, 'stats': {...}}
      - eval ハッシュ一致行は rows に一切入れない (安全ゲート②)
      - 既存 data_clean1 と正規化キーが重複する行も除外 (exclude_paths)
      - 非 reject 行で io が作れないものは rows に入れず 'needs_io' に数える (ゲータ③)
    """
    eval_hashes = load_eval_hashes(eval_hashes_path)
    cases = _load_jsonl(cases_path or DEFAULT_CASES)
    fails = _load_jsonl(failures_path or DEFAULT_FAILURES)
    catalog = {}
    cp = Path(catalog_path) if catalog_path else V3_DIR / 'catalog.json'
    if cp.exists():
        catalog = json.loads(cp.read_text(encoding='utf-8'))

    excluded_keys = set()
    for ep in exclude_paths:
        for r in _load_jsonl(ep):
            excluded_keys.add(_row_key(r))

    skipped: Dict[str, int] = {'eval_hash': 0, 'dup_existing': 0, 'dup_generated': 0,
                               'needs_io': 0, 'empty': 0}
    rows: List[dict] = []
    seen = set()

    def push(row: dict, has_io: bool) -> None:
        if not str(row.get('spec') or '').strip():
            skipped['empty'] += 1
            return
        hit, _where = hash_is_eval(row.get('spec'), row.get('target') or row.get('composition_expr'),
                                   eval_hashes)
        if hit:
            skipped['eval_hash'] += 1
            return
        k = _row_key(row)
        if k in excluded_keys:
            skipped['dup_existing'] += 1
            return
        if k in seen:
            skipped['dup_generated'] += 1
            return
        if not has_io and row.get('task') != 'reject':
            skipped['needs_io'] += 1
            return
        seen.add(k)
        rows.append(row)

    # ---- 成功ケース -> known (+ why) ----
    for c in cases:
        prims = list(c.get('primitive_sequence') or [])
        spec = str(c.get('task') or '')
        if not prims or not spec.strip():
            skipped['empty'] += 1
            continue
        mode = str((c.get('meta') or {}).get('mode') or 'FAST')
        io = _io_from_catalog(prims, catalog)
        tid = str(c.get('case_id') or '')
        base = {'spec': spec, 'io': io, 'primitives': prims, 'mode': mode, 'tid': tid}
        push(dict(base, task='known'), bool(io))
        if with_why:
            caps = list(c.get('required_capabilities') or [])
            push({'spec': spec, 'io': io, 'target': why_target(prims, caps),
                  'primitives': prims, 'task': 'why', 'mode': mode}, bool(io))

    # ---- 失敗ケース -> reject (correct_sequence があれば known 補正) ----
    for f in fails:
        spec = str(f.get('task') or '')
        if not spec.strip():
            skipped['empty'] += 1
            continue
        correct = f.get('correct_sequence') or []
        if correct:
            io = _io_from_catalog(correct, catalog)
            push({'spec': spec, 'io': io, 'primitives': list(correct),
                  'mode': 'FAST', 'tid': 'fb_' + hashlib.md5(spec.encode()).hexdigest()[:8],
                  'task': 'known'}, bool(io))
        else:
            # 恒等的でない attempted は使わない (失敗の答えにはできない)
            push({'spec': spec, 'io': '', 'target': REJECT_TARGET,
                  'primitives': [], 'task': 'reject'}, True)

    rows.sort(key=lambda r: (str(r.get('task')), normalize_spec(str(r.get('spec'))),
                             '>'.join(str(p) for p in (r.get('primitives') or [])),
                             str(r.get('tid') or '')))
    stats = {'n_cases': len(cases), 'n_failures': len(fails),
             'n_rows': len(rows),
             'by_task': {t: sum(1 for r in rows if r['task'] == t)
                         for t in sorted({r['task'] for r in rows})},
             'eval_hashes': len(eval_hashes)}
    return {'rows': rows, 'skipped': skipped, 'stats': stats}


def write_jsonl(rows: Iterable[Mapping[str, object]], path, allow_empty_io: bool = False) -> Dict[str, int]:
    """行を書き出す。非 reject の空 io は既定で拒否 (validate: nonreject_no_empty_io)。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = skip = 0
    with open(p, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            if not allow_empty_io and r.get('task') != 'reject' and not str(r.get('io') or '').strip():
                skip += 1
                continue
            f.write(json.dumps(dict(r), ensure_ascii=False, sort_keys=True) + '\n')
            n += 1
    return {'written': n, 'skipped_empty_io': skip}


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description='cases/failures -> 追加学習 JSONL (決定的)')
    ap.add_argument('--out', default=str(Path(__file__).parent / 'feedback_rows.jsonl'))
    ap.add_argument('--no-why', action='store_true')
    ap.add_argument('--allow-empty-io', action='store_true')
    ap.add_argument('--exclude-clean1', action='store_true',
                    help='data_clean1_{fix,aug}.jsonl と重複する行を除外')
    a = ap.parse_args(list(argv) if argv is not None else None)
    ex = []
    if a.exclude_clean1:
        d = V3_DIR / 'data_clean1'
        ex = [str(d / 'data_clean1_fix.jsonl'), str(d / 'data_clean1_aug.jsonl')]
    res = build_rows(with_why=not a.no_why, exclude_paths=ex)
    w = write_jsonl(res['rows'], a.out, allow_empty_io=a.allow_empty_io)
    print(json.dumps({'stats': res['stats'], 'skipped': res['skipped'], 'write': w,
                      'out': a.out}, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
