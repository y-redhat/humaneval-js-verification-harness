# v3/next_modules/metrics_v3.py — eval_r2.py 実出力スキーマに合わせた未実装 5 指標
#   指標: Planner Validity / Type Validation Rate / Specification Accuracy /
#         WHY Quality / Unknown Resolution (12 tid 主指標 + 3 tid 参考枠の分離集計)
# 設計原則: 既存 eval_r2.py / eval_v3.py は import しない (重い依存を触らない)。
#   入力は eval_r2.py が実際に吐くレコード (run_set の 'samples' / run_unknown の 'tasks')。
"""Five metrics layered on top of eval_r2.py's actual output schema.

Usage::

    from next_modules.metrics_v3 import augment_report, unknown_resolution
    report2 = augment_report(report)          # report は eval_r2.main() の dict (非破壊)
"""
from __future__ import annotations

import copy
import json
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    'MAIN_UNKNOWN_TIDS', 'REFERENCE_UNKNOWN_TIDS', 'ALL_UNKNOWN_TIDS',
    'UNSUPPORTED_TIDS', 'METRIC_NAMES',
    'unknown_split', 'planner_validity', 'type_validation_rate',
    'specification_accuracy', 'why_quality', 'unknown_resolution',
    'augment_report', 'metric_names',
]

# ---- unknown 評価の分離ルール (確定) ----
# 15 tid (build_planner_tasks.py:12-14) のうち、参考枠 3 tid を除いた 12 tid が主指標。
REFERENCE_UNKNOWN_TIDS: Tuple[str, ...] = ('average', 'sort_by_length', 'pick_keys')
MAIN_UNKNOWN_TIDS: Tuple[str, ...] = (
    'chunk', 'count_char', 'gcd', 'is_sorted', 'parse_csv', 'max_squares',
    'avg_pos', 'vowels_joined', 'sum_to_n_sq', 'buffer_to_hex',
    'get_query_param', 'sha256_hex',
)
ALL_UNKNOWN_TIDS: Tuple[str, ...] = tuple(sorted(set(MAIN_UNKNOWN_TIDS) | set(REFERENCE_UNKNOWN_TIDS)))

# eval_r2.py:13 — 正しい拒否と数える tid
UNSUPPORTED_TIDS = frozenset({'buffer_to_hex', 'get_query_param', 'sha256_hex'})

METRIC_NAMES: Tuple[str, ...] = ('planner_validity', 'type_validation_rate',
                                 'specification_accuracy', 'why_quality',
                                 'unknown_resolution')

_RE_WHY = re.compile(r'<WHY>(.*?)</WHY>', re.S | re.I)
_VALID_PLAN_WHY = ('ok', 'atom_plan(verified)')


def unknown_split(tids: Iterable[str]) -> Dict[str, object]:
    """12 tid 主指標 / 3 tid 参考枠に分離する。未知 tid は 'unassigned' に隔離する。"""
    given = list(dict.fromkeys(tids))
    main = [t for t in given if t in MAIN_UNKNOWN_TIDS]
    ref = [t for t in given if t in REFERENCE_UNKNOWN_TIDS]
    other = [t for t in given if t not in MAIN_UNKNOWN_TIDS and t not in REFERENCE_UNKNOWN_TIDS]
    return {'main': main, 'reference': ref, 'unassigned': other,
            'n_main': len(main), 'n_reference': len(ref),
            'expected_main': len(MAIN_UNKNOWN_TIDS),
            'expected_reference': len(REFERENCE_UNKNOWN_TIDS)}


# ---------------- 共通: レコード整形 ----------------
def _recs_of(report_set: Mapping[str, object]) -> List[dict]:
    """eval_r2 の set レコード列を取り出す ('samples' / 'tasks' の両方に対応)。"""
    for k in ('samples', 'tasks', 'records'):
        v = report_set.get(k)
        if isinstance(v, list):
            return [dict(x) for x in v]
    return []


def _attempts(rec: Mapping[str, object]) -> List[dict]:
    a = rec.get('attempts')
    return [dict(x) for x in a] if isinstance(a, list) else []


def _plan_whys(rec: Mapping[str, object]) -> List[str]:
    """engine の attempts から why_plan を全件集める (実行順 = 提出順)。"""
    out = []
    for a in _attempts(rec):
        w = a.get('why_plan')
        if w:
            out.append(str(w))
    return out


def _last_why(rec: Mapping[str, object]) -> Optional[str]:
    ws = _plan_whys(rec)
    return ws[-1] if ws else None


def _prims(rec: Mapping[str, object]) -> List[str]:
    for k in ('final_prims', 'prims', 'planner_prims'):
        v = rec.get(k)
        if isinstance(v, list) and v:
            return [str(x) for x in v]
    for a in reversed(_attempts(rec)):
        v = a.get('plan')
        if isinstance(v, list) and v:
            return [str(x) for x in v]
    return []


def _has_plan(rec: Mapping[str, object]) -> bool:
    if _prims(rec):
        return True
    why = _last_why(rec)
    return why is not None and why not in ('no_plan', 'no_candidate')


def _round(x: float, n: int = 3) -> float:
    return round(x, n)


# ---------------- 1. Planner Validity ----------------
def planner_validity(records: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    """プランが「カタログ内 & 型検証通過」の割合。

    判定根拠は engine.validate_plan が返す why_plan ('ok' / 'atom_plan(verified)' /
    'catalog_miss:*' / 'type_mismatch:*')。attempts が無いレコードは
    final_prims/prims の有無で近似する（eval_r2.run_unknown のレコード形状に対応）。
    """
    n = valid = no_plan = catalog_miss = type_mismatch = 0
    reasons: Dict[str, int] = {}
    samples: List[dict] = []
    for rec in records:
        n += 1
        why = _last_why(rec)
        prims = _prims(rec)
        if why and why.startswith('catalog_miss'):
            catalog_miss += 1
            reasons['catalog_miss'] = reasons.get('catalog_miss', 0) + 1
            continue
        if why and why.startswith('type_mismatch'):
            type_mismatch += 1
            reasons['type_mismatch'] = reasons.get('type_mismatch', 0) + 1
            continue
        if why == 'no_plan' or (not prims and why is None):
            no_plan += 1
            reasons['no_plan'] = reasons.get('no_plan', 0) + 1
            continue
        if why in _VALID_PLAN_WHY or prims:
            valid += 1
            reasons['valid'] = reasons.get('valid', 0) + 1
            if len(samples) < 5:
                samples.append({'spec': str(rec.get('spec') or rec.get('tid') or '')[:60],
                                'prims': prims, 'why': why})
        else:
            no_plan += 1
            reasons['no_plan'] = reasons.get('no_plan', 0) + 1
    return {'n': n, 'valid': valid, 'rate': _round(valid / n) if n else None,
            'no_plan': no_plan, 'catalog_miss': catalog_miss,
            'type_mismatch': type_mismatch, 'by_reason': reasons, 'samples': samples}


# ---------------- 2. Type Validation Rate ----------------
def type_validation_rate(records: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    """プランが存在するレコードのうち、型チェーン検証を通過した割合。

    分母 = プラン有り (評価不能な行は分母から外し、欠測数を 'unscored' で報告)。
    """
    with_plan = passed = mismatch = unknown = unscored = 0
    mismatch_samples: List[str] = []
    for rec in records:
        if not _has_plan(rec):
            unscored += 1
            continue
        with_plan += 1
        whys = _plan_whys(rec)
        if not whys:
            unknown += 1          # attempts が無い (run_unknown 形状) → 検証不能
            continue
        if any(w.startswith('type_mismatch') for w in whys):
            mismatch += 1
            if len(mismatch_samples) < 5:
                mismatch_samples.append(next(w for w in whys if w.startswith('type_mismatch')))
        elif any(w in _VALID_PLAN_WHY or w == 'ok' for w in whys):
            passed += 1
        else:
            unknown += 1
    return {'n_plans': with_plan, 'passed': passed, 'mismatch': mismatch,
            'unknown': unknown, 'unscored': unscored,
            'rate': _round(passed / with_plan) if with_plan else None,
            'mismatch_samples': mismatch_samples}


# ---------------- 3. Specification Accuracy ----------------
def specification_accuracy(records: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    """gold 原語集合との一致率 (eval_r2 の plan_ok を独立集計として再計算)。

    gold が無い行は分母から外し、欠測数を 'gold_missing' で報告する。
    """
    n = correct = wrong = gold_missing = 0
    by_len: Dict[str, List[int]] = {}
    for rec in records:
        gold = rec.get('gold')
        if gold is None or (isinstance(gold, list) and not gold):
            gold_missing += 1
            continue
        n += 1
        got = set(_prims(rec))
        ok = got == set(gold)
        correct += int(ok)
        wrong += int(not ok)
        bucket = '1' if len(gold) == 1 else ('2' if len(gold) == 2 else '3+')
        acc = by_len.setdefault(bucket, [0, 0])
        acc[0] += int(ok)
        acc[1] += 1
    return {'n': n, 'correct': correct, 'wrong': wrong, 'gold_missing': gold_missing,
            'rate': _round(correct / n) if n else None,
            'by_gold_len': {k: {'n': v[1], 'rate': _round(v[0] / v[1]) if v[1] else None}
                            for k, v in sorted(by_len.items())}}


# ---------------- 4. WHY Quality ----------------
def why_text_of(rec: Mapping[str, object]) -> Optional[str]:
    """レコードから WHY 文を取り出す。planner_raw / why / target の順に探す。"""
    for k in ('why', 'planner_raw', 'target'):
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            m = _RE_WHY.search(v)
            if m:
                return m.group(1).strip()
            if k == 'why':
                return v.strip()
    return None


def why_quality(records: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    """WHY の品質。3 段階の機械判定 (事前断定せず、内訳をそのまま出す)。

      present : <WHY> が在る (または why フィールドが在る)
      non_empty : 文が 20 文字以上
      grounded  : 計画中の原語を 1 つ以上名指ししている
    """
    n = present = non_empty = grounded = unscored = 0
    missing_samples: List[str] = []
    ungrounded_samples: List[str] = []
    for rec in records:
        n += 1
        txt = why_text_of(rec)
        if not txt:
            if len(missing_samples) < 5:
                missing_samples.append(str(rec.get('spec') or rec.get('tid') or '')[:60])
            continue
        present += 1
        if len(txt) >= 20:
            non_empty += 1
        prims = _prims(rec)
        low = txt.lower()
        if not prims:
            unscored += 1           # 計画が取得できない行は grounded を判定しない
        elif any(re.search(r'(?<![a-z0-9_])' + re.escape(p) + r'(?![a-z0-9_])', low)
                 for p in prims):
            grounded += 1
        elif len(ungrounded_samples) < 5:
            ungrounded_samples.append(str(rec.get('spec') or rec.get('tid') or '')[:60])
    denom = present - unscored
    return {'n': n, 'present': present, 'non_empty': non_empty, 'grounded': grounded,
            'unscored_grounding': unscored,
            'present_rate': _round(present / n) if n else None,
            'non_empty_rate': _round(non_empty / n) if n else None,
            'grounded_rate': _round(grounded / denom) if denom else None,
            'missing_samples': missing_samples, 'ungrounded_samples': ungrounded_samples}


# ---------------- 5. Unknown Resolution (12/3 分離) ----------------
def _resolved(rec: Mapping[str, object]) -> Tuple[bool, str]:
    """1 行の unknown を『解決したか』。eval_r2.run_unknown の数え方と同一。

    run_unknown のレコードは ok / solved / rejected を持つ
    (solved = ok or correct_rej)。ok を持たない形状でも正しく数える。
    """
    tid = str(rec.get('tid') or '')
    has_ok = 'ok' in rec and rec.get('ok') is not None
    ok = bool(rec.get('ok')) if has_ok else bool(rec.get('solved'))
    rej = bool(rec.get('rejected')) or rec.get('status') == 'UNSUPPORTED'
    correct_rej = rej and tid in UNSUPPORTED_TIDS
    if has_ok:
        if ok:
            return True, 'exec_success'
        if correct_rej:
            return True, 'correct_rejection'
        if rej:
            return False, 'wrong_rejection'
        return False, 'failed'
    # ok が無い形状: solved は既に correct_rej を織り込んでいる
    if ok:
        return True, 'exec_success'
    if rej:
        return False, 'wrong_rejection'
    return False, 'failed'


def unknown_resolution(records: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    """Unknown Resolution。主指標 12 tid / 参考枠 3 tid を必ず分けて返す。"""
    recs = [dict(r) for r in records]
    tids = [str(r.get('tid') or '') for r in recs]
    split = unknown_split(tids)
    by_tid: Dict[str, List[dict]] = {}
    for r in recs:
        by_tid.setdefault(str(r.get('tid') or ''), []).append(r)

    def block(rs: Sequence[Mapping[str, object]]) -> Dict[str, object]:
        n = len(rs)
        kinds: Dict[str, int] = {}
        solved = 0
        for r in rs:
            done, kind = _resolved(r)
            kinds[kind] = kinds.get(kind, 0) + 1
            solved += int(done)
        plan_ok = [r for r in rs if r.get('plan_ok') is not None]
        return {'n': n, 'resolved': solved,
                'rate': _round(solved / n) if n else None,
                'by_kind': kinds,
                'plan_accuracy': _round(sum(1 for r in plan_ok if r['plan_ok']) / len(plan_ok))
                if plan_ok else None,
                'tids': sorted({str(r.get('tid') or '') for r in rs})}

    main_recs = [r for r in recs if str(r.get('tid') or '') in MAIN_UNKNOWN_TIDS]
    ref_recs = [r for r in recs if str(r.get('tid') or '') in REFERENCE_UNKNOWN_TIDS]
    other = [r for r in recs
             if str(r.get('tid') or '') not in MAIN_UNKNOWN_TIDS
             and str(r.get('tid') or '') not in REFERENCE_UNKNOWN_TIDS]
    out = block(recs)
    out['main'] = block(main_recs)
    out['reference'] = block(ref_recs)
    out['unassigned'] = block(other)
    out['split'] = split
    out['per_tid'] = {tid: block(rs) for tid, rs in sorted(by_tid.items())}
    out['expected_main_tids'] = list(MAIN_UNKNOWN_TIDS)
    out['expected_reference_tids'] = list(REFERENCE_UNKNOWN_TIDS)
    return out


# ---------------- レポート合成 (非破壊) ----------------
def _set_metrics(name: str, report_set: Mapping[str, object]) -> Dict[str, object]:
    recs = _recs_of(report_set)
    out: Dict[str, object] = {'n_records': len(recs)}
    if not recs:
        out['note'] = 'no record list in set (expected key: samples|tasks)'
        return out
    out['planner_validity'] = planner_validity(recs)
    out['type_validation_rate'] = type_validation_rate(recs)
    out['specification_accuracy'] = specification_accuracy(recs)
    out['why_quality'] = why_quality(recs)
    if name.startswith('unknown') or any('tid' in r for r in recs):
        out['unknown_resolution'] = unknown_resolution(recs)
    return out


def augment_report(report: Mapping[str, object]) -> Dict[str, object]:
    """eval_r2.main() の report に `metrics_v3` を足した新規 dict を返す (入力は不変)。"""
    out = copy.deepcopy(dict(report))
    sets = out.get('sets') or {}
    if isinstance(sets, dict):
        out['sets'] = {k: dict(v, metrics_v3=_set_metrics(k, v)) if isinstance(v, dict) else v
                       for k, v in sets.items()}
    out['metrics_v3'] = {'names': list(METRIC_NAMES),
                         'unknown_split': {'main': list(MAIN_UNKNOWN_TIDS),
                                           'reference': list(REFERENCE_UNKNOWN_TIDS)}}
    return out


def metric_names() -> List[str]:
    return list(METRIC_NAMES)


if __name__ == '__main__':      # pragma: no cover - 人手確認用
    demo = [{'tid': 'gcd', 'ok': True, 'solved': True, 'rejected': False, 'plan_ok': True,
             'prims': ['loop_iterate', 'modulo']},
            {'tid': 'average', 'ok': False, 'solved': False, 'rejected': True,
             'plan_ok': False, 'prims': []},
            {'tid': 'sha256_hex', 'ok': False, 'rejected': True, 'plan_ok': None, 'prims': []}]
    print(json.dumps(unknown_resolution(demo), ensure_ascii=False, indent=1))
