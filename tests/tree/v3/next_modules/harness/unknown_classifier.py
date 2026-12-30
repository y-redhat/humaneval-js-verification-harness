# v3/next_modules/unknown_classifier.py — unknown 診断器（5 分類 ＋ 既知・実行制約外）
#   入力: v3/router3.py:197-205 が返す特徴量辞書 (decision['features'])
#   出力: 7 ラベルのどれか + 根拠 + 互換モード
# 設計原則: 事前断定しない。閾値は router3.py の既定値をそのまま既定とし、
#   呼び出し側が差し替え可能。純粋関数（モデル・ファイルを一切読まない）。
"""Unknown / known diagnosis on top of the router feature dictionary.

Usage::

    from next_modules.unknown_classifier import classify
    out = classify(decision['features'])
    # {'label': 'unknown_composition', 'kind': 'unknown', 'mode': 'DEEP', ...}
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

__all__ = [
    'CLASS_KNOWN', 'CLASS_EXECUTION', 'UNKNOWN_CLASSES', 'ALL_LABELS',
    'ROUTER3_FEATURE_KEYS', 'Thresholds', 'classify', 'classify_many',
    'label_kind', 'mode_for_label', 'features_from_router3',
]

CLASS_KNOWN = 'known'
CLASS_EXECUTION = 'execution_constrained'

# ---- 5 分類 (unknown系) ----
CLASS_UNKNOWN_PRIMITIVE = 'unknown_primitive'          # 原語が見つからない (coverage=0)
CLASS_UNKNOWN_COMPOSITION = 'unknown_composition'      # 原語はあるが組み合わせ未知
CLASS_UNKNOWN_SPEC = 'unknown_specification'           # 仕様表現のずれ (pattern 弱い)
CLASS_UNKNOWN_DISTRIBUTION = 'unknown_distribution'    # モデル分布の不確実性 (entropy 高)
CLASS_UNKNOWN_AMBIGUOUS = 'unknown_ambiguous'          # 高一致×低確信 (2軸判定)

UNKNOWN_CLASSES: Tuple[str, ...] = (
    CLASS_UNKNOWN_PRIMITIVE, CLASS_UNKNOWN_COMPOSITION, CLASS_UNKNOWN_SPEC,
    CLASS_UNKNOWN_DISTRIBUTION, CLASS_UNKNOWN_AMBIGUOUS,
)
ALL_LABELS: Tuple[str, ...] = UNKNOWN_CLASSES + (CLASS_KNOWN, CLASS_EXECUTION)

# router3.py:198-205 の特徴量辞書キー (必須)。is_unknown は :205 で後付けされる。
ROUTER3_FEATURE_KEYS: Tuple[str, ...] = (
    'entropy', 'pattern_match', 'primitive_coverage', 'novelty',
    'composition_complexity', 'execution_failed', 'is_unknown',
    'agreement_ratio', 'confidence_score',
)

# router3.py:16-24 のしきい値既定値 (router_thresholds.json があれば上書きされる想定)
_HIGH_ENTROPY = 1.6
_MEDIUM_ENTROPY = 0.9
_HIGH_NOVELTY = 0.80
_HIGH_AGREEMENT = 0.80
_LOW_CONFIDENCE = 0.55
_PATTERN_THRESHOLD = 0.62
_MEDIUM_COMPLEXITY = 2
# router3.py:205 の unknown 判定
_UNKNOWN_PATTERN = 0.35
_UNKNOWN_NOVELTY = 0.70


class Thresholds:
    """router3.py と同名のしきい値を束ねる。値を変えれば A/B でそのまま比較できる。"""

    __slots__ = ('high_entropy', 'medium_entropy', 'high_novelty', 'high_agreement',
                 'low_confidence', 'pattern_threshold', 'medium_complexity',
                 'unknown_pattern', 'unknown_novelty')

    def __init__(self, **kw):
        self.high_entropy = kw.get('high_entropy', _HIGH_ENTROPY)
        self.medium_entropy = kw.get('medium_entropy', _MEDIUM_ENTROPY)
        self.high_novelty = kw.get('high_novelty', _HIGH_NOVELTY)
        self.high_agreement = kw.get('high_agreement', _HIGH_AGREEMENT)
        self.low_confidence = kw.get('low_confidence', _LOW_CONFIDENCE)
        self.pattern_threshold = kw.get('pattern_threshold', _PATTERN_THRESHOLD)
        self.medium_complexity = kw.get('medium_complexity', _MEDIUM_COMPLEXITY)
        self.unknown_pattern = kw.get('unknown_pattern', _UNKNOWN_PATTERN)
        self.unknown_novelty = kw.get('unknown_novelty', _UNKNOWN_NOVELTY)

    def as_dict(self) -> Dict[str, float]:
        return {k: getattr(self, k) for k in self.__slots__}


def features_from_router3(features: Mapping[str, object]) -> Dict[str, object]:
    """router3.py:197-205 の辞書を検証して正規化する。

    必須キーが無い場合は KeyError で列挙する（黙って 0 埋めしない）。
    `is_unknown` が未設定なら router3.py:205 の式で補う。
    """
    missing = [k for k in ROUTER3_FEATURE_KEYS if k not in features]
    # is_unknown は :205 で後付けされるため、無くても式から復元できる
    soft = {'is_unknown'}
    hard = [k for k in missing if k not in soft]
    if hard:
        raise KeyError(f'router3 features missing keys: {hard} '
                       f'(expected {list(ROUTER3_FEATURE_KEYS)})')
    f = {k: features[k] for k in ROUTER3_FEATURE_KEYS if k in features}
    for k in ('entropy', 'pattern_match', 'primitive_coverage', 'novelty',
              'composition_complexity', 'agreement_ratio', 'confidence_score'):
        f[k] = float(f.get(k, 0.0) or 0.0)
    f['execution_failed'] = bool(f.get('execution_failed', False))
    if 'is_unknown' not in f or f.get('is_unknown') is None:
        # router3.py:205 と同一式
        f['is_unknown'] = (f['pattern_match'] < _UNKNOWN_PATTERN
                           and f['novelty'] > _UNKNOWN_NOVELTY
                           and f['primitive_coverage'] < 1.0)
    else:
        f['is_unknown'] = bool(f['is_unknown'])
    return f


def _is_unknown_router3(f: Mapping[str, object], th: Thresholds) -> bool:
    """router3.py:205 の複合条件 (閾値差し替え対応)。"""
    return (float(f['pattern_match']) < th.unknown_pattern
            and float(f['novelty']) > th.unknown_novelty
            and float(f['primitive_coverage']) < 1.0)


def classify(features: Mapping[str, object], thresholds: Optional[Thresholds] = None) -> Dict[str, object]:
    """7 分類の診断器。ルール順は router3.select_reasoning_mode の優先順位に合わせる。

    判定順:
      1. router3 の unknown 複合条件 (pattern<0.35 & novelty>0.7 & coverage<1)
         -> coverage==0 なら unknown_primitive、そうでなければ unknown_composition
      2. execution_failed                      -> execution_constrained
      3. primitive_coverage < 1.0              -> unknown_composition
      4. entropy >= high_entropy               -> unknown_distribution
      5. novelty >= high_novelty               -> unknown_specification
      6. agreement>=high_agreement かつ confidence<=low_confidence -> unknown_ambiguous
      7. pattern_match < pattern_threshold     -> unknown_specification
      8. entropy >= medium_entropy             -> unknown_distribution
      9. それ以外                               -> known
    """
    th = thresholds or Thresholds()
    f = features_from_router3(features)
    label, why = _decide(f, th)
    return {
        'label': label,
        'kind': 'unknown' if label in UNKNOWN_CLASSES else
                ('execution' if label == CLASS_EXECUTION else 'known'),
        'mode': mode_for_label(label),
        'reason': why,
        'is_unknown': bool(f['is_unknown']),
        'thresholds': th.as_dict(),
        'features': {k: f[k] for k in ROUTER3_FEATURE_KEYS},
    }


def _decide(f: Mapping[str, object], th: Thresholds) -> Tuple[str, str]:
    coverage = float(f['primitive_coverage'])
    entropy = float(f['entropy'])
    novelty = float(f['novelty'])
    pattern = float(f['pattern_match'])
    agreement = float(f['agreement_ratio'])
    confidence = float(f['confidence_score'])

    # 1. router3.py:205 の unknown 判定を最優先 (router3.select_reasoning_mode と同じ順)
    if f['is_unknown'] or _is_unknown_router3(f, th):
        if coverage <= 0.0:
            return CLASS_UNKNOWN_PRIMITIVE, 'pattern<0.35 & novelty>0.7 & coverage=0'
        return CLASS_UNKNOWN_COMPOSITION, 'pattern<0.35 & novelty>0.7 & coverage<1'
    # 2. 実行制約 (環境要因。未知性とは分離して数える)
    if f['execution_failed']:
        return CLASS_EXECUTION, 'execution_failed'
    # 3. 原語被覆不足 (router3: coverage<1 -> DEEP)
    if coverage < 1.0:
        return CLASS_UNKNOWN_COMPOSITION, 'primitive_coverage<1'
    # 4. 分布の不確実性
    if entropy >= th.high_entropy:
        return CLASS_UNKNOWN_DISTRIBUTION, 'entropy>=high'
    # 5. 新規性が高い (既知語彙で書かれていない)
    if novelty >= th.high_novelty:
        return CLASS_UNKNOWN_SPEC, 'novelty>=high'
    # 6. 2軸判定: 高一致 × 低確信
    if agreement >= th.high_agreement and confidence <= th.low_confidence:
        return CLASS_UNKNOWN_AMBIGUOUS, 'high_agreement+low_confidence'
    # 7. パターン一致が弱い
    if pattern < th.pattern_threshold:
        return CLASS_UNKNOWN_SPEC, 'weak_pattern'
    # 8. 中程度のエントロピー
    if entropy >= th.medium_entropy:
        return CLASS_UNKNOWN_DISTRIBUTION, 'entropy>=medium'
    # 9. 既知
    return CLASS_KNOWN, 'default'


def classify_many(feature_dicts: Iterable[Mapping[str, object]],
                  thresholds: Optional[Thresholds] = None) -> Dict[str, object]:
    """一括診断。ラベル分布と根拠分布を返す（評価レポートにそのまま貼れる）。"""
    outs = [classify(f, thresholds) for f in feature_dicts]
    by_label: Dict[str, int] = {}
    by_reason: Dict[str, int] = {}
    by_mode: Dict[str, int] = {}
    for o in outs:
        by_label[o['label']] = by_label.get(o['label'], 0) + 1
        by_reason[o['reason']] = by_reason.get(o['reason'], 0) + 1
        by_mode[o['mode']] = by_mode.get(o['mode'], 0) + 1
    n = len(outs) or 1
    return {'n': len(outs), 'by_label': by_label, 'by_reason': by_reason,
            'by_mode': by_mode,
            'unknown_rate': round(sum(v for k, v in by_label.items()
                                      if k in UNKNOWN_CLASSES) / n, 3),
            'records': outs}


def label_kind(label: str) -> str:
    if label in UNKNOWN_CLASSES:
        return 'unknown'
    if label == CLASS_EXECUTION:
        return 'execution'
    if label == CLASS_KNOWN:
        return 'known'
    raise KeyError(f'unknown label: {label!r}')


def mode_for_label(label: str) -> str:
    """ラベル -> 互換モード (router3 のモード選択と矛盾しないようにする)。

    unknown 系 / 実行制約は DEEP、known のうち弱パターン系は FAST、
    ambiguous(高一致低確信) は router3 と同じく PLAN。
    """
    if label == CLASS_KNOWN:
        return 'FAST'
    if label == CLASS_UNKNOWN_AMBIGUOUS:
        return 'PLAN'
    return 'DEEP'


if __name__ == '__main__':      # pragma: no cover - 人手確認用
    import json
    demo = {'entropy': 0.4, 'pattern_match': 0.9, 'primitive_coverage': 1.0,
            'novelty': 0.2, 'composition_complexity': 1, 'execution_failed': False,
            'agreement_ratio': 1.0, 'confidence_score': 0.9}
    print(json.dumps([classify(demo),
                      classify(dict(demo, pattern_match=0.1, novelty=0.9,
                                    primitive_coverage=0.0)),
                      classify(dict(demo, execution_failed=True))],
                     ensure_ascii=False, indent=1))
