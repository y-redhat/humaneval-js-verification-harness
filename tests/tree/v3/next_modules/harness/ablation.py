# v3/next_modules/harness/ablation.py — ⑤ ABLATION_BASELINE（全追加機構 OFF の基準状態）
#
# 57 キーを毎回手で揃えずに「基準状態」へ一発で戻すためのオーバーライド定義。
# 追加機構は **既存 57 キーで表現できるもの**（FIX / inject_retry / helper_gen / replan /
# supervisor / 辞書群 / tie 系）をすべて OFF にする。
# （verificationAgent / fork / advisor は Phase 3 で追加する独立フラグで、既定 OFF）
# auto-continuation（finish_reason=length の自動継続）は **ON のまま**（データ収集に必須）。
#
# config_hash には触れない: 本モジュールは HarnessConfig を作る前の values 辞書に適用する。
from __future__ import annotations

from typing import Any, Dict, Mapping

__all__ = ['ABLATION_BASELINE_OVERRIDES', 'apply_ablation_baseline', 'is_ablation_baseline']

#: 「全追加機構 OFF」のための 57 キー上書き（auto-continuation は維持）
ABLATION_BASELINE_OVERRIDES: Dict[str, Any] = {
    # FIX / retry 系 OFF
    'fix_max_retries': 0,
    'inject_retry': False,
    'helper_gen_loop': False,
    'helper_gen_max': 0,
    # 再計画系 OFF
    'two_axis_replan': False,
    'max_replans': 0,
    # supervisor（verificationAgent / fork / advisor の差し込み口）OFF
    'supervisor_mode': 'off',
    'supervisor_adapter': 'none',
    'supervisor_max_calls': 0,
    # 辞書・KB・pattern・web OFF
    'use_kb': False,
    'use_patterns': False,
    'use_prim_graph': False,
    'use_alias_dict': False,
    'use_web': False,
    'allow_web_on_missing': False,
    'distant_inject': False,
    # 採択・同点系の拡張 OFF
    'accept_threshold': None,
    'cluster_by_value': False,
    'shortest_rep': False,
    'tie_allow_verified': False,
    'low_conf_metric': 'first_lp',
    # 予算は上限のみ OFF にしない（制限は維持）
}


def apply_ablation_baseline(values: Mapping[str, Any]) -> Dict[str, Any]:
    """values（57 キー辞書）に ABLATION_BASELINE の上書きを適用した新しい dict を返す。"""
    out = dict(values)
    out.update(ABLATION_BASELINE_OVERRIDES)
    return out


def is_ablation_baseline(values: Mapping[str, Any]) -> bool:
    """全上書きが成立しているか（True なら基準状態）。"""
    return all(values.get(k, object()) == v for k, v in ABLATION_BASELINE_OVERRIDES.items())
