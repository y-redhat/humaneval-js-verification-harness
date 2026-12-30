# v3/next_modules/harness/mechanisms/voting.py — 多数決・代表選出・同点4分類（Step 2）
# LLD §5.2（Condorcet 適用範囲・クラスタキー・支持率・代表選出・同点診断）と 1 対 1。
# クラスタキーは core.cluster_key（A-6 定数化）を必ず経由する（engine.py:74-79 と同一）。
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..core import cluster_key

__all__ = ['ClusterMap', 'cluster_results', 'cluster_anchors', 'tie_label',
           'representative', 'decide', 'CONDORCET_NOTE']

# LLD §5.2 の注記（Condorcet 適用範囲）— 判断の根拠として常に明記する。
CONDORCET_NOTE = (
    'Condorcet: majority vote / temperature diversification is valid only where the '
    'pass probability p > 0.5 (known to semi-known domain). In p ~= 0 domains such as '
    '"unknown", diversifying is meaningless (same as 0/240) -> route early to '
    'REJECT / dictionary / helper completion.'
)


class ClusterMap(dict):
    """``cluster_results`` の返り値（dict 互換）＋ クラスタ別 anchor 集計。

    ``has_anchor``: ``{cluster_key: bool}`` = そのクラスタに ``is_anchor=True`` 候補が居るか。
    既存の dict としてのキー・値は一切変更しない（後方互換）。
    """

    has_anchor: Dict[str, bool]

    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.has_anchor = {}


def _has_anchor(members: Sequence[Mapping[str, Any]]) -> bool:
    return any(bool(m.get('is_anchor')) for m in members)


def cluster_results(results: Sequence[Mapping[str, Any]],
                    cluster_by_value: bool) -> ClusterMap:
    """LLD §5.2 のクラスタリング（キー生成は core.cluster_key に単一定義）。

    返り値は dict 互換の :class:`ClusterMap`。``.has_anchor`` にクラスタ別の
    ``is_anchor`` 有無を集計する（既存キーは不変）。
    """
    buckets = ClusterMap()
    for r in results:
        buckets.setdefault(cluster_key(r, cluster_by_value=cluster_by_value),
                           []).append(dict(r))
    buckets.has_anchor = {k: _has_anchor(v) for k, v in buckets.items()}
    return buckets


def cluster_anchors(results: Sequence[Mapping[str, Any]],
                    cluster_by_value: bool) -> Dict[str, bool]:
    """クラスタキー → ``has_anchor`` の対応だけが欲しいときの薄いヘルパー。"""
    return dict(cluster_results(results, cluster_by_value).has_anchor)


def _cluster_passes(members: Sequence[Mapping[str, Any]]) -> bool:
    return any(bool(m.get('ok')) for m in members)


def _same_value(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]]) -> bool:
    def val(m: Mapping[str, Any]) -> str:
        import json as _json
        return _json.dumps(m.get('values'), sort_keys=True, ensure_ascii=False)
    return val(a[0]) == val(b[0])


def tie_label(top1: Tuple[str, List[dict]], top2: Tuple[str, List[dict]],
              cluster_by_value: bool) -> Optional[str]:
    """上位 2 クラスタの同点診断ラベル（LLD §5.2 の4分類）。

    - `one_pass_one_fail`: 片方だけ通過
    - `both_pass_diff_val`: 両方通過・値が異なる
    - `both_fail`: 両方不通過
    - `both_pass_same_val`: 両方通過・同値 → **`cluster_by_value=True` では
      同一クラスタへ統合されるため発生しない**（`single_cluster_pass` として記録）。
      `cluster_by_value=False` 時のみ出力不一致確認用の診断として残す。
    """
    p1, p2 = _cluster_passes(top1[1]), _cluster_passes(top2[1])
    if p1 and p2:
        if cluster_by_value:
            return 'both_pass_diff_val'          # 同値なら統合済み = 到達不能
        return 'both_pass_same_val' if _same_value(top1[1], top2[1]) else 'both_pass_diff_val'
    if p1 or p2:
        return 'one_pass_one_fail'
    return 'both_fail'


def representative(members: Sequence[Mapping[str, Any]], shortest_rep: bool,
                   *, prefer_anchor: bool = False) -> Optional[Dict[str, Any]]:
    """代表選出（LLD §5.2）: shortest_rep=True で最小文字数コード、同長は mean_lp 高 → 辞書順。

    `shortest_rep=False` は既存互換で `[0]`（挿入順の先頭）。
    ``prefer_anchor=True`` のときは **同長・同 mean_lp の最終タイブレークだけ**
    ``is_anchor=True`` を優先する（既定 False は従来と完全同一）。
    """
    if not members:
        return None
    if not shortest_rep:
        return dict(members[0])
    def key(m: Mapping[str, Any]):
        code = str(m.get('code', m.get('text', '')))
        lp = float(m.get('mean_lp', m.get('first_lp', 0.0)) or 0.0)
        if prefer_anchor:
            return (len(code), -lp, 0 if m.get('is_anchor') else 1, code)
        return (len(code), -lp, code)
    return dict(min(members, key=key))


def decide(results: Sequence[Mapping[str, Any]], cfg: Any, *,
           anchor_tiebreak: bool = False) -> Dict[str, Any]:
    """支持率判定＋代表選出＋同点分類（LLD §5.2・engine decide の互換拡張）。

    判定順（engine.py:85-114 と整合）:
    1. 通過クラスタ（ok を含む）があれば採用。`accept_threshold` が設定されているときは
       ``max_pass_cluster / verified_count >= threshold`` を満たさなければ
       ``verified_pass_but_low_support``（engine 同一の非致命ラベル）。
    2. 同点（上位 2 クラスタ同数）は4分類。`one_pass_one_fail` は
       `tie_allow_verified` で採否が分岐、`both_pass_diff_val` は常に不採用。
    3. 通過なし: `accept_threshold` ありで支持率充足 → `majority_but_unverified`（不採用）、
       それ以外 → `low_support` / `both_fail`（FIX_LOOP / inject_retry へ）。
    """
    buckets = cluster_results(results, bool(cfg.get('cluster_by_value', False)))
    ranked = sorted(buckets.items(), key=lambda kv: -len(kv[1]))
    total = len(results)
    info: Dict[str, Any] = {
        'n_clusters': len(buckets),
        'total': total,
        'cluster_sizes': [len(v) for _, v in ranked[:3]],
        'support': round(len(ranked[0][1]) / max(1, total), 3) if ranked else 0.0,
        'tie': None,
        'accepted': None,
        'why': 'no_candidate' if not ranked else 'low_support',
        'anchor_tiebreak_used': False,
        'condorcet_note': CONDORCET_NOTE,
    }
    if not ranked:
        return info

    threshold = cfg.get('accept_threshold', None)
    shortest = bool(cfg.get('shortest_rep', False))
    allow_verified = bool(cfg.get('tie_allow_verified', False))
    by_value = bool(cfg.get('cluster_by_value', False))

    # 同点診断（上位 2 クラスタ）
    if len(ranked) > 1 and len(ranked[0][1]) == len(ranked[1][1]):
        info['tie'] = tie_label(ranked[0], ranked[1], by_value)

    pass_keys = [k for k, mem in ranked if _cluster_passes(mem)]
    if pass_keys:
        best_pass = max(pass_keys, key=lambda k: len(buckets[k]))
        info['pass_cluster'] = best_pass
        info['pass_size'] = len(buckets[best_pass])
        info['why'] = 'verified_pass'
        if len(ranked) == 1 and info['n_clusters'] == 1:
            info['why'] = 'single_cluster_pass'
        # 支持率（LLD §5.2: max_cluster_size / verified_count）
        verified_count = sum(1 for r in results if r.get('ok'))
        if threshold is not None and verified_count > 0:
            ratio = info['pass_size'] / verified_count
            info['threshold_ratio'] = round(ratio, 3)
            if ratio < float(threshold) and info['pass_size'] < 2:
                info['why'] = 'verified_pass_but_low_support'
        # 同点ゲート
        if info['tie'] == 'one_pass_one_fail' and not allow_verified:
            info['why'] = 'one_pass_one_fail'
            return info                            # tie_allow_verified=False → 採用しない
        if info['tie'] == 'both_pass_diff_val':
            # anchor_tiebreak=True: 同点（上位2通過クラスタ）のときだけ、
            # 片方だけが is_anchor 候補を含むなら そのクラスタを採用する。
            # 多数票がある場合（同点でない場合）は上の分岐に来ないので不変。
            if anchor_tiebreak:
                top2 = [kv for kv in ranked[:2] if _cluster_passes(kv[1])]
                anchored = [kv for kv in top2 if buckets.has_anchor.get(kv[0], False)]
                if len(top2) == 2 and len(anchored) == 1:
                    info['why'] = 'anchor_tiebreak'
                    info['anchor_tiebreak_used'] = True
                    info['accepted'] = representative(buckets[anchored[0][0]], shortest,
                                                      prefer_anchor=True)
                    return info
            info['why'] = 'both_pass_diff_val'     # 常に None（再計画/保留）
            return info
        info['accepted'] = representative(buckets[best_pass], shortest,
                                          prefer_anchor=anchor_tiebreak)
        return info

    # 通過なし
    if info['tie'] == 'both_fail':
        info['why'] = 'both_fail'                  # FIX_LOOP / inject_retry へ
        return info
    if threshold is not None and info['support'] >= float(threshold):
        info['why'] = 'majority_but_unverified'    # 閾値充足でも未検証は採用しない
        return info
    info['why'] = 'low_support'
    return info
