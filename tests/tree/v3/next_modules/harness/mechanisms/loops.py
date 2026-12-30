# v3/next_modules/harness/mechanisms/loops.py — FIX_LOOP / inject_retry / helper_gen / 再帰（Step 2）
# LLD §4（FIX_LOOP 予算・TOP_DOWN_RECURSE 深さ上限）・§2.1 F（helper_gen_loop 1 フラグ化・
# inject_first_lp_gate 単一ゲート）・HARNESS_HLD §7-x と 1 対 1。
# 予算消費そのものは BudgetTracker（ports.py）が担う。本モジュールは「いつ回すか」の判定のみ。
from __future__ import annotations

from typing import Any

from ..ports import BudgetTracker

__all__ = [
    'fix_loop_allowed', 'inject_retry_gate', 'helper_gen_allowed',
    'recurse_allowed', 'top_down_target',
]


def fix_loop_allowed(cfg: Any, tracker: BudgetTracker) -> bool:
    """FIX_LOOP 追加可否（LLD §4）。

    core.py の FIX_LOOP は ``tracker.consume_fix()`` を無条件で呼ぶため、
    上限到達時は BudgetExceeded → VOTE 境界へ（Step 1 決裁どおり）。
    本関数はアダプタ側が「まだ回せるか」を先読みする用途。
    """
    return bool(cfg.get('inject_retry', True)) and tracker.can_fix()


def inject_retry_gate(cfg: Any, first_lp: float) -> bool:
    """`inject_retry` の単一ゲート（LLD §2.1 F: `inject_first_lp_gate`・distant_inject 前は常時これ）。

    低確信（first_lp がゲート未満）のときだけ retrieval/capability 注入リトライを行う。
    """
    if not cfg.get('inject_retry', True):
        return False
    gate = float(cfg.get('inject_first_lp_gate', -25.0))
    try:
        return float(first_lp) < gate
    except (TypeError, ValueError):
        return False


def helper_gen_allowed(cfg: Any, tracker: BudgetTracker, depth: int) -> bool:
    """`helper_gen_loop`（**既定 OFF**）の実行可否（LLD §2.1 F / §7 v1 境界）。

    - `helper_gen_loop=False`（既定）→ 一切生成しない（unknown 主 12 由来記号は
      FIX_LOOP / REJECT 側へ落ちる＝HELPER_ALIAS_SPEC §8③ の v1 決裁どおり）。
    - ON 時も `helper_gen_max` / `helper_gen_depth` / tracker 残数を満たすときのみ。
    """
    if not cfg.get('helper_gen_loop', False):
        return False
    if depth > int(cfg.get('helper_gen_depth', 2)):
        return False
    return tracker.can_helper()


def recurse_allowed(cfg: Any, tracker: BudgetTracker, depth: int) -> bool:
    """TOP_DOWN_RECURSE の深さガード（engine DEPTH_LIMIT=2 と同一・常時 ON）。"""
    return depth < int(cfg.get('depth_limit', 2))


def top_down_target(cfg: Any, tracker: BudgetTracker, depth: int) -> str:
    """再帰先の判定: 再帰可なら 'recurse'、上限なら 'record'（データは捨てない）。"""
    return 'recurse' if recurse_allowed(cfg, tracker, depth) else 'record'
