# v3/next_modules/harness/mechanisms/sampling.py — 予算軸 × 温度軸の分離（Step 2）
# LLD §5.1（決定シード・予算プリセット）・HARNESS_HLD §7-1（✅ A-5 α: budget_schedule 既定 legacy）
# sampling_policy.py（v3/next_modules 既存・疎結合）と互換の値を保ちつつ、
# **legacy = engine.py:403-407 の stage 無しフラット 30** を再現する。
from __future__ import annotations

from typing import Any, Tuple

from ..config import BUDGET_PRESETS, ConfigError

__all__ = [
    'N_BY_MODE', 'T_BY_MODE', 'STAGE_TEMP_DELTA', 'FIVE_STAGE_TEMP',
    'stage_budget', 'stage_quota', 'n_for', 'temp_for',
    'sample_temp_plan', 'sample_plan',
]

# engine.py:17-18 と同一の値（legacy 互換 = 既定）
N_BY_MODE = {'FAST': 1, 'PLAN': 5, 'DEEP': 5}
T_BY_MODE = {'FAST': 0.0, 'PLAN': 0.8, 'DEEP': 1.0}

# staged 温度（sampling_policy.STAGE_TEMP_DELTA 互換: initial/regen/replan = 0.0/+0.1/+0.2）
STAGE_TEMP_DELTA = (0.0, 0.1, 0.2)
# five_stage の段基準温度（HLD §7-1: τ0.0 / 0.5 / 0.6 / 0.8 / 0.9 = 各帯の下限）
FIVE_STAGE_TEMP = (0.0, 0.5, 0.6, 0.8, 0.9)

_FLAT = -1          # legacy は stage 無し（フラット 30）


def stage_budget(schedule: str) -> Tuple[int, ...]:
    """名前付きプリセットのみ（自由文字列禁止 = LLD §5.1）。"""
    if schedule not in BUDGET_PRESETS:
        raise ConfigError(f'unknown budget_schedule {schedule!r} '
                          f'(valid: {", ".join(BUDGET_PRESETS)})')
    return BUDGET_PRESETS[schedule]


def stage_quota(schedule: str, stage_idx: int) -> int:
    """stage_idx 当該の段上限。legacy = 段なしフラット 30（engine 再現）。"""
    preset = stage_budget(schedule)
    if schedule == 'legacy':
        return preset[0]                          # 30（残りは n_for が total で絞る）
    if stage_idx < 0:
        raise ConfigError(f'stage_idx must be >= 0, got {stage_idx}')
    if stage_idx >= len(preset):
        return 0                                  # 段使い切り = 次段へ進まない
    return preset[stage_idx]


def n_for(mode: str, *, schedule: str = 'legacy', stage_idx: int = 0,
          stage_consumed: int = 0, total_consumed: int = 0,
          enforce_limits: bool = False, sample_limit: int = 30) -> int:
    """今回の GEN 件数（LLD §4 GEN: budget_schedule に従い k 件）。

    - `legacy`（既定・A-5 α）: ``min(N_BY_MODE[mode], sample_limit - total)`` =
      **engine.py:407 と同一**（stage 無し・フラット 30）。
    - `three_stage` / `five_stage`: 段配分の残りと mode 上限の小さい方。
    - `enforce_limits=False` でも depth/samples の総上限は tracker 側が担う
      （core の BudgetTracker と分離。ここでは schedule の配分だけを返す）。
    """
    if mode not in N_BY_MODE:
        raise ConfigError(f'unknown mode {mode!r} (valid: {", ".join(N_BY_MODE)})')
    quota = stage_quota(schedule, stage_idx)
    n = N_BY_MODE[mode]
    if schedule == 'legacy':
        n = min(n, max(0, sample_limit - total_consumed))
    else:
        n = min(n, max(0, quota - stage_consumed))
        if enforce_limits:
            n = min(n, max(0, sample_limit - total_consumed))
    return max(0, n)


def temp_for(mode: str, *, temp_policy: str = 'legacy', budget_schedule: str = 'three_stage',
             stage_idx: int = 0) -> float:
    """温度軸（LLD §5.1・予算軸と分離）。

    - `legacy`: ``T_BY_MODE[mode]``（PLAN=0.8 / DEEP=1.0 / FAST=0.0・planner は 0）。
    - `staged` × `three_stage`: 基準温度 + (0.0 / +0.1 / +0.2)（sampling_policy 互換）。
    - `staged` × `five_stage`: 段基準温度を絶対値で返す（HLD §7-1: 0.0/0.5/0.6/0.8/0.9）。
    - FAST は常に 0.0（HLD §7-1）。
    - `budget_schedule=legacy` × `temp_policy=staged` は config 側で ConfigError 済み
      （ここでも防衛的に拒否する）。
    """
    if mode not in T_BY_MODE:
        raise ConfigError(f'unknown mode {mode!r} (valid: {", ".join(T_BY_MODE)})')
    if temp_policy == 'legacy':
        return T_BY_MODE[mode]
    if temp_policy != 'staged':
        raise ConfigError(f'unknown temp_policy {temp_policy!r}')
    if budget_schedule == 'legacy':
        raise ConfigError(
            'budget_schedule="legacy" (flat 30) cannot be combined with temp_policy="staged"')
    if mode == 'FAST':
        return 0.0                                # staged でも FAST は常に 0.0（HLD §7-1）
    if budget_schedule == 'five_stage':
        idx = min(stage_idx, len(FIVE_STAGE_TEMP) - 1)
        return FIVE_STAGE_TEMP[idx]
    idx = min(stage_idx, len(STAGE_TEMP_DELTA) - 1)
    return round(T_BY_MODE[mode] + STAGE_TEMP_DELTA[idx], 3)


# ---------------------------------------------------------------- greedy anchor
def sample_temp_plan(n: int, base_temp: float, *, greedy_anchor: bool = False) -> Tuple[float, ...]:
    """GEN の n スロット分の温度列（greedy アンカー対応・既定は完全後方互換）。

    - ``greedy_anchor=False``（既定）: 全スロット ``base_temp``。
    - ``greedy_anchor=True``: **slot 0 = 0.0（greedy アンカー）**、``slot 1..n-1 = base_temp``。
      ``n=1`` のときは ``(0.0,)``（従来 ``temp_for(FAST)=0.0`` と同値）。
    - ``n<=0`` は空タプル。
    """
    n = int(n)
    if n <= 0:
        return ()
    if not greedy_anchor:
        return tuple(float(base_temp) for _ in range(n))
    return (0.0,) + tuple(float(base_temp) for _ in range(n - 1))


def sample_plan(n: int, base_temp: float, *, greedy_anchor: bool = False) -> Tuple[dict, ...]:
    """スロットごとの ``{'temperature': float, 'is_anchor': bool}`` 計画。

    ``is_anchor`` は ``greedy_anchor=True`` の slot 0 のみ True。
    """
    temps = sample_temp_plan(n, base_temp, greedy_anchor=greedy_anchor)
    return tuple({'temperature': float(t), 'is_anchor': bool(greedy_anchor and i == 0)}
                 for i, t in enumerate(temps))
