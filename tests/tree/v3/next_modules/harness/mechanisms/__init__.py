# v3/next_modules/harness/mechanisms/__init__.py — 機構レイヤ（Step 2）
"""Harness mechanisms: sampling / voting / loops / resolver (all stdlib-only)."""
from __future__ import annotations

from .loops import (                    # noqa: F401
    fix_loop_allowed,
    helper_gen_allowed,
    inject_retry_gate,
    recurse_allowed,
    top_down_target,
)
from .resolver import ToolResolver      # noqa: F401
from .sampling import (                 # noqa: F401
    N_BY_MODE,
    STAGE_TEMP_DELTA,
    T_BY_MODE,
    n_for,
    stage_budget,
    stage_quota,
    temp_for,
)
from .voting import (                   # noqa: F401
    cluster_results,
    decide,
    representative,
    tie_label,
)

__all__ = [
    'N_BY_MODE', 'T_BY_MODE', 'STAGE_TEMP_DELTA',
    'stage_budget', 'stage_quota', 'n_for', 'temp_for',
    'cluster_results', 'tie_label', 'representative', 'decide',
    'fix_loop_allowed', 'inject_retry_gate', 'helper_gen_allowed',
    'recurse_allowed', 'top_down_target',
    'ToolResolver',
]
