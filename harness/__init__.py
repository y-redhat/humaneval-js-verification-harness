# v3/next_modules/harness/__init__.py — ハーネスパッケージ（Step 1: config / ports / core ＋ Step 2）
"""v3 harness package.

Step 1: ``config`` / ``ports`` / ``core``（最終決裁 2026-12-27 に準拠）。
Step 2: ``tools`` / ``mechanisms``（sampling, voting, loops, resolver）/ ``adapters`` /
``telemetry`` / ``api`` / ``cli`` / ``mcp_server``（すべてモック単体テスト完結）。
``synth_enum.py`` は推論エンジン担当の 12ep 後のため未着手（仕様メモ = DECISION_POINTS §G）。
"""
from __future__ import annotations

from .config import (
    BUDGET_PRESETS,
    ENUMS,
    EVAL_SETS,
    KEY_DEFAULTS,
    PHASE9_KEYS,
    PROFILES,
    ConfigError,
    HarnessConfig,
    normalize_eval_set,
    parse_override,
    validate_config,
)
from .core import (
    CLUSTER_ERR_PREFIX,
    CLUSTER_OK,
    CLUSTER_VALUE_PREFIX,
    STATES,
    STATUS_VALUES,
    HarnessAbort,
    HarnessCore,
    RunOutcome,
    RunRequest,
    cluster_key,
)
from .ports import (
    Adapters,
    BudgetExceeded,
    BudgetTracker,
    GenOutput,
    RunState,
    ToolResult,
    ToolSpec,
)

__all__ = [
    'ConfigError', 'HarnessConfig', 'validate_config', 'parse_override', 'normalize_eval_set',
    'KEY_DEFAULTS', 'ENUMS', 'PHASE9_KEYS', 'EVAL_SETS', 'PROFILES', 'BUDGET_PRESETS',
    'HarnessCore', 'RunRequest', 'RunOutcome', 'HarnessAbort', 'STATES', 'STATUS_VALUES',
    'cluster_key', 'CLUSTER_OK', 'CLUSTER_VALUE_PREFIX', 'CLUSTER_ERR_PREFIX',
    'BudgetExceeded', 'BudgetTracker', 'RunState', 'ToolSpec', 'ToolResult', 'GenOutput', 'Adapters',
]
