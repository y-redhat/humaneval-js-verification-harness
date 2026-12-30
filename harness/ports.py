# v3/next_modules/harness/ports.py — 抽象ポート・RunState・BudgetTracker・BudgetExceeded（Step 1）
# LLD §1 表（ports.py = 標準ライブラリのみ）・§3（抽象・結果ステータス・予算統一）と 1 対 1。
# 方針: 既存 v3/*.py・diag/runner.js には依存しない（標準ライブラリのみ・P1/P2 準拠）。
"""Ports & shared state for the harness core.

- ``BudgetExceeded``: 消費前の上限検査で送出（LLD §3）。**アダプタ内部では握りつぶさない**。
- ``BudgetTracker``: 全ループ共有の可変カウンタ（LLD §3 の6カウンタ＋計測用2カウンタ）。
- ``RunState``: frozen。1 ステップごとに新インスタンス（``to()`` で遷移）。
- ``ToolSpec``: ``invoke(args, ctx) -> ToolResult``（leak_class 物理遮断は tools.py = Step 2）。
- 各 Port: LLD §3 / §1 の契約（実装は adapters.py = Step 2 以降・単体テストはモックのみ）。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

__all__ = [
    'BudgetExceeded', 'BudgetTracker', 'RunState',
    'ToolSpec', 'ToolResult', 'GenOutput',
    'GeneratorPort', 'PlannerPort', 'VerifierPort', 'SupervisorPort', 'WebProviderPort',
    'Adapters',
]


# ------------------------------------------------------------------ budget
class BudgetExceeded(Exception):
    """上限超過（LLD §3）。core.py のステップ境界でのみ捕捉し VOTE へ遷移する。"""

    def __init__(self, limit_name: str, current: int, limit: int) -> None:
        self.limit_name = limit_name
        self.current = current
        self.limit = limit
        super().__init__(f'BudgetExceeded: {limit_name}={current} > {limit}')


@dataclass
class BudgetTracker:
    """全ループ共有の可変カウンタ（LLD §3）。すべて消費前に上限検査する。"""

    # 上限（config から注入）
    sample_limit: int = 30
    depth_limit: int = 2
    fix_max_retries: int = 2
    helper_gen_max: int = 3
    helper_gen_depth: int = 2
    supervisor_max_calls: int = 3
    # カウンタ（LLD §3 の6本）
    samples_used: int = 0
    depth_max: int = 0
    fix_used: int = 0
    helper_gen_used: int = 0
    helper_depth: int = 0
    supervisor_calls: int = 0
    # 計測用（LLD §4 の planner_calls / exec_calls）
    planner_calls: int = 0
    exec_calls: int = 0

    # ---- 消費前検査つき（超過 = BudgetExceeded） ----
    def consume_samples(self, k: int = 1) -> None:
        if k < 0:
            raise ValueError('k must be >= 0')
        if self.samples_used + k > self.sample_limit:
            raise BudgetExceeded('samples_used', self.samples_used + k, self.sample_limit)
        self.samples_used += k

    def consume_fix(self, k: int = 1) -> None:
        if self.fix_used + k > self.fix_max_retries:
            raise BudgetExceeded('fix_used', self.fix_used + k, self.fix_max_retries)
        self.fix_used += k

    def consume_helper(self, k: int = 1) -> None:
        if self.helper_gen_used + k > self.helper_gen_max:
            raise BudgetExceeded('helper_gen_used', self.helper_gen_used + k, self.helper_gen_max)
        self.helper_gen_used += k

    def consume_supervisor(self, k: int = 1) -> None:
        if self.supervisor_calls + k > self.supervisor_max_calls:
            raise BudgetExceeded('supervisor_calls', self.supervisor_calls + k, self.supervisor_max_calls)
        self.supervisor_calls += k

    # ---- 記録系（上限は呼び出し側のガードで判定） ----
    def set_depth(self, depth: int) -> None:
        self.depth_max = max(self.depth_max, int(depth))

    def can_fix(self) -> bool:
        return self.fix_used < self.fix_max_retries

    def can_helper(self) -> bool:
        return self.helper_gen_used < self.helper_gen_max

    def can_supervise(self) -> bool:
        return self.supervisor_calls < self.supervisor_max_calls

    def snapshot(self) -> Dict[str, int]:
        """JSONL の budget 項目（LLD §6.2 と同一の5キー）。"""
        return {
            'samples_used': self.samples_used,
            'depth_max': self.depth_max,
            'fix_used': self.fix_used,
            'helper_gen_used': self.helper_gen_used,
            'supervisor_calls': self.supervisor_calls,
        }


# ------------------------------------------------------------------ run state
@dataclass(frozen=True)
class RunState:
    """1 ステップごとの状態（LLD §3 RunState: frozen・遷移履歴は core が保持）。"""

    state: str
    item_id: str
    depth: int = 0
    mode_requested: str = 'AUTO'
    mode_current: str = 'AUTO'
    active_helpers: Tuple[str, ...] = ()
    candidates: Tuple[Any, ...] = ()
    errors: Tuple[str, ...] = ()
    tools_invoked: Tuple[str, ...] = ()
    supervisor_intervened: bool = False
    strip_removed: bool = False
    strip_used_fn_fallback: bool = False

    def to(self, state: Optional[str] = None, **kw: Any) -> 'RunState':
        """次のステップの新インスタンスを返す（frozen のため replace）。

        ``state`` 省略時は現在の状態のままフィールドだけ更新する
        （ハンドラ内で候補等を付け加える場合に使う。遷移は run() 側が行う）。
        """
        return replace(self, state=self.state if state is None else state, **kw)


# ------------------------------------------------------------------ tools
@dataclass(frozen=True)
class ToolResult:
    ok: bool
    data: Any = None
    error: Optional[str] = None


@dataclass
class ToolSpec:
    """LLD §3。leak_class による物理遮断は tools.py（Step 2）で ToolRegistry が行う。"""

    name: str
    kind: str
    leak_class: str          # catalog_static / struct_patterns / struct_graph / kb_cases / alias_dict / web_rag
    read_only: bool
    timeout_ms: int
    invoke: Any              # (args: dict, ctx: dict) -> ToolResult（コールバック注入）


@dataclass(frozen=True)
class GenOutput:
    text: str
    first_lp: float
    mean_lp: float
    min_lp: float
    n_tokens: int


# ------------------------------------------------------------------ ports（LLD §3 / §1）
@runtime_checkable
class GeneratorPort(Protocol):
    def generate(self, prompt: str, task_format: str, temperature: float, rng_seed: int) -> GenOutput: ...


@runtime_checkable
class PlannerPort(Protocol):
    def plan(self, prompt: str, *, max_primitives: int, use_prim_graph: bool) -> Any: ...


@runtime_checkable
class VerifierPort(Protocol):
    def verify(self, candidates: Sequence[Any], tests: Sequence[Any], *, expects_strict: bool) -> Any: ...


@runtime_checkable
class SupervisorPort(Protocol):
    def audit(self, state: Any) -> List[str]: ...


@runtime_checkable
class WebProviderPort(Protocol):
    def fetch(self, url: str) -> Dict[str, Any]: ...


@runtime_checkable
class Adapters(Protocol):
    """core.py が注入で受けるアダプタ束ね（LLD §1: core は注入インターフェース経由でのみ外部へ触れる）。

    Step 1 はモック注入で完走することを単体テストで保証する。実装は adapters.py（Step 2 以降）。
    """

    def normalize_input(self, spec: str, cfg: Any) -> str: ...
    def route(self, text: str, cfg: Any) -> str: ...                    # 'reject'|'dict'|'plan'|'gen'
    def dict_lookup(self, text: str, cfg: Any, tools: Any) -> str: ...  # 'plan'|'gen'
    def plan(self, text: str, cfg: Any, tracker: BudgetTracker) -> str: ...  # 'gen'|'reject'
    def gen_count(self, state: RunState, cfg: Any, tracker: BudgetTracker) -> int: ...
    def generate_one(self, text: str, state: RunState, cfg: Any, rng_seed: Optional[int]) -> Dict[str, Any]: ...
    def strip(self, text: str, cfg: Any) -> Tuple[str, bool, bool]: ...
    def verify(self, state: RunState, cfg: Any, tracker: BudgetTracker) -> Tuple[List[Dict[str, Any]], str]: ...
    def ref_resolve(self, state: RunState, cfg: Any, tracker: BudgetTracker) -> str: ...  # 'exec_verify'|'fix_loop'|'vote'
    def two_axis(self, state: RunState, cfg: Any, vote_info: Dict[str, Any]) -> str: ...   # 'plan'|'recurse'|'supervise'|'record'
    def supervise(self, state: RunState, cfg: Any, tracker: BudgetTracker) -> Tuple[Optional[str], bool, List[str]]: ...
    def record(self, outcome: Dict[str, Any], cfg: Any) -> None: ...
