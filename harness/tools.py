# v3/next_modules/harness/tools.py — ToolRegistry（6 種 leak_class 物理遮断 G2）（Step 2）
# LLD §5.3（6 種 leak_class の単一定義・Gate G2）・§3（ToolSpec/ToolResult）と 1 対 1。
# HARNESS_HLD §6.3: G1（validate_config = ConfigError）に対し、本ファイルは**実行時の物理遮断**。
# 方針: 標準ライブラリのみ。既存 v3/*.py・diag/runner.js には依存しない。
"""Tool registry with leak-class based physical blocking (Gate G2)."""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import ConfigError
from .ports import ToolResult, ToolSpec

__all__ = [
    'LEAK_CLASSES', 'PROFILE_BLOCKED_CLASSES', 'CONTROL_KEYS',
    'LEGACY_JS_TOOL', 'RESERVED_TOOLS',
    'ToolLeakBlocked', 'ToolRegistry',
]

# LLD §5.3 の 6 種（catalog_static は常時許可）
LEAK_CLASSES: Tuple = ('catalog_static', 'struct_patterns', 'struct_graph',
                       'kb_cases', 'alias_dict', 'web_rag')

# 新方針のおまけツール（既定 OFF・着脱式）と、未着手モジュールの予約枠
LEGACY_JS_TOOL = 'legacy_js_solve'
RESERVED_TOOLS: Tuple[str, ...] = ('synth_enum',)     # DECISION_POINTS §G（本体は書かない）

# leak_class -> 制御キー（catalog_static は常時許可 = キーなし）
CONTROL_KEYS: Dict[str, Optional[str]] = {
    'catalog_static': None,
    'struct_patterns': 'use_patterns',
    'struct_graph': 'use_prim_graph',
    'kb_cases': 'use_kb',
    'alias_dict': 'use_alias_dict',
    'web_rag': 'use_web',
}

# LLD §5.3 の表をそのまま（profile 層の物理遮断 = G2）
PROFILE_BLOCKED_CLASSES: Dict[str, frozenset] = {
    'eval_nokb_strict': frozenset(('struct_patterns', 'struct_graph',
                                   'kb_cases', 'alias_dict', 'web_rag')),
    'eval_nokb_cases': frozenset(('kb_cases', 'alias_dict', 'web_rag')),
    'eval_kb': frozenset(('web_rag',)),
}


class ToolLeakBlocked(Exception):
    """G2 物理遮断（実行拒否）。握りつぶさず呼び出し元へ送出する。"""

    def __init__(self, tool: str, leak_class: str, reason: str) -> None:
        self.tool = tool
        self.leak_class = leak_class
        self.reason = reason
        super().__init__(f'G2 leak block: tool={tool!r} leak_class={leak_class!r} ({reason})')


class ToolRegistry:
    """ToolSpec の登録簿＋G2 物理遮断（LLD §5.3 の単一定義）。

    - `invoke()` は **遮断チェックを先に**行い、違反なら ``ToolLeakBlocked``（実行しない）。
    - `helper_alias` / `web_rag` ツールは attach 時に resolver / provider へ接続する。
    - 環境 `mcp_locked_nokb=1` は catalog_static 以外をすべて遮断（G1 の環境層と対）。
    """

    def __init__(self, cfg: Any = None, env: Optional[Mapping[str, str]] = None) -> None:
        self.cfg = cfg
        self.env = dict(os.environ if env is None else env)
        self._specs: Dict[str, ToolSpec] = {}
        self.blocked_calls: List[str] = []
        self.invoked: List[str] = []

    # -- 登録 ----------------------------------------------------------
    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.leak_class not in LEAK_CLASSES:
            raise ConfigError(f'unknown leak_class {spec.leak_class!r} '
                              f'(valid: {", ".join(LEAK_CLASSES)})')
        self._specs[spec.name] = spec
        return spec

    def register_fn(self, name: str, kind: str, leak_class: str, fn: Callable[..., ToolResult],
                    *, read_only: bool = True, timeout_ms: int = 1000) -> ToolSpec:
        return self.register(ToolSpec(name=name, kind=kind, leak_class=leak_class,
                                      read_only=read_only, timeout_ms=timeout_ms, invoke=fn))

    def attach_catalog(self, catalog: Mapping[str, Any]) -> ToolSpec:
        """`catalog_static`（常時許可・169 原語）。lexical 主の正本。"""

        def _invoke(args: dict, ctx: dict) -> ToolResult:
            q = str(args.get('query', ''))
            hits = [k for k in catalog if q and q in k] or \
                   ([q] if q in catalog else [])
            # 旧 `hits[:10]` 撤廃: 全件を返し、件数と truncated を明示（Section 2）
            return ToolResult(ok=True, data={'query': q, 'hits': list(hits),
                                             'n_total': len(hits),
                                             'truncated': False})

        return self.register_fn('catalog_lookup', 'retrieval', 'catalog_static', _invoke)

    def attach_alias_resolver(self, resolver: Any) -> ToolSpec:
        """`alias_dict` ツール（helper_resolver へ接続・5 段階 fail-closed 解決）。"""

        def _invoke(args: dict, ctx: dict) -> ToolResult:
            scope = str(args.get('scope', ctx.get('scope', 'prod_only')))
            res = resolver.resolve(str(args.get('raw_symbol', '')), scope=scope)
            return ToolResult(ok=res.resolved,
                             data={'target': res.target, 'stage': res.stage},
                             error=None if res.resolved else res.reason)

        return self.register_fn('helper_alias', 'lookup', 'alias_dict', _invoke)

    def attach_web_provider(self, provider: Any) -> ToolSpec:
        """`web_rag` ツール（WebProviderPort = v1 は MockWebProvider のみ）。"""

        def _invoke(args: dict, ctx: dict) -> ToolResult:
            out = provider.fetch(str(args.get('url', '')))
            return ToolResult(ok=bool(out.get('ok')), data=out,
                             error=None if out.get('ok') else str(out.get('error')))

        return self.register_fn('web_fetch', 'retrieval', 'web_rag', _invoke)

    def attach_legacy_js_solver(self, solver: Any = None, *,
                                enabled: Optional[bool] = None,
                                adapter: Any = None) -> ToolSpec:
        """`legacy_js_solve`（新方針のおまけ・**既定 OFF**・着脱式）。

        - 旧超小型 JS モデル（`moe_stage4.pt` ＋旧 JS 推論エンジン）を **Python 側からだけ**呼ぶ。
          メインモデルへ `tool_calls` JSON を強制しない（本ツールは Adapters ではない）。
        - `leak_class = catalog_static`: 旧モデルは**知識源を読むツールではなく生成器**なので
          G2 の遮断対象（kb / patterns / graph / alias / web）には入らない。
          代わりに 4 重ゲート（**既定 OFF** × 非 JS スキップ × env 契約 `PLANNER_CAP_DICT=off`
          × env `mcp_locked_nokb=1` 遮断）で担保する。
        """
        from .adapters import LegacyJsSolverAdapter        # 遅延 import（循環回避）
        ad = adapter or LegacyJsSolverAdapter(solver=solver, env=self.env, enabled=enabled)

        def _invoke(args: dict, ctx: dict) -> ToolResult:
            return ad.invoke(args, ctx)

        return self.register_fn(LEGACY_JS_TOOL, 'generation', 'catalog_static', _invoke,
                                timeout_ms=60000)

    def register_reserved(self, name: str) -> ToolSpec:
        """未着手モジュールの予約枠（`synth_enum` = DECISION_POINTS §G）。**本体は書かない**。

        呼び出しは必ず `ConfigError("NotImplementedInV1")`（黙殺・空実装はしない）。
        """
        if name not in RESERVED_TOOLS:
            raise ConfigError(f'{name!r} is not a reserved tool name '
                              f'(reserved: {", ".join(RESERVED_TOOLS)})')

        def _invoke(args: dict, ctx: dict) -> ToolResult:
            raise ConfigError(
                f'NotImplementedInV1: reserved tool {name!r} has no implementation '
                '(DECISION_POINTS §G: synth_enum.py is intentionally left unwritten)')

        return self.register_fn(name, 'reserved', 'catalog_static', _invoke)

    # -- 遮断判定（G2）---------------------------------------------------
    def check(self, spec: ToolSpec, cfg: Any = None,
              env: Optional[Mapping[str, str]] = None) -> None:
        """物理遮断チェック。違反 = ToolLeakBlocked（LLD §5.3 の表と 1 対 1）。"""
        cfg = self.cfg if cfg is None else cfg
        env = self.env if env is None else env
        lc = spec.leak_class
        # 環境 mcp_locked_nokb=1: catalog_static 以外をすべて遮断（LLD §2.4-2 bullet3 の G2 側）
        if str(env.get('mcp_locked_nokb', '0')) == '1' and lc != 'catalog_static':
            raise ToolLeakBlocked(spec.name, lc, 'env mcp_locked_nokb=1')
        # profile 層（LLD §5.3 の表）
        profile = getattr(cfg, 'profile', None)
        if profile in PROFILE_BLOCKED_CLASSES and lc in PROFILE_BLOCKED_CLASSES[profile]:
            raise ToolLeakBlocked(spec.name, lc, f'profile={profile}')
        # 制御キー層（cfg.use_* が False = 実行不可）
        key = CONTROL_KEYS[lc]
        if key is not None and cfg is not None and not bool(cfg.get(key, False)):
            raise ToolLeakBlocked(spec.name, lc, f'{key}=False')

    def invoke(self, name: str, args: Optional[dict] = None, ctx: Optional[dict] = None,
               cfg: Any = None, env: Optional[Mapping[str, str]] = None) -> ToolResult:
        spec = self._specs.get(name)
        if spec is None:
            raise ConfigError(f'unknown tool {name!r} (registered: {", ".join(sorted(self._specs))})')
        try:
            self.check(spec, cfg=cfg, env=env)
        except ToolLeakBlocked as exc:
            self.blocked_calls.append(name)        # 監査記録（黙殺しない）
            raise
        self.invoked.append(name)
        return spec.invoke(dict(args or {}), dict(ctx or {}))

    def available(self, cfg: Any = None, env: Optional[Mapping[str, str]] = None) -> List[str]:
        """現在の cfg/env で呼び出せるツール名（MCP harness_lookup_tool が使用）。"""
        out = []
        for name, spec in sorted(self._specs.items()):
            try:
                self.check(spec, cfg=cfg, env=env)
            except ToolLeakBlocked:
                continue
            out.append(name)
        return out

    def spec(self, name: str) -> ToolSpec:
        if name not in self._specs:
            raise ConfigError(f'unknown tool {name!r}')
        return self._specs[name]

    def __contains__(self, name: str) -> bool:
        return name in self._specs
