# v3/next_modules/harness/mechanisms/resolver.py — ToolRegistry 経由ラップ（Step 2）
# LLD §7（resolver = エイリアス辞書・v1 実装（既定 OFF）・コールバック差し替え可）。
# **直接呼び出し禁止**: alias / web の参照は必ず ToolRegistry（G2 物理遮断）を経由する。
from __future__ import annotations

from typing import Any, Optional

from ..ports import ToolResult
from ..tools import ToolRegistry

__all__ = ['ToolResolver']


class ToolResolver:
    """`ToolRegistry` の薄いラップ（エイリアス辞書 / Web 参照の唯一の入口）。"""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def resolve_alias(self, raw_symbol: str, cfg: Any, *,
                      scope: Optional[str] = None, ctx: Optional[dict] = None) -> ToolResult:
        """helper_alias ツール経由で5段階解決（G2 遮断時は ToolLeakBlocked を送出）。"""
        if scope is None:
            # eval 系 = non_holdout_only / eval_kb = eval_kb / prod = prod_only
            profile = getattr(cfg, 'profile', 'prod_hybrid')
            if profile == 'eval_kb':
                scope = 'eval_kb'
            elif str(getattr(cfg, 'eval_set', None) or '') != '':
                scope = 'non_holdout_only'
            else:
                scope = 'prod_only'
        args = {'raw_symbol': raw_symbol, 'scope': scope}
        return self.registry.invoke('helper_alias', args, dict(ctx or {}),
                                    cfg=cfg, env=None)

    def fetch_web(self, url: str, cfg: Any, ctx: Optional[dict] = None) -> ToolResult:
        """web_fetch ツール経由（v1 = ローカルキャッシュ/モックのみ・実通信なし）。"""
        return self.registry.invoke('web_fetch', {'url': url}, dict(ctx or {}),
                                    cfg=cfg, env=None)
