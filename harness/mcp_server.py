# v3/next_modules/harness/mcp_server.py — MCP stdio サーバ（5 ツール）（Step 2）
# LLD §6.1（harness_run / harness_verify_js / harness_lookup_tool / harness_status ＋
# 新方針のおまけ legacy_js_solve）・§2.4-2 bullet3（環境 mcp_locked_nokb=1 でリーク系
# override は ConfigError 拒否）と 1 対 1。
# 安全性（LLD §5.4）: **OS シェル完全遮断** — subprocess を使わない。
#   `harness_verify_js` は verifier 注入が無ければ実行しない（v1 = モックのみ・実プロセス起動なし）。
#   `legacy_js_solve` は**既定 OFF**（未登録）・非 JS はスキップ・`mcp_locked_nokb=1` では遮断。
from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .config import ConfigError, HarnessConfig, PROFILES, parse_override
from .core import RunRequest
from .tools import CONTROL_KEYS, LEGACY_JS_TOOL, ToolLeakBlocked, ToolRegistry

__all__ = ['McpServer', 'LEAK_OVERRIDE_KEYS', 'handle_line', 'main']

# mcp_locked_nokb=1 で拒否する override キー（G1 の環境層＝LLD §2.4-2 bullet3）
LEAK_OVERRIDE_KEYS: Sequence[str] = (
    'use_kb', 'use_patterns', 'use_prim_graph', 'use_alias_dict', 'use_web',
    'allow_web_on_missing', 'supervisor_mode',
)

TOOL_NAMES: Sequence[str] = (
    'harness_run', 'harness_verify_js', 'harness_lookup_tool', 'harness_status',
    'legacy_js_solve',                                       # 新方針のおまけ（既定 OFF）
)


class McpServer:
    """stdio JSON-RPC ループのハンドラ（テストは `handle()` を直接呼べる）。"""

    def __init__(self, *, env: Optional[Mapping[str, str]] = None,
                 registry: Optional[ToolRegistry] = None,
                 verifier: Optional[Any] = None) -> None:
        self.env = dict(env if env is not None else {})
        self.registry = registry
        self.verifier = verifier
        self.last_cfg: Optional[HarnessConfig] = None

    # -- リーク拒否（G1 環境層） ----------------------------------------
    def check_overrides(self, overrides: Mapping[str, Any]) -> None:
        if str(self.env.get('mcp_locked_nokb', '0')) != '1':
            return
        for k in LEAK_OVERRIDE_KEYS:
            if k in overrides and overrides[k] not in (False, None, 'off'):
                raise ConfigError(
                    f'G1 leak block (env mcp_locked_nokb=1): override {k}={overrides[k]!r} '
                    'is not allowed here')

    # -- dispatch -------------------------------------------------------
    def handle(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        rid = request.get('id')
        try:
            method = str(request.get('method', ''))
            params = dict(request.get('params') or {})
            if method == 'ping':
                result: Any = {'ok': True}
            elif method == 'tools/list':
                result = {'tools': list(TOOL_NAMES)}
            elif method == 'tools/call':
                result = self.call(str(params.get('name', '')), dict(params.get('arguments') or {}))
            else:
                return self._err(rid, -32601, f'unknown method {method!r}')
            return {'jsonrpc': '2.0', 'id': rid, 'result': result}
        except ConfigError as exc:
            return self._err(rid, -32000, f'ConfigError: {exc}')
        except ToolLeakBlocked as exc:
            return self._err(rid, -32001, str(exc))
        except Exception as exc:                     # noqa: BLE001 — MCP は例外を渡さない
            return self._err(rid, -32603, f'{type(exc).__name__}: {exc}')

    @staticmethod
    def _err(rid: Any, code: int, message: str) -> Dict[str, Any]:
        return {'jsonrpc': '2.0', 'id': rid, 'error': {'code': code, 'message': message}}

    def call(self, name: str, args: Dict[str, Any]) -> Any:
        if name == 'harness_run':
            return self._run(args)
        if name == 'harness_verify_js':
            return self._verify_js(args)
        if name == 'harness_lookup_tool':
            return self._lookup_tool(args)
        if name == 'harness_status':
            return self._status(args)
        if name == LEGACY_JS_TOOL:
            return self._legacy_js(args)
        raise ConfigError(f'unknown tool {name!r} (valid: {", ".join(TOOL_NAMES)})')

    # -- 5 ツール -------------------------------------------------------
    def _run(self, args: Dict[str, Any]) -> Dict[str, Any]:
        profile = str(args.get('profile', ''))
        if profile not in PROFILES:
            raise ConfigError(f'unknown profile {profile!r} (valid: {", ".join(PROFILES)})')
        raw_ov = dict(args.get('overrides') or {})
        ov: Dict[str, Any] = {}
        for k, v in raw_ov.items():                  # 'key=val' 文字列も型変換する
            ov[k], = (parse_override(f'{k}={v}')[1],) if isinstance(v, str) else (v,)
        self.check_overrides(ov)                     # mcp_locked_nokb=1 なら即拒否
        cfg = HarnessConfig.from_profile(profile, ov, env=self.env)
        self.last_cfg = cfg
        from .api import HarnessEngine                # 遅延 import（循環回避）
        engine = HarnessEngine(cfg)
        req = RunRequest(item_id=str(args.get('item_id', 'mcp_0')),
                         spec=str(args.get('spec', '')))
        outcome = engine.run(req)
        return {'status': outcome.status, 'profile': cfg.profile,
                'config_hash': cfg.config_hash, 'budget': outcome.budget,
                'overridden_keys': list(cfg.overridden_keys)}

    def _verify_js(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """v1: verifier 未注入なら実行しない（実プロセス起動なし・黙らない）。"""
        if self.verifier is None:
            return {'ok': False,
                    'error': 'verifier not injected (v1: no subprocess; inject a '
                             'VerifierPort to enable harness_verify_js)'}
        code = str(args.get('code', ''))
        tests = dict(args.get('tests') or {})
        fn = getattr(self.verifier, 'verify_one', None)     # JsRunnerVerifier と互換
        out = fn(code, tests) if callable(fn) else self.verifier(code, tests)
        return dict(out)

    def _legacy_js(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """おまけ（既定 OFF）: 旧 JS モデルを **Python 側からだけ**呼ぶ。

        - メインモデルへ `tool_calls` JSON を強制しない（本ツールは Adapters ではない）。
        - 未登録（= 既定 OFF）なら呼び出さずに理由を返す（黙らない）。
        - `mcp_locked_nokb=1` では no-KB 評価として追加モデル経路も遮断する。
        """
        if str(self.env.get('mcp_locked_nokb', '0')) == '1':
            raise ConfigError(
                'G1 leak block (env mcp_locked_nokb=1): legacy_js_solve is not allowed '
                'here (the extra legacy model path is closed under the no-KB lock)')
        if self.registry is None or LEGACY_JS_TOOL not in self.registry:
            return {'ok': False, 'skipped': True, 'reason': 'not_registered',
                    'error': 'legacy_js_solve not registered (default OFF; attach it via '
                             'ToolRegistry.attach_legacy_js_solver)'}
        res = self.registry.invoke(LEGACY_JS_TOOL, dict(args), cfg=self.last_cfg,
                                   env=self.env)
        data = dict(res.data or {})
        data['ok'] = bool(res.ok)
        if res.error:
            data['error'] = res.error
        return data

    def _lookup_tool(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if self.registry is None:
            raise ConfigError('registry not injected')
        cfg = self.last_cfg
        name = str(args.get('name', ''))
        if name and name not in self.registry:
            raise ConfigError(f'unknown tool {name!r}')
        try:
            available = self.registry.available(cfg=cfg, env=self.env)
        except Exception:                            # noqa: BLE001 — cfg None は全遮断扱い
            available = []
        return {'name': name or None,
                'available': available,
                'blocked': bool(name) and name not in available,
                'leak_classes': list(CONTROL_KEYS)}

    def _status(self, args: Dict[str, Any]) -> Dict[str, Any]:
        cfg = self.last_cfg
        return {'ok': True,
                'mcp_locked_nokb': str(self.env.get('mcp_locked_nokb', '0')) == '1',
                'profile': getattr(cfg, 'profile', None),
                'config_hash': getattr(cfg, 'config_hash', None),
                'tools': list(TOOL_NAMES)}


def handle_line(line: str, server: McpServer) -> str:
    """1 行の JSON-RPC を処理して 1 行の JSON を返す（stdio ループの単位）。"""
    try:
        req = json.loads(line)
    except json.JSONDecodeError as exc:
        return json.dumps({'jsonrpc': '2.0', 'id': None,
                           'error': {'code': -32700, 'message': f'parse error: {exc}'}},
                          ensure_ascii=False)
    return json.dumps(server.handle(req), ensure_ascii=False, sort_keys=True)


def main(stdin: Any = None, stdout: Any = None) -> int:
    """stdio サーバ本体（1 行 = 1 リクエスト）。OS シェルは一切使わない。"""
    fin = sys.stdin if stdin is None else stdin
    fout = sys.stdout if stdout is None else stdout
    server = McpServer()
    for line in fin:
        line = line.strip()
        if not line:
            continue
        fout.write(handle_line(line, server) + '\n')
        fout.flush()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
