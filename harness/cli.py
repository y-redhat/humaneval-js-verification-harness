# v3/next_modules/harness/cli.py — CLI / REPL 窓口（Step 2）
# LLD §6.1（--profile 必須＋主要軸＋--override・overridden_keys 刻印・`:` と `<TAG>` 分離パーサ）
# ・§2.3（CLI 引数ルール）と 1 対 1。
# 安全性（LLD §5.4）: **OS シェル完全遮断** — subprocess / os.system を使わない。
# 新方針: `--backend openai_compat` ＋接続フラグ（EndpointConfig 7 項目・57 キーの外側）。
#   CLI は接続設定を**検証・刻印するだけ**（localhost ガードはここで fail-fast）。
#   実接続は注入 `adapters_factory` 経由のみ（v1 はモック＝実 HTTP 通信しない）。
from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .api import HarnessEngine, run_seed_list
from .config import (
    ConfigError,
    ENDPOINT_KEYS,
    ENUMS,
    EVAL_SETS,
    EndpointConfig,
    HarnessConfig,
    KEY_DEFAULTS,
    PROFILES,
    parse_override,
)
from .core import RunRequest

__all__ = [
    'build_parser', 'overrides_from_args', 'endpoint_from_args',
    'parse_repl_line', 'repl_loop', 'main', 'probe_n_ctx', 'MIN_N_CTX',
]

_TAG_RE = re.compile(r'^<([A-Za-z_][A-Za-z0-9_]*)>(.*)$', re.S)

# Section 1: 継続生成＋最大入力を支える n_ctx 下限（既定は**警告のみ**・
# `--n-ctx-fail-fast` 明示時のみ即停止）。 EndpointConfig / 57 キーの外側。
MIN_N_CTX = 4096


# --------------------------------------------------------------------- パーサ
def build_parser() -> argparse.ArgumentParser:
    """LLD §2.3: `--profile` 必須＋主要フラグ、その他は `--override key=val`。"""
    p = argparse.ArgumentParser(
        prog='harness.cli',
        description='v3 harness CLI (stdio-safe: no shell subprocess is ever spawned)')
    p.add_argument('--profile', required=True, choices=sorted(PROFILES),
                   help='representative profile (required)')
    # `openai_compat` = 新方針の主役バックエンド（任意のローカルモデル＝OpenAI 互換 HTTP）
    p.add_argument('--backend', choices=sorted(ENUMS['backend']))
    p.add_argument('--engine', choices=('direct', 'planner'))
    p.add_argument('--mode', choices=('FAST', 'PLAN', 'DEEP', 'AUTO'))
    p.add_argument('--task', dest='task_format',
                   choices=('GEN', 'FIX', 'PSEUDO', 'PLAN', 'FIXR'))
    p.add_argument('--eval-set', dest='eval_set', choices=list(EVAL_SETS) + ['unknown_nokb',
                                                                            'custom'])
    p.add_argument('--seed', type=int)
    p.add_argument('--seed-list', dest='seed_list',
                   help='comma separated seeds, e.g. 42,123,2026 (mean +/- SD output)')
    p.add_argument('--spec', help='task spec for one-shot run')
    p.add_argument('--expects-json', dest='expects_json', help='expects payload as JSON text')
    p.add_argument('--override', action='append', default=[], metavar='KEY=VAL',
                   help='override any config key (repeatable); all changed keys are '
                        'stamped into overridden_keys')
    # --- 接続フラグ（EndpointConfig 7 項目・57 キーの外側＝overridden_keys に混ぜない）---
    conn = p.add_argument_group('endpoint (new policy: OpenAI-compatible local model)')
    conn.add_argument('--base-url', dest='base_url', metavar='URL',
                      help='OpenAI-compatible base URL (default http://127.0.0.1:8080/v1; '
                           'a non-localhost host requires --allow-remote-api)')
    conn.add_argument('--model', metavar='NAME',
                      help='model name sent to the server (empty = server default)')
    conn.add_argument('--api-key-env', dest='api_key_env', metavar='ENV_NAME',
                      help='NAME of the environment variable holding the API key '
                           '(raw key values are rejected and never logged)')
    conn.add_argument('--allow-remote-api', dest='allow_remote_api', action='store_true',
                      default=None,
                      help='explicitly allow a non-localhost base_url '
                           '(default: localhost / 127.0.0.1 / ::1 only)')
    conn.add_argument('--timeout', dest='timeout_s', type=float, metavar='SEC',
                      help='HTTP timeout seconds (default 60)')
    conn.add_argument('--max-retries', dest='max_retries', type=int, metavar='N',
                      help='transport retry count (default 0)')
    conn.add_argument('--max-tokens', dest='max_tokens', type=int, metavar='N',
                      help='max_tokens per request (default: server side)')
    conn.add_argument('--n-ctx-fail-fast', dest='n_ctx_fail_fast', action='store_true',
                      help=f'n_ctx < {MIN_N_CTX} (or probe failure) aborts startup '
                           f'(default: warn only, startup continues)')
    p.add_argument('--repl', action='store_true', help='REPL mode (reads stdin lines)')
    p.add_argument('--json', action='store_true', help='machine readable JSON output')
    return p


_AXIS_FLAGS = ('backend', 'engine', 'mode', 'task_format', 'eval_set', 'seed', 'seed_list')


def overrides_from_args(ns: argparse.Namespace) -> Dict[str, Any]:
    """主要軸フラグ＋`--override key=val` を1つの override dict へ（順序は key 昇順で刻印）。"""
    ov: Dict[str, Any] = {}
    for key in _AXIS_FLAGS:
        val = getattr(ns, key, None)
        if val is not None:
            if key == 'seed_list':
                ov[key] = tuple(int(x) for x in str(val).split(',') if x.strip())
            else:
                ov[key] = val
    for text in ns.override:
        k, v = parse_override(text)                  # 未知キー/型不正 = ConfigError
        ov[k] = v
    for k in ov:
        if k not in KEY_DEFAULTS:
            raise ConfigError(f'unknown override key {k!r}')
    return ov


def endpoint_from_args(ns: argparse.Namespace) -> Optional[EndpointConfig]:
    """接続フラグ → `EndpointConfig`（**57 キーの外側**・`overridden_keys` には混ぜない）。

    フラグが1つも無く `--backend` も `openai_compat` でなければ ``None``
    （既存の stage3 / stage4 経路は一切変えない）。
    非ローカルの `--base-url` はここで `ConfigError`（→ 終了コード 2）＝ localhost ガード。
    """
    values = {k: getattr(ns, k, None) for k in ENDPOINT_KEYS}
    if all(v is None for v in values.values()) and getattr(ns, 'backend', None) != 'openai_compat':
        return None
    return EndpointConfig.from_mapping({k: v for k, v in values.items() if v is not None})


# --------------------------------------------------------------------- n_ctx 起動時検査
def _find_n_ctx(doc: Any) -> Optional[int]:
    """`/props`・`/v1/models` 応答から n_ctx を再帰探索（v5 phase1 と同一規則）。"""
    if isinstance(doc, dict):
        v = doc.get('n_ctx')
        if isinstance(v, int):
            return v
        for x in doc.values():
            got = _find_n_ctx(x)
            if got is not None:
                return got
    elif isinstance(doc, list):
        for x in doc:
            got = _find_n_ctx(x)
            if got is not None:
                return got
    return None


def probe_n_ctx(endpoint: Optional[Any], timeout_s: float = 2.0) -> Optional[int]:
    """起動時にサーバの n_ctx を best-effort で取得する。

    - `endpoint is None`（モック既定）なら**一切通信しない** → None。
    - 取得失敗でも**起動は止めない**（None を返す＝呼び出し側が警告のみ）。
    - OS シェルは使わない（urllib のみ・LLD §5.4 遵守）。
    """
    if endpoint is None:
        return None
    try:
        origin = str(endpoint.origin() or '')
    except Exception:
        return None
    if not origin:
        return None
    base = origin[:-3] if origin.endswith('/v1') else origin
    import urllib.request as _ur                      # ローカル import（モック時は未使用）
    for path in ('/props', '/v1/models'):
        try:
            with _ur.urlopen(base + path, timeout=timeout_s) as r:
                doc = json.loads(r.read().decode('utf-8'))
            n = _find_n_ctx(doc)
            if n is not None:
                return int(n)
        except Exception:
            continue
    return None


def _warn(msg: str) -> None:
    """警告は stderr へ（`--json` の stdout を汚さない）。"""
    print(f'WARN: {msg}', file=sys.stderr)


# --------------------------------------------------------------------- REPL パーサ
def parse_repl_line(line: str) -> Tuple[str, Optional[str], str]:
    """`:` コマンドと `<TAG>` 入力を**分離**して解釈（LLD §6.1・共通パーサ）。

    - `':set backend=stage4'` → ``('cmd', 'set', 'backend=stage4')``
    - ``'<GEN>function f(){}'`` → ``('tag', 'GEN', 'function f(){}')``
    - その他 → ``('raw', None, line)``
    OS シェルへは一切渡さない（LLD §5.4 の完全遮断）。
    """
    text = line.rstrip('\n')
    stripped = text.lstrip()
    if stripped.startswith(':'):
        body = stripped[1:].strip()
        name, _, rest = body.partition(' ')
        return 'cmd', (name or None), rest
    m = _TAG_RE.match(stripped)
    if m:
        return 'tag', m.group(1), m.group(2)
    return 'raw', None, text


def repl_loop(lines: Sequence[str], cfg: HarnessConfig,
              engine: Optional[HarnessEngine] = None) -> List[Dict[str, Any]]:
    """REPL: 入力行を共通パーサで処理し、結果行を返す（stdin への直結は main 側）。"""
    engine = engine or HarnessEngine(cfg)
    out: List[Dict[str, Any]] = []
    for line in lines:
        kind, name, payload = parse_repl_line(line)
        if kind == 'cmd' and name == 'quit':
            out.append({'cmd': 'quit'})
            break
        if kind == 'cmd':
            out.append({'cmd': name, 'payload': payload})
            continue
        if kind == 'tag':
            req = RunRequest(item_id=f'repl_{len(out)}', spec=payload)
            outcome = engine.run(req)
            out.append({'tag': name, 'status': outcome.status})
            continue
        out.append({'raw': payload})
    return out


# --------------------------------------------------------------------- main
def main(argv: Optional[Sequence[str]] = None, *, env: Optional[Mapping[str, str]] = None,
         adapters_factory: Optional[Callable[[], Any]] = None) -> int:
    """ワンショット / seed-list / REPL を実行する。戻り値は終了コード（0/2）。

    `adapters_factory` を注入すると実接続アダプタ（例: `GenericAdapters` +
    `OpenAICompatAdapter`）を使える。**v1 の既定はモック＝実 HTTP 通信をしない**。
    """
    parser = build_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    try:
        ov = overrides_from_args(ns)
        cfg = HarnessConfig.from_profile(ns.profile, ov, env=dict(env or {}))
        endpoint = endpoint_from_args(ns)              # 遠隔先はここで ConfigError（rc 2）
        # n_ctx 起動時検査（Section 1）: 既定は警告のみ・--n-ctx-fail-fast で即停止。
        # endpoint が無い（モック既定）なら一切通信しない。
        if endpoint is not None:
            n_ctx = probe_n_ctx(endpoint)
            if n_ctx is None:
                if ns.n_ctx_fail_fast:
                    raise ConfigError(
                        'n_ctx probe failed (server unreachable or n_ctx field missing); '
                        'refusing to start with --n-ctx-fail-fast')
                _warn(f'n_ctx=unknown (probe failed); cannot verify >= {MIN_N_CTX}')
            elif n_ctx < MIN_N_CTX:
                if ns.n_ctx_fail_fast:
                    raise ConfigError(
                        f'n_ctx={n_ctx} < {MIN_N_CTX}; refusing to start with '
                        f'--n-ctx-fail-fast')
                _warn(f'n_ctx={n_ctx} < {MIN_N_CTX}: long generations may be cut')
        expects = json.loads(ns.expects_json) if ns.expects_json else None
        meta = {'endpoint': endpoint.redacted() if endpoint is not None else None}

        if ns.seed_list:
            seeds = tuple(int(x) for x in str(ns.seed_list).split(',') if x.strip())
            report = run_seed_list(cfg, ns.spec or '', seeds=seeds, expects=expects,
                                   adapters_factory=adapters_factory, endpoint=endpoint)
            _emit({**meta, **report}, ns.json)
            return 0

        if ns.repl:
            lines = [ln.rstrip('\n') for ln in sys.stdin] if argv is None else []
            engine = HarnessEngine(cfg,
                                   adapters=adapters_factory() if adapters_factory else None,
                                   endpoint=endpoint)
            report = repl_loop(lines, cfg, engine)
            _emit({'profile': cfg.profile, 'config_hash': cfg.config_hash,
                   'overridden_keys': list(cfg.overridden_keys), **meta, 'repl': report},
                  ns.json)
            return 0

        if not ns.spec:
            parser.error('--spec is required (or use --seed-list / --repl)')
        engine = HarnessEngine(cfg,
                               adapters=adapters_factory() if adapters_factory else None,
                               endpoint=endpoint)
        outcome = engine.run(RunRequest(item_id='cli_0', spec=ns.spec, expects=expects))
        _emit({'status': outcome.status, 'profile': cfg.profile,
               'config_hash': cfg.config_hash,
               'overridden_keys': list(cfg.overridden_keys),
               'budget': outcome.budget,
               'states_visited': list(outcome.states_visited), **meta}, ns.json)
        return 0
    except ConfigError as exc:
        _emit({'error': f'ConfigError: {exc}'}, getattr(ns, 'json', False))
        return 2


def _emit(payload: Dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        for k in sorted(payload):
            print(f'{k}: {payload[k]}')


if __name__ == '__main__':                           # OS シェル直結なし（LLD §5.4）
    raise SystemExit(main())
