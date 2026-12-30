# v3/next_modules/harness/config.py — 57 キー・5 プロファイル・fail-fast・config_hash（Step 1）
# LLD §2（全 57 キー / §2.2 組み合わせ空間 / §2.3 プロファイル / §2.4 fail-fast）と 1 対 1。
# 2026-12-27 最終決裁（DECISION_POINTS §F）を既定値として反映:
#   A-5 α: budget_schedule 既定 = legacy（第3プリセット・stage 無しフラット30）、
#           three_stage/five_stage は明示時のみ、legacy × temp_policy=staged は ConfigError。
#   runner_shim 既定 = True（env 非依存・決定論化）。
#   cap_fallback 1 義固定: False = import 前 env PLANNER_CAP_DICT=off（load_cap_dict('off') は
#   パス解釈で FileNotFoundError＝2026-12-27 実機訂正）/ True = ConfigError("NotImplementedInV1")。
#   評価セット 12 種 / 192 通り、strict/cases の遮断強度は profile、profile を resolved_config に刻印。
# 新方針（Step 2）: `backend` に `openai_compat` を追加し、**57 キーの外側**に
#   `EndpointConfig`（7 項目・localhost 限定・api_key_env 名のみ）を持つ（config_hash 不変）。
# 方針: 標準ライブラリのみ。既存 v3/*.py には依存しない（読み取り参照のみ）。
"""Harness configuration schema, profiles and fail-fast validation."""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

__all__ = [
    'ConfigError', 'KEY_DEFAULTS', 'ENUMS', 'PHASE9_KEYS', 'EVAL_SETS', 'REPL_EVAL_SET',
    'EVAL_SET_ALIASES', 'PROFILES', 'EVAL_PROFILES', 'BUDGET_PRESETS',
    'ENDPOINT_KEYS', 'EndpointConfig', 'is_local_host', 'is_local_url',
    'validate_config', 'normalize_eval_set', 'parse_override',
    'HarnessConfig', 'config_hash_of',
]


class ConfigError(Exception):
    """起動時 fail-fast 違反（LLD §2.4）。黙殺・警告への格下げは禁止。"""


# --------------------------------------------------------------------- enums
ENUMS: Dict[str, Tuple[str, ...]] = {
    # `openai_compat` は新方針（任意のローカルモデル＝OpenAI 互換 HTTP）の主役バックエンド。
    # 既存 `stage3` / `stage4`（旧超小型 JS モデル側）はそのまま維持する。
    'backend': ('stage3', 'stage4', 'openai_compat'),
    'engine': ('direct', 'planner'),
    'mode': ('FAST', 'PLAN', 'DEEP', 'AUTO'),
    'task_format': ('GEN', 'FIX', 'PSEUDO', 'PLAN', 'FIXR'),
    'temp_policy': ('legacy', 'staged'),
    'budget_schedule': ('legacy', 'three_stage', 'five_stage'),
    'low_conf_metric': ('first_lp', 'mean_lp', 'min_lp'),
    'unknown_classifier': ('legacy_bool', 'five_class'),
    'think_why_mode': ('legacy', 'split_tags'),
    'supervisor_mode': ('off', 'audit_rules', 'intervene'),
    'supervisor_adapter': ('none', 'local_rules', 'pluggable'),
}

# --------------------------------------------------------------------- eval sets
# 12 種（✅ 最終決裁 4・`exp` を含む）。`custom` は REPL 任意実行用で12 種に数えない。
EVAL_SETS: Tuple[str, ...] = (
    'unknown_nokb_cases', 'unknown_kb', 'unsupported', 'comp_holdout', 'comp_seen',
    'wiring', 'rw_hold', 'fix_seen', 'fix_unseen', 'plan', 'fixr', 'exp',
)
REPL_EVAL_SET = 'custom'
EVAL_SET_ALIASES: Dict[str, str] = {'unknown_nokb': 'unknown_nokb_cases'}
# `unknown_nokb_strict` は eval_set の値ではない（profile=eval_nokb_strict を使う）。


# --------------------------------------------------------------------- 57 keys
# LLD §2.1 の表を機械的に転記（区分ごとの件数: A4 B5 C8 D3 E9 F11 G4 H3 I3 J7 = 57）。
# 最終決裁による既定値差分（LLD から）: runner_shim False→True、budget_schedule five_stage→legacy。
KEY_DEFAULTS: Dict[str, Any] = {
    # A. 主軸（4）
    'backend': 'stage3',
    'engine': 'direct',
    'mode': 'AUTO',
    'task_format': 'GEN',
    # B. 後処理・互換（5）
    'strip_tags': False,
    'strip_fallback_to_fn': True,
    'cap_fallback': False,
    'expects_strict': False,
    'runner_shim': True,                     # ✅ 決裁 (a): 既定 True・env 非依存
    # C. 評価・リーク遮断（8）
    'eval_set': None,
    'allow_unstripped_stage4_eval': False,
    'use_kb': False,
    'use_patterns': False,
    'use_prim_graph': False,
    'use_alias_dict': False,
    'use_web': False,
    'allow_web_on_missing': False,
    # D. シード（3）— C-1-2 決裁: 42 固定・分離・平均±SD
    'seed': 42,
    'seed_offset': 0,
    'seed_list': (),
    # E. 温度・多数決（9）
    'temp_policy': 'legacy',
    'cluster_by_value': False,
    'accept_threshold': None,                # None = バイパス（1 フラグ化）
    'shortest_rep': False,
    'tie_allow_verified': False,
    'two_axis_replan': False,
    'low_conf_metric': 'first_lp',
    'low_conf_threshold': -1.5,
    'max_replans': 1,
    # F. ループ・予算（11）
    'enforce_limits': False,
    'budget_schedule': 'legacy',             # ✅ A-5 α: engine フラット30 相当（engine.py:403-407）
    'sample_limit': 30,
    'depth_limit': 2,
    'max_primitives': 5,
    'fix_max_retries': 2,
    'inject_retry': True,
    'inject_first_lp_gate': -25.0,
    'helper_gen_loop': False,
    'helper_gen_max': 3,
    'helper_gen_depth': 2,
    # G. ルーティング・出力（4）
    'unknown_classifier': 'legacy_bool',
    'embed_secondary': False,
    'think_why_mode': 'legacy',
    'eval_hashes_path': None,
    # H. 監視（3）
    'supervisor_mode': 'off',
    'supervisor_adapter': 'none',
    'supervisor_max_calls': 3,
    # I. ログ・閉ループ（3）
    'record_correct_seq': False,
    'feedback_dump_path': None,
    'trace_out': None,
    # J. Phase 9 予約（7）
    'distant_inject': False,
    'gate_near': -25.0,
    'gate_mid': -30.0,
    'gate_far': -35.0,
    'prompt_seed_prefix': False,
    'router_temp': 1.0,
    'ssot_dsc': False,
}

PHASE9_KEYS: Tuple[str, ...] = (
    'distant_inject', 'gate_near', 'gate_mid', 'gate_far',
    'prompt_seed_prefix', 'router_temp', 'ssot_dsc',
)

# A-5 α: 第3プリセット。いずれも合計 30（legacy = stage 無しフラット30）。
BUDGET_PRESETS: Dict[str, Tuple[int, ...]] = {
    'legacy': (30,),
    'three_stage': (11, 10, 9),
    'five_stage': (1, 5, 10, 5, 9),
}

# --------------------------------------------------------------------- profiles（LLD §2.3・5 種）
PROFILES: Dict[str, Dict[str, Any]] = {
    'baseline_legacy': {
        'backend': 'stage3', 'engine': 'direct', 'strip_tags': False,
        'supervisor_mode': 'off', 'supervisor_adapter': 'none',
    },
    'eval_nokb_strict': {
        'engine': 'planner', 'supervisor_mode': 'off', 'supervisor_adapter': 'none',
        'use_kb': False, 'use_patterns': False, 'use_prim_graph': False,
        'use_alias_dict': False, 'use_web': False,
    },
    'eval_nokb_cases': {
        'engine': 'planner', 'supervisor_mode': 'off', 'supervisor_adapter': 'none',
        'use_kb': False, 'use_alias_dict': False, 'use_web': False,
    },
    'eval_kb': {
        'engine': 'planner', 'supervisor_mode': 'off', 'supervisor_adapter': 'none',
        'use_kb': True, 'use_web': False,
    },
    'prod_hybrid': {
        'backend': 'stage4', 'engine': 'planner', 'strip_tags': True,
        'use_kb': True, 'use_patterns': True, 'use_prim_graph': True,
        'use_alias_dict': True,
        'accept_threshold': 0.70, 'cluster_by_value': True, 'shortest_rep': True,
        'supervisor_mode': 'audit_rules', 'supervisor_adapter': 'local_rules',
    },
}
EVAL_PROFILES: Tuple[str, ...] = ('eval_nokb_strict', 'eval_nokb_cases', 'eval_kb')

# G1 の遮断集合（profile 層）
_G1_STRICT_KEYS: Tuple[str, ...] = (
    'use_kb', 'use_patterns', 'use_prim_graph', 'use_alias_dict', 'use_web',
)
_G1_CASES_KEYS: Tuple[str, ...] = ('use_kb', 'use_alias_dict', 'use_web')
_G1_EVAL_SET_KEYS: Tuple[str, ...] = ('use_kb', 'use_alias_dict', 'use_web')
_G1_LOCKED_KEYS: Tuple[str, ...] = (
    'use_kb', 'use_patterns', 'use_prim_graph', 'use_alias_dict', 'use_web',
)

_STAGE3_FORBIDDEN_TASKS = ('PLAN', 'FIXR')
_STRIP_REQUIRED_TASKS = ('GEN', 'FIX', 'PSEUDO')
# 出力に思考タグが混じるバックエンド（D2 ゲート対象）。`openai_compat` は新方針の主役。
_STRIP_BACKENDS = ('stage4', 'openai_compat')

_UNBOUNDED = 10 ** 9


# --------------------------------------------------------------------- eval_set 正規化
def normalize_eval_set(value: Any) -> Tuple[Optional[str], Optional[str]]:
    """LLD §2.4-1。`unknown_nokb` → `unknown_nokb_cases`（alias 元を記録）。

    `unknown_nokb_strict` は eval_set の値でない（✅ 最終決裁 4）→ ConfigError で
    `profile=eval_nokb_strict` の使用を案内する。
    """
    if value is None:
        return None, None
    if not isinstance(value, str):
        raise ConfigError(f'eval_set must be str or None, got {type(value).__name__}')
    if value == 'unknown_nokb_strict':
        raise ConfigError(
            'eval_set="unknown_nokb_strict" is not a valid dataset name '
            '(final ruling 4: strict/cases strength is selected by profile). '
            'Use profile="eval_nokb_strict" with eval_set="unknown_nokb_cases".'
        )
    if value in EVAL_SET_ALIASES:
        return EVAL_SET_ALIASES[value], value
    if value in EVAL_SETS or value == REPL_EVAL_SET:
        return value, None
    raise ConfigError(f'unknown eval_set {value!r} (valid: {", ".join(EVAL_SETS)} or "custom")')


# --------------------------------------------------------------------- 型・enum 検査
def _check_type(key: str, value: Any, default: Any) -> Any:
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ConfigError(f'{key} must be bool, got {type(value).__name__}: {value!r}')
        return value
    if isinstance(default, int):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ConfigError(f'{key} must be int, got {type(value).__name__}: {value!r}')
        return value
    if isinstance(default, float):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ConfigError(f'{key} must be float, got {type(value).__name__}: {value!r}')
        return float(value)
    if isinstance(default, tuple):
        if not isinstance(value, (tuple, list)):
            raise ConfigError(f'{key} must be tuple/list of int, got {type(value).__name__}')
        out = []
        for x in value:
            if not isinstance(x, int) or isinstance(x, bool):
                raise ConfigError(f'{key} entries must be int, got {x!r}')
            out.append(int(x))
        return tuple(out)
    if default is None:
        if key in ('eval_set', 'eval_hashes_path', 'feedback_dump_path', 'trace_out'):
            if value is not None and not isinstance(value, str):
                raise ConfigError(f'{key} must be str or None, got {type(value).__name__}')
            return value
        return value
    # str default
    if not isinstance(value, str):
        raise ConfigError(f'{key} must be str, got {type(value).__name__}: {value!r}')
    if key in ENUMS and value not in ENUMS[key]:
        raise ConfigError(f'{key} must be one of {ENUMS[key]}, got {value!r}')
    return value


# --------------------------------------------------------------------- validate_config
def validate_config(
    values: Mapping[str, Any],
    *,
    profile: str,
    env: Optional[Mapping[str, str]] = None,
    supervisor_injected: bool = False,
) -> Tuple[Dict[str, Any], list, Optional[str]]:
    """LLD §2.4 の fail-fast 8 項。正規化済み dict・警告リスト・alias 元を返す。

    違反はすべて ``ConfigError``（黙殺禁止）。順序: 未知キー/型/enum → eval_set 正規化 →
    Phase 9 → 矛盾（legacy×staged / cap_fallback）→ G1（profile / eval_set / env）→
    stage3 制限 → stage4 strip → 監視整合 → eval_hashes → 警告収集。
    """
    if profile not in PROFILES:
        raise ConfigError(f'unknown profile {profile!r} (valid: {", ".join(PROFILES)})')
    env = os.environ if env is None else env

    # --- 未知キー・型・enum ---
    unknown = [k for k in values if k not in KEY_DEFAULTS]
    if unknown:
        raise ConfigError(f'unknown config key(s): {", ".join(sorted(unknown))}')
    norm: Dict[str, Any] = {}
    for k in KEY_DEFAULTS:
        norm[k] = _check_type(k, values[k], KEY_DEFAULTS[k])

    warns: list = []

    # --- 1. eval_set 正規化 ---
    norm['eval_set'], alias_from = normalize_eval_set(norm['eval_set'])

    # --- Phase 9 予約キー（LLD §2.4-7）---
    for k in PHASE9_KEYS:
        if norm[k] != KEY_DEFAULTS[k]:
            raise ConfigError(
                f'NotImplementedInV1: {k}={norm[k]!r} is Phase 9 reserved '
                f'(default {KEY_DEFAULTS[k]!r}); non-default is not silently ignored.'
            )

    # --- 7a. 矛盾・サイレント無視の禁止 ---
    # ✅ 最終決裁 1: budget_schedule=legacy × temp_policy=staged は禁止。
    if norm['budget_schedule'] == 'legacy' and norm['temp_policy'] == 'staged':
        raise ConfigError(
            'budget_schedule="legacy" (flat 30) cannot be combined with '
            'temp_policy="staged" (stage-wise warming): no stages exist in a flat budget.'
        )
    # ✅ 最終決裁 3: cap_fallback 1 義固定 — True（wrapper 差し替え）は v1 未実装。
    if norm['cap_fallback'] is True:
        raise ConfigError(
            'NotImplementedInV1: cap_fallback=True (wrapper path) is not implemented in v1; '
            "use cap_fallback=False (= set env PLANNER_CAP_DICT=off BEFORE importing planner; "
            "load_cap_dict('off') treats 'off' as a file path and raises FileNotFoundError). "
            'Silently ignoring the flag is prohibited (NG-3).'
        )
    if norm['allow_web_on_missing'] and not norm['use_web']:
        raise ConfigError('allow_web_on_missing=True requires use_web=True')
    th = norm['accept_threshold']
    if th is not None:
        if isinstance(th, bool) or not isinstance(th, (int, float)):
            raise ConfigError(f'accept_threshold must be float or None, got {th!r}')
        if not (0.5 < float(th) <= 1.0):
            raise ConfigError(f'accept_threshold must be in (0.5, 1.0] or None, got {th!r}')
    if norm['helper_gen_loop'] and (norm['helper_gen_max'] < 1 or norm['helper_gen_depth'] < 1):
        raise ConfigError('helper_gen_loop=True requires helper_gen_max >= 1 and helper_gen_depth >= 1')
    if norm['enforce_limits'] and sum(BUDGET_PRESETS[norm['budget_schedule']]) > norm['sample_limit']:
        raise ConfigError(
            f'enforce_limits=True: budget_schedule={norm["budget_schedule"]} sums to '
            f'{sum(BUDGET_PRESETS[norm["budget_schedule"]])} > sample_limit={norm["sample_limit"]}'
        )

    # --- 2. Gate G1（✅ 最終決裁 4: profile 分離）---
    def _blocked(keys: Sequence[str], reason: str, forbid_intervene: bool = True) -> None:
        for k in keys:
            if norm[k]:
                raise ConfigError(f'G1 leak block ({reason}): {k}=True is not allowed here')
        if forbid_intervene and norm['supervisor_mode'] == 'intervene':
            raise ConfigError(f'G1 leak block ({reason}): supervisor_mode="intervene" is not allowed here')

    # ① profile（strict 強度）
    if profile == 'eval_nokb_strict':
        _blocked(_G1_STRICT_KEYS, 'profile=eval_nokb_strict')
    # ② profile（cases / kb 強度）
    elif profile == 'eval_nokb_cases':
        _blocked(_G1_CASES_KEYS, 'profile=eval_nokb_cases')
    elif profile == 'eval_kb':
        _blocked(('use_web',), 'profile=eval_kb')
    # eval プロファイルは supervisor_mode を off に強制（LLD §2.3）
    if profile in EVAL_PROFILES and norm['supervisor_mode'] != 'off':
        raise ConfigError(
            f'profile={profile} requires supervisor_mode="off" (got {norm["supervisor_mode"]!r})'
        )
    # ③ eval_set（データセット不変・正規化後）
    if norm['eval_set'] in ('unknown_nokb_cases', 'unsupported'):
        _blocked(_G1_EVAL_SET_KEYS, f'eval_set={norm["eval_set"]}')
    # 環境 mcp_locked_nokb=1（LLD §2.4-2 bullet3）
    if str(env.get('mcp_locked_nokb', '0')) == '1':
        _blocked(_G1_LOCKED_KEYS, 'env mcp_locked_nokb=1')

    # --- 3. stage3 タスク制限 ---
    if norm['backend'] == 'stage3' and norm['task_format'] in _STAGE3_FORBIDDEN_TASKS:
        raise ConfigError(f'backend="stage3" does not allow task_format={norm["task_format"]!r}')

    # --- 4. stage4 / openai_compat strip 漏れ防止 ---
    if (norm['backend'] in _STRIP_BACKENDS and norm['task_format'] in _STRIP_REQUIRED_TASKS
            and not norm['strip_tags']):
        if norm['eval_set'] is not None and not norm['allow_unstripped_stage4_eval']:
            raise ConfigError(
                'backend eval with strip_tags=False requires allow_unstripped_stage4_eval=True '
                '(D2 task gate; stripped run is mandatory for GEN/FIX/PSEUDO)'
            )
        if norm['eval_set'] is None:
            warns.append('stage4 ad-hoc run without strip_tags (no eval_set): strip gate not enforced')

    # --- 5. 監視アダプタ整合 ---
    if norm['supervisor_mode'] == 'audit_rules' and norm['supervisor_adapter'] != 'local_rules':
        raise ConfigError('supervisor_mode="audit_rules" requires supervisor_adapter="local_rules"')
    if norm['supervisor_mode'] == 'intervene':
        if norm['supervisor_adapter'] != 'pluggable':
            raise ConfigError('supervisor_mode="intervene" requires supervisor_adapter="pluggable"')
        if not supervisor_injected:
            raise ConfigError('supervisor_mode="intervene" requires an injected supervisor object')

    # --- 6. eval_hashes 必須化 ---
    if norm['feedback_dump_path'] is not None or norm['use_web']:
        if not norm['eval_hashes_path']:
            raise ConfigError('eval_hashes_path is required when feedback_dump_path is set or use_web=True')
        try:
            with open(norm['eval_hashes_path'], 'rb') as fh:
                fh.read(1)
        except OSError as exc:
            raise ConfigError(f'eval_hashes_path not readable: {norm["eval_hashes_path"]!r} ({exc})')

    # --- 警告（起動ログへ。ConfigError にはしない）---
    if norm['use_patterns']:
        warns.append('use_patterns=True: holdout sync (build_patterns.py 12->15 tid) may not be applied')
    if not norm['enforce_limits'] and (
            norm['sample_limit'] != KEY_DEFAULTS['sample_limit']
            or norm['depth_limit'] != KEY_DEFAULTS['depth_limit']
            or norm['max_primitives'] != KEY_DEFAULTS['max_primitives']):
        warns.append('enforce_limits=False with non-default sample_limit/depth_limit/max_primitives')

    return norm, warns, alias_from


# --------------------------------------------------------------------- config_hash
def config_hash_of(resolved: Mapping[str, Any]) -> str:
    """正規化済み resolved_config の SHA-256 先頭 12 文字（LLD §2.4-8・Gate G3）。

    ハッシュ対象 = 57 キー ＋ `profile`（遮断強度に効くため含める）。
    `overridden_keys` / `eval_set_alias_from` / `warnings` は経路メタなので除外（決定的な
    実効設定のみで同じハッシュになる）。
    """
    payload = {k: resolved[k] for k in KEY_DEFAULTS}
    payload['profile'] = resolved['profile']
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()[:12]


# --------------------------------------------------------------------- override パーサ
def _coerce(key: str, raw: str) -> Any:
    default = KEY_DEFAULTS[key]
    if isinstance(default, bool):
        low = raw.lower()
        if low in ('true', '1', 'yes', 'on'):
            return True
        if low in ('false', '0', 'no', 'off'):
            return False
        raise ConfigError(f'{key}: cannot parse bool from {raw!r}')
    if isinstance(default, int):
        try:
            return int(raw, 10)
        except ValueError:
            raise ConfigError(f'{key}: cannot parse int from {raw!r}')
    if isinstance(default, float):
        try:
            return float(raw)
        except ValueError:
            raise ConfigError(f'{key}: cannot parse float from {raw!r}')
    if isinstance(default, tuple):          # seed_list: "42,123,2026"
        try:
            return tuple(int(x) for x in raw.split(',') if x.strip() != '')
        except ValueError:
            raise ConfigError(f'{key}: cannot parse int tuple from {raw!r}')
    if default is None:
        if raw.lower() in ('none', 'null'):
            return None
        if key == 'accept_threshold':        # None 既定の数値キー
            try:
                return float(raw)
            except ValueError:
                raise ConfigError(f'{key}: cannot parse float from {raw!r}')
        return raw
    if key in ENUMS and raw not in ENUMS[key]:
        raise ConfigError(f'{key} must be one of {ENUMS[key]}, got {raw!r}')
    return raw


def parse_override(text: str) -> Tuple[str, Any]:
    """`--override key=val` を (key, 型変換済み value) にする。未知キー/型不正 = ConfigError。"""
    if '=' not in text:
        raise ConfigError(f'override must be key=value, got {text!r}')
    key, _, raw = text.partition('=')
    key = key.strip()
    if key not in KEY_DEFAULTS:
        raise ConfigError(f'unknown override key {key!r}')
    return key, _coerce(key, raw.strip())


# --------------------------------------------------------------------- endpoint（新方針・57 キーの外側）
# 新方針（2026-12-27 転換）の主役 = 任意のローカルモデル（既定は llama.cpp `llama-server` の
# `/v1/chat/completions` 等。Ollama / LM Studio / 外部 OpenAI 互換 API も**同一口**）。
# **EndpointConfig は 57 キーの外側**に置く（`config_hash` と Step 1 テストを壊さないため）。
# - 外部ホストへの送信は `allow_remote_api=True` 明示時のみ（既定は localhost / 127.0.0.1 / ::1）。
# - API キーは**環境変数名**（`api_key_env`）で受け取る。生値はここに渡さないし、
#   ログ・`resolved_config.json` にも出さない（`redacted()` 経由でしか出さない）。
ENDPOINT_KEYS: Tuple[str, ...] = (
    'base_url', 'model', 'api_key_env', 'allow_remote_api',
    'timeout_s', 'max_retries', 'max_tokens',
)

_ENV_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
_LOCAL_HOSTS = frozenset(('localhost', '127.0.0.1', '::1', '0.0.0.0'))


def is_local_host(host: str) -> bool:
    """localhost / 127.0.0.1 / ::1（＋ 127.0.0.0/8）のみをローカルとみなす。"""
    h = str(host or '').strip().lower().rstrip('.')
    if h in _LOCAL_HOSTS:
        return True
    return h.startswith('127.')


def is_local_url(url: str) -> bool:
    try:
        parts = urlsplit(str(url))
    except ValueError:
        return False
    return is_local_host(parts.hostname or '')


@dataclass(frozen=True)
class EndpointConfig:
    """OpenAI 互換 HTTP エンドポイントの接続設定（7 項目・57 キーの外側）。"""

    base_url: str = 'http://127.0.0.1:8080/v1'   # llama.cpp llama-server の既定ポート
    model: str = ''                              # 空 = サーバ既定モデル（llama-server は無視可）
    api_key_env: Optional[str] = None            # **環境変数名**（生値は受け取らない）
    allow_remote_api: bool = False               # 既定 False = localhost 限定
    timeout_s: float = 60.0
    max_retries: int = 0
    max_tokens: Optional[int] = None

    # -- 構築・検査 ----------------------------------------------------
    @classmethod
    def from_mapping(cls, values: Optional[Mapping[str, Any]] = None) -> 'EndpointConfig':
        d = dict(values or {})
        unknown = [k for k in d if k not in ENDPOINT_KEYS]
        if unknown:
            raise ConfigError(f'unknown endpoint key(s): {", ".join(sorted(unknown))}')
        return cls(**d).validate()

    def validate(self) -> 'EndpointConfig':
        """fail-fast。違反はすべて ConfigError（黙殺・自動フォールバック禁止）。"""
        url = str(self.base_url or '')
        if not url:
            raise ConfigError('base_url must not be empty')
        try:
            parts = urlsplit(url)
        except ValueError as exc:
            raise ConfigError(f'base_url not parseable: {url!r} ({exc})')
        if parts.scheme not in ('http', 'https'):
            raise ConfigError(f'base_url scheme must be http/https, got {parts.scheme!r}')
        if not parts.hostname:
            raise ConfigError(f'base_url has no host: {url!r}')
        if parts.username is not None or parts.password is not None:
            raise ConfigError(
                'base_url must not embed credentials; pass them via api_key_env '
                '(API keys never enter URLs / logs / resolved_config.json)')
        if parts.query or parts.fragment:
            raise ConfigError(
                'base_url must not carry query/fragment (a key could leak into logs); '
                'use request options instead')
        if not (self.allow_remote_api or is_local_host(parts.hostname)):
            raise ConfigError(
                f'RemoteApiNotAllowed: base_url host {parts.hostname!r} is not '
                'localhost/127.0.0.1/::1; set allow_remote_api=True explicitly to send '
                'data to a remote host (default is localhost only)')
        if self.api_key_env is not None:
            name = str(self.api_key_env)
            if not _ENV_NAME_RE.match(name):
                raise ConfigError(
                    f'api_key_env must be an ENVIRONMENT VARIABLE NAME (got {name!r}); '
                    'raw API keys are never accepted here')
        if not isinstance(self.timeout_s, (int, float)) or isinstance(self.timeout_s, bool) \
                or float(self.timeout_s) <= 0:
            raise ConfigError(f'timeout_s must be > 0, got {self.timeout_s!r}')
        if not isinstance(self.max_retries, int) or isinstance(self.max_retries, bool) \
                or self.max_retries < 0:
            raise ConfigError(f'max_retries must be int >= 0, got {self.max_retries!r}')
        if self.max_tokens is not None and (
                not isinstance(self.max_tokens, int) or isinstance(self.max_tokens, bool)
                or self.max_tokens <= 0):
            raise ConfigError(f'max_tokens must be int > 0 or None, got {self.max_tokens!r}')
        if not isinstance(self.model, str):
            raise ConfigError(f'model must be str, got {type(self.model).__name__}')
        return self

    # -- 使用 -----------------------------------------------------------
    def url_for(self, path: str) -> str:
        return str(self.base_url).rstrip('/') + '/' + str(path).lstrip('/')

    def api_key(self, env: Optional[Mapping[str, str]] = None) -> Optional[str]:
        """API キーは `api_key_env` が指す環境変数からだけ読む（生値の受け付け口は無い）。"""
        if not self.api_key_env:
            return None
        src = os.environ if env is None else env
        val = src.get(str(self.api_key_env))
        return str(val) if val else None

    def origin(self) -> str:
        """ログ用の origin（scheme://host[:port]/path）。 userinfo / query / fragment は持たない。"""
        parts = urlsplit(str(self.base_url))
        host = parts.hostname or ''
        netloc = f'[{host}]' if ':' in host else host
        try:
            port = parts.port
        except ValueError:
            port = None
        if port:
            netloc = f'{netloc}:{port}'
        path = parts.path.rstrip('/')
        return f'{parts.scheme}://{netloc}{path}'

    def redacted(self, env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
        """ログ / `resolved_config.json` 用。**API キー生値は絶対に含めない**。"""
        return {
            'base_url': self.origin(),
            'model': self.model,
            'api_key_env': self.api_key_env,
            'api_key_set': self.api_key(env) is not None,
            'allow_remote_api': bool(self.allow_remote_api),
            'timeout_s': float(self.timeout_s),
            'max_retries': int(self.max_retries),
            'max_tokens': self.max_tokens,
        }


# --------------------------------------------------------------------- HarnessConfig
class HarnessConfig:
    """検証済み設定（57 キー）＋実行メタ（profile / overridden_keys / alias / warnings / hash）。"""

    __slots__ = ('_v', 'profile', 'overridden_keys', 'eval_set_alias_from',
                 'warnings', 'config_hash')

    def __init__(
        self,
        values: Mapping[str, Any],
        profile: str,
        overridden_keys: Sequence[str] = (),
        env: Optional[Mapping[str, str]] = None,
        supervisor_injected: bool = False,
    ) -> None:
        norm, warns, alias_from = validate_config(
            values, profile=profile, env=env, supervisor_injected=supervisor_injected)
        self._v = norm
        self.profile = profile
        self.overridden_keys = tuple(sorted(set(overridden_keys)))
        self.eval_set_alias_from = alias_from
        self.warnings = tuple(warns)
        self.config_hash = config_hash_of({**norm, 'profile': profile})

    # -- attribute / mapping access -----------------------------------
    def __getattr__(self, name: str) -> Any:
        try:
            return self._v[name]
        except KeyError:
            raise AttributeError(name)

    def __getitem__(self, key: str) -> Any:
        return self._v[key]

    def __contains__(self, key: str) -> bool:
        return key in self._v

    def get(self, key: str, default: Any = None) -> Any:
        return self._v.get(key, default)

    def as_dict(self) -> Dict[str, Any]:
        """57 キーのコピー（実効設定のみ）。"""
        return dict(self._v)

    def resolved_dict(self) -> Dict[str, Any]:
        """`resolved_config.json` / JSONL 刻印用（57 キー ＋ profile ＋ メタ）。"""
        out = dict(self._v)
        out['profile'] = self.profile
        out['config_hash'] = self.config_hash
        out['overridden_keys'] = list(self.overridden_keys)
        out['eval_set_alias_from'] = self.eval_set_alias_from
        out['warnings'] = list(self.warnings)
        return out

    def write_resolved_config(self, path: str) -> str:
        """Gate G3: 中身まで事後監査できるサイドカーを書く（呼び出し側が書込先を保証）。"""
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(self.resolved_dict(), fh, sort_keys=True, ensure_ascii=False, indent=2)
        return path

    # -- constructors ---------------------------------------------------
    @classmethod
    def from_profile(
        cls,
        profile: str,
        overrides: Optional[Mapping[str, Any]] = None,
        env: Optional[Mapping[str, str]] = None,
        supervisor_injected: bool = False,
    ) -> 'HarnessConfig':
        """`HarnessConfig.from_profile(name, overrides)`（LLD §2.3 / §9）。"""
        if profile not in PROFILES:
            raise ConfigError(f'unknown profile {profile!r} (valid: {", ".join(PROFILES)})')
        base = dict(KEY_DEFAULTS)
        base.update(PROFILES[profile])
        ov = dict(overrides or {})
        # eval 系は stage4 / openai_compat なら strip 必須（LLD §2.3「stage4 時 True」。
        # 明示 override で解除可 → そのとき §2.4-4 の D2 ゲートが担保）
        eff_backend = ov.get('backend', base.get('backend'))
        if profile in EVAL_PROFILES and eff_backend in _STRIP_BACKENDS and 'strip_tags' not in ov:
            base['strip_tags'] = True
        base.update(ov)
        return cls(base, profile, overridden_keys=tuple(ov),
                   env=env, supervisor_injected=supervisor_injected)

    @classmethod
    def from_values(
        cls,
        values: Optional[Mapping[str, Any]] = None,
        profile: str = 'baseline_legacy',
        env: Optional[Mapping[str, str]] = None,
        supervisor_injected: bool = False,
    ) -> 'HarnessConfig':
        """既定＋部分 override を検証して組み立てる（テスト・REPL 用）。"""
        base = dict(KEY_DEFAULTS)
        ov = dict(values or {})
        base.update(ov)
        return cls(base, profile, overridden_keys=tuple(ov),
                   env=env, supervisor_injected=supervisor_injected)
