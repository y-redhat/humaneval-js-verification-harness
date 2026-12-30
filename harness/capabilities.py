# v3/next_modules/harness/capabilities.py — ④ modelCapabilities の単一定義
#
# 目的: モデル・プロバイダごとの「型」を 1 か所のデータで持ち、本体コードから文字列判定
#      （if "deepseek" in model: ...）を完全撤去する。
# 解決順（3 層オーバーライド）:
#   1) model 名デフォルト（MODEL_CAPABILITIES）
#   2) ビルド/プロバイダ上書き（PROVIDER_OVERRIDES: 例 llama_cpp_b13735）
#   3) 実行時 override（環境変数 HARNESS_CAP_<FIELD> または引数 runtime_override）
# 未知モデル名は**サイレント推定しない**: warnings に記録し、最保守デフォルトに落とす
#   （chars_per_token_p10=2.0, logprobs_mode="none", thought_tag_style="think"）。
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

__all__ = [
    'CAPABILITY_FIELDS', 'MODEL_CAPABILITIES', 'PROVIDER_OVERRIDES',
    'CONSERVATIVE_UNKNOWN', 'resolve_capabilities', 'from_env', 'capability_table_json',
]

CAPABILITY_FIELDS: Tuple[str, ...] = (
    'model_family', 'thought_tag_style', 'logprobs_mode', 'supports_prefix_cache',
    'default_n_ctx', 'recommended_max_tokens', 'stop_tokens', 'chars_per_token_p10',
)

# --- model 名 → ケイパビリティ（完全一致キーのみ。部分一致・推測は禁止） --------------
_MODEL_CAPABILITIES: Dict[str, Dict[str, Any]] = {
    'qwen2.5-coder-1.5b-instruct-q4_k_m': {
        'model_family': 'qwen2.5-coder', 'thought_tag_style': 'none',
        'logprobs_mode': 'openai_chat', 'supports_prefix_cache': True,
        'default_n_ctx': 4096, 'recommended_max_tokens': 1024,
        'stop_tokens': ['\nfunction ', '\n/*', '\n//', '\nconsole.log'],
        'chars_per_token_p10': 2.4,
    },
    'qwen2.5-coder-3b-instruct-q4_k_m': {
        'model_family': 'qwen2.5-coder', 'thought_tag_style': 'none',
        'logprobs_mode': 'openai_chat', 'supports_prefix_cache': True,
        'default_n_ctx': 4096, 'recommended_max_tokens': 1024,
        'stop_tokens': ['\nfunction ', '\n/*', '\n//', '\nconsole.log'],
        'chars_per_token_p10': 2.4,
    },
    'qwen2.5-coder-7b-instruct-q4_k_m': {
        'model_family': 'qwen2.5-coder', 'thought_tag_style': 'none',
        'logprobs_mode': 'openai_chat', 'supports_prefix_cache': True,
        'default_n_ctx': 4096, 'recommended_max_tokens': 1024,
        'stop_tokens': ['\nfunction ', '\n/*', '\n//', '\nconsole.log'],
        'chars_per_token_p10': 2.4,
    },
    'deepseek-r1-distill': {
        'model_family': 'deepseek-r1-distill', 'thought_tag_style': 'think',
        'logprobs_mode': 'openai_chat', 'supports_prefix_cache': True,
        'default_n_ctx': 4096, 'recommended_max_tokens': 2048,
        'stop_tokens': [], 'chars_per_token_p10': 2.2,
    },
    'stage4_moe': {
        'model_family': 'stage4_moe', 'thought_tag_style': 'stage4_tags',
        'logprobs_mode': 'none', 'supports_prefix_cache': False,
        'default_n_ctx': 512, 'recommended_max_tokens': 160,
        'stop_tokens': ['<EOS>'], 'chars_per_token_p10': 2.0,
    },
    'openai_api': {
        'model_family': 'openai_api', 'thought_tag_style': 'none',
        'logprobs_mode': 'openai_chat', 'supports_prefix_cache': True,
        'default_n_ctx': 128000, 'recommended_max_tokens': 1024,
        'stop_tokens': [], 'chars_per_token_p10': 2.6,
    },
}

# --- ビルド/プロバイダ上書き（2 層目） --------------------------------------------
_PROVIDER_OVERRIDES: Dict[str, Dict[str, Any]] = {
    'llama_cpp_b13735': {
        # b13735 は OpenAI 互換 logprobs.content を返す（Phase 0 スモークで確認）。
        # 仕様差が出た場合のみここを直す（本体コードは触らない）。
        'logprobs_mode': 'openai_chat',
    },
    'llama_cpp_b13731': {'logprobs_mode': 'openai_chat'},
}

# --- 未知モデルの最保守デフォルト ------------------------------------------------
CONSERVATIVE_UNKNOWN: Dict[str, Any] = {
    'model_family': 'unknown', 'thought_tag_style': 'think',
    'logprobs_mode': 'none', 'supports_prefix_cache': False,
    'default_n_ctx': 4096, 'recommended_max_tokens': 1024,
    'stop_tokens': [], 'chars_per_token_p10': 2.0,
}

_MODEL_CAPABILITIES_LIST = _MODEL_CAPABILITIES
_PROVIDER_OVERRIDES_LIST = _PROVIDER_OVERRIDES
MODEL_CAPABILITIES = _MODEL_CAPABILITIES_LIST
PROVIDER_OVERRIDES = _PROVIDER_OVERRIDES_LIST

_ENV_PREFIX = 'HARNESS_CAP_'

#: 環境変数で上書き可能なフィールド型（bool/int/str/list）
_INT_FIELDS = ('default_n_ctx', 'recommended_max_tokens')
_NUM_FIELDS = ('chars_per_token_p10',)
_BOOL_FIELDS = ('supports_prefix_cache',)


def _coerce(field: str, val: Any) -> Any:
    if field in _INT_FIELDS:
        return int(val)
    if field in _NUM_FIELDS:
        return float(val)
    if field in _BOOL_FIELDS:
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() not in ('0', 'false', 'no', 'off', '')
    if field == 'stop_tokens':
        if isinstance(val, (list, tuple)):
            return list(val)
        try:
            got = json.loads(val)
            return list(got) if isinstance(got, list) else [str(val)]
        except Exception:
            return [str(val)]
    return str(val)


def from_env(env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """環境変数 HARNESS_CAP_<FIELD> から runtime override を読む（3 層目）。"""
    e = os.environ if env is None else env
    out: Dict[str, Any] = {}
    for f in CAPABILITY_FIELDS:
        k = _ENV_PREFIX + f.upper()
        if k in e and str(e[k]) != '':
            out[f] = _coerce(f, e[k])
    return out


def resolve_capabilities(model_name: str, *, provider: Optional[str] = None,
                         runtime_override: Optional[Mapping[str, Any]] = None,
                         env: Optional[Mapping[str, str]] = None
                         ) -> Tuple[Dict[str, Any], Sequence[str]]:
    """3 層オーバーライド解決 → (resolved dict, warnings)。

    - 未知モデル名は CONSERVATIVE_UNKNOWN に落とし warnings を返す（黙って推測しない）。
    - 各層の上書きは CAPABILITY_FIELDS の範囲だけ受け付ける（未知キーは warnings）。
    """
    warns = []
    key = str(model_name or '').strip()
    base = _MODEL_CAPABILITIES.get(key)
    if base is None:
        base = dict(CONSERVATIVE_UNKNOWN)
        warns.append(f'capabilities: unknown model {key!r}; using conservative default '
                     f'(chars_per_token_p10=2.0, logprobs_mode=none, thought_tag_style=think)')
    resolved = dict(base)
    if provider:
        pv = _PROVIDER_OVERRIDES.get(str(provider))
        if pv is None:
            warns.append(f'capabilities: unknown provider {provider!r} (no provider override)')
        else:
            resolved.update(pv)
    for src_name, src in (('runtime_override', runtime_override), ('env', from_env(env))):
        if not src:
            continue
        for k, v in dict(src).items():
            if k not in CAPABILITY_FIELDS:
                warns.append(f'capabilities: {src_name} key {k!r} ignored (not a capability field)')
                continue
            resolved[k] = _coerce(k, v)
    resolved['model_key'] = key
    return resolved, warns


def capability_table_json(path: Optional[str] = None) -> str:
    """共有テーブルの JSON スナップショット（v5 側から読めるように単一 JSON 出力）。"""
    doc = {'fields': list(CAPABILITY_FIELDS), 'models': _MODEL_CAPABILITIES,
           'providers': _PROVIDER_OVERRIDES, 'conservative_unknown': CONSERVATIVE_UNKNOWN}
    if path:
        Path(path).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    return json.dumps(doc, ensure_ascii=False)
