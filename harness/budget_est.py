# v3/next_modules/harness/budget_est.py — ⑤ 保守的トークン見積り + 送信前ガード
#
# 目的: 送信前に prompt トークンを保守的に見積もり、n_ctx 溢れ（例: 最悪入力 953 + 4096 > 4096）
#       を「送る前に」ブロック／動的クリップする。実測が取れれば実測を優先する。
# 見積り順序:
#   1) llama-server /tokenize が使えれば実測（キャッシュ付き）
#   2) 使えなければ 種別別 chars_per_token_p10 で保守的見積り（切り上げ）＋ 安全マージン 256
# 記録: est_prompt_tokens / est_source / allowed_max_tokens / clipped /
#       est_vs_actual_tok_error（実測 prompt_tokens − est を呼び出し側が後で埋める）
from __future__ import annotations

import json
import math
import urllib.request
from typing import Any, Dict, Mapping, Optional, Tuple

__all__ = [
    'N_CTX_MARGIN', 'CHARS_PER_TOKEN_KIND', 'estimate_tokens', 'try_server_tokenize',
    'pre_send_guard', 'prepare_request_budget',
]

N_CTX_MARGIN = 256            # チャットテンプレート＋応答ラッパーの予備

# 種別別の保守的係数（p10 想定・小さいほど保守的）
CHARS_PER_TOKEN_KIND: Dict[str, float] = {
    'code': 2.4,
    'natural': 2.6,
    'json': 2.2,
    'ja_comment': 1.6,
}

_TOKENIZE_CACHE: Dict[str, int] = {}


def estimate_tokens(text: str, *, chars_per_token: Optional[float] = None,
                    kind: Optional[str] = None) -> int:
    """保守的見積り（切り上げ）。chars_per_token が小さいほどトークン多め＝安全側。"""
    cpt = chars_per_token
    if cpt is None and kind is not None:
        cpt = CHARS_PER_TOKEN_KIND.get(kind)
    if not cpt or cpt <= 0:
        cpt = CHARS_PER_TOKEN_KIND['code']
    n = len(text or '')
    if n == 0:
        return 0
    return int(math.ceil(n / float(cpt)))


def try_server_tokenize(text: str, port: int, *, timeout: float = 5.0) -> Optional[int]:
    """llama-server /tokenize で実測（キャッシュ付き）。失敗は None（黙って推測に切替）。"""
    key = f'{port}|{len(text)}|{hash(text) & 0xffffffff:x}'
    if key in _TOKENIZE_CACHE:
        return _TOKENIZE_CACHE[key]
    try:
        payload = json.dumps({'content': text}).encode('utf-8')
        req = urllib.request.Request(f'http://127.0.0.1:{int(port)}/tokenize', data=payload,
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            doc = json.loads(r.read().decode('utf-8'))
        toks = doc.get('tokens')
        if isinstance(toks, list):
            _TOKENIZE_CACHE[key] = len(toks)
            return len(toks)
    except Exception:
        return None
    return None


def pre_send_guard(est_prompt_tokens: int, max_tokens: int, n_ctx: Optional[int], *,
                   margin: int = N_CTX_MARGIN) -> Tuple[int, bool, Optional[str]]:
    """(allowed_max_tokens, clipped, reason)。

    n_ctx が分かっていれば ``n_ctx - est_prompt - margin`` を上限に max_tokens をクリップ。
    0 以下なら送信不可（allowed=0, clipped=True）。
    """
    mt = int(max_tokens)
    if not n_ctx:
        return mt, False, None
    room = int(n_ctx) - int(est_prompt_tokens) - int(margin)
    if room >= mt:
        return mt, False, None
    if room <= 0:
        return 0, True, (f'n_ctx_budget_exhausted: est_prompt={est_prompt_tokens} '
                         f'n_ctx={n_ctx} margin={margin}')
    return int(room), True, (f'n_ctx_budget_clipped: max_tokens {mt}->{room} '
                             f'(est_prompt={est_prompt_tokens} n_ctx={n_ctx} margin={margin})')


def prepare_request_budget(messages: list, max_tokens: int, n_ctx: Optional[int], *,
                           port: Optional[int] = None,
                           chars_per_token: Optional[float] = None,
                           margin: int = N_CTX_MARGIN,
                           use_tokenize: bool = True) -> Dict[str, Any]:
    """送信前チェックの一括ヘルパー（messages → est → ガード）。

    戻り値: est_prompt_tokens / est_source / allowed_max_tokens / clipped / reason / margin
    """
    text = '\n'.join(str(m.get('content', '')) for m in (messages or []))
    est = None
    src = 'estimate'
    if use_tokenize and port:
        est = try_server_tokenize(text, port)
        if est is not None:
            src = 'server_tokenize'
    if est is None:
        est = estimate_tokens(text, chars_per_token=chars_per_token)
    allowed, clipped, reason = pre_send_guard(est, max_tokens, n_ctx, margin=margin)
    return {'est_prompt_tokens': int(est), 'est_source': src,
            'allowed_max_tokens': int(allowed), 'clipped': bool(clipped),
            'reason': reason, 'margin': int(margin)}
