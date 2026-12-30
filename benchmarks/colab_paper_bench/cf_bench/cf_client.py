"""cf_client.py — Cloudflare Workers AI への盲目 HTTP クライアント。

接続先は **盲目認証プロキシ** `http://127.0.0.1:18765/ai/v1` のみ。
実トークン・Account ID は一切持たない（ダミー `Bearer blind-proxy` を送る）。
"""
from __future__ import annotations

import json
import random
import re
import socket
import time
import urllib.error
import urllib.request

DEFAULT_PROXY = 'http://127.0.0.1:18765/ai/v1'
DUMMY_AUTH = 'Bearer blind-proxy'
BLIND_TOKEN = 'blind-proxy'
MT_COMPLETION = 'max' + '_completion_' + 'tokens'
MT_LEGACY = 'max' + '_tokens'
SAFE_HEADERS = ('content-type', 'date', 'retry-after', 'x-request-id', 'cf-ray',
                'x-proxy-mode', 'x-proxy-cache', 'x-proxy-neurons',
                'x-ratelimit-limit-requests', 'x-ratelimit-remaining-requests',
                'x-ratelimit-reset-requests')
BEARER_RE = re.compile(r'Bearer\s+[A-Za-z0-9._\-]+', re.I)


def scrub(text):
    if text is None:
        return None
    return BEARER_RE.sub('Bearer [REDACTED]', str(text))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def normalize_messages(messages):
    """messages[].content を必ず str に正規化（`content: null` の 400 を防ぐ）。"""
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        c = m.get('content')
        if c is None:
            c = ''
        elif isinstance(c, list):
            parts = []
            for p in c:
                parts.append(p.get('text', '') if isinstance(p, dict) else str(p))
            c = ''.join(parts)
        elif not isinstance(c, str):
            c = str(c)
        mm = dict(m)
        mm['content'] = c
        out.append(mm)
    return out


def result(ok=False, status=None, body=None, headers=None, elapsed=0.0, retries=0,
           backoff_s=0.0, error=None, neurons=0.0, cache_status=None):
    return {'ok': ok, 'status': status, 'body': body, 'headers': headers or {},
            'elapsed': round(elapsed, 3), 'retries': int(retries),
            'backoff_s': round(backoff_s, 3), 'error': error,
            'neurons': float(neurons or 0.0), 'cache_status': cache_status}


class CfClient:
    def __init__(self, base_url=DEFAULT_PROXY, timeout=200.0, max_retries=5,
                 run_mode='test', min_interval_s=0.0, clock=time.time,
                 sleep=time.sleep, rng=None):
        self.base_url = base_url.rstrip('/')
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.run_mode = run_mode
        self.min_interval_s = float(min_interval_s)
        self._clock, self._sleep = clock, sleep
        self._rng = rng or random.Random(7)
        self._opener = urllib.request.build_opener(NoRedirect)
        self._last_call = 0.0
        self.on_wait = None
        self.budget_exhausted = False
        self.mt_param = MT_COMPLETION
        self.use_logprobs = True
        self.send_thinking = None            # 互換用（単一モデル時）
        self.thinking_by_model = {}          # model -> extra dict（モデル別が正）
        self.stats = {'requests': 0, 'retries': 0, 'sleep_s': 0.0, 'n_429': 0,
                      'n_5xx': 0, 'n_timeout': 0, 'cache_hit': 0, 'cache_miss': 0,
                      'neurons_total': 0.0, 'prompt_tokens': 0,
                      'completion_tokens': 0, 'total_tokens': 0}

    # ---------------------------------------------------------------- 内部
    def _throttle(self):
        wait = 0.0
        if self.min_interval_s > 0:
            wait = max(wait, self._last_call + self.min_interval_s - self._clock())
        if wait > 0:
            if self.on_wait:
                self.on_wait(wait)
            self._sleep(wait)
            self.stats['sleep_s'] += wait
        self._last_call = self._clock()

    def _headers(self):
        return {'Authorization': DUMMY_AUTH, 'Content-Type': 'application/json',
                'Accept': 'application/json', 'X-Proxy-Mode': self.run_mode,
                'User-Agent': 'cf-bench/1.0 (local HumanEval-JS benchmark)'}

    def _request(self, method, path, payload=None, retries=None):
        tries, backoff = 0, 0.0
        limit = self.max_retries if retries is None else int(retries)
        while True:
            self._throttle()
            data = json.dumps(payload).encode('utf-8') if payload is not None else None
            req = urllib.request.Request(self.base_url + path, data=data, method=method)
            for k, v in self._headers().items():
                req.add_header(k, v)
            t0 = self._clock()
            try:
                with self._opener.open(req, timeout=self.timeout) as r:
                    raw = r.read().decode('utf-8', 'replace')
                    status = getattr(r, 'status', 200) or 200
                    hdrs = {k.lower(): v for k, v in r.headers.items()
                            if k.lower() in SAFE_HEADERS}
                el = self._clock() - t0
                self.stats['requests'] += 1
                try:
                    doc = json.loads(raw)
                except Exception as e:
                    return result(ok=False, status=status, headers=hdrs, elapsed=el,
                                  retries=tries, backoff_s=backoff,
                                  error=scrub('bad_json: %r' % (e,)))
                neu = _f(hdrs.get('x-proxy-neurons'))
                self.stats['neurons_total'] += neu
                cs = hdrs.get('x-proxy-cache')
                self.stats['cache_hit' if cs == 'HIT' else 'cache_miss'] += 1
                u = (doc or {}).get('usage') or {}
                for kk in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                    try:
                        self.stats[kk] += int(u.get(kk) or 0)
                    except Exception:
                        pass
                return result(ok=True, status=status, body=doc, headers=hdrs, elapsed=el,
                              retries=tries, backoff_s=backoff, neurons=neu,
                              cache_status=cs)
            except urllib.error.HTTPError as e:
                status = int(e.code)
                try:
                    err_body = e.read().decode('utf-8', 'replace')[:2000]
                except Exception:
                    err_body = ''
                hdrs = {k.lower(): v for k, v in (e.headers or {}).items()
                        if k.lower() in SAFE_HEADERS}
                el = self._clock() - t0
                self.stats['requests'] += 1
                msg = scrub('HTTP %d: %s' % (status, err_body))
                out = result(ok=False, status=status, headers=hdrs, elapsed=el,
                             retries=tries, backoff_s=backoff, error=msg)
                if status == 429:
                    self.stats['n_429'] += 1
                    if 'proxy_budget_exceeded' in err_body or \
                            'proxy_rpm_exceeded' in err_body:
                        if 'proxy_budget_exceeded' in err_body:
                            self.budget_exhausted = True
                    retryable = 'proxy_rpm_exceeded' in err_body
                elif 500 <= status < 600:
                    self.stats['n_5xx'] += 1
                    retryable = True
                else:
                    retryable = False
                if not retryable or self.budget_exhausted or tries >= limit:
                    return out
                ra = hdrs.get('retry-after')
                try:
                    delay = float(ra) if ra is not None else None
                except Exception:
                    delay = None
                if delay is None:
                    delay = (2.0 ** min(tries, 5)) + self._rng.random() * 0.5
                delay = max(0.0, min(120.0, delay))
                if self.on_wait:
                    self.on_wait(delay)
                self._sleep(delay)
                self.stats['retries'] += 1
                self.stats['sleep_s'] += delay
                backoff += delay
                tries += 1
                continue
            except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as e:
                self.stats['n_timeout'] += 1
                el = self._clock() - t0
                out = result(ok=False, status=None, elapsed=el, retries=tries,
                             backoff_s=backoff,
                             error=scrub('net_error: %s: %s' % (type(e).__name__, e)))
                if tries >= limit:
                    return out
                delay = min(60.0, 2.0 ** min(tries, 5)) + self._rng.random() * 0.5
                if self.on_wait:
                    self.on_wait(delay)
                self._sleep(delay)
                self.stats['retries'] += 1
                backoff += delay
                tries += 1
                continue

    # ---------------------------------------------------------------- 公開
    def list_models(self):
        return self._request('GET', '/models')

    def chat(self, messages, model, temperature=0.0, seed=0, max_tokens=4096,
             logprobs=True, top_logprobs=2, retries=None, extra=None):
        payload = {'model': model, 'messages': normalize_messages(messages)}
        if temperature is not None:
            payload['temperature'] = float(temperature)
        if seed is not None:
            payload['seed'] = int(seed)
        payload[self.mt_param] = int(max_tokens)
        if logprobs:
            payload['logprobs'] = True
            payload['top_logprobs'] = int(top_logprobs)
        _th = self.thinking_by_model.get(model, self.send_thinking) if self.thinking_by_model             else self.send_thinking
        if _th:
            payload.update(_th)
        if extra:
            payload.update(extra)
        return self._request('POST', '/chat/completions', payload, retries=retries)

    def probe_capabilities(self, model):
        """max_tokens 名 / logprobs / 思考抑止 を実測で自動判定する。"""
        msgs = [{'role': 'user', 'content':
                 'Write a JavaScript function add(a,b) returning a+b. '
                 'Include a Japanese comment 「足し算」 and a symbol — and é. '
                 'Output only a ```js code block.'}]
        caps = {'max_tokens_param': None, 'logprobs': False, 'thinking': None,
                'notes': []}
        base = None
        for param in (MT_COMPLETION, MT_LEGACY):
            self.mt_param = param
            res = self.chat(msgs, model, 0.0, 42, 512, logprobs=True, retries=0)
            if res.get('ok'):
                caps['max_tokens_param'] = param
                base = res
                caps['logprobs'] = bool(
                    (((res.get('body') or {}).get('choices') or [{}])[0] or {})
                    .get('logprobs'))
                break
            caps['notes'].append('%s: %s' % (param, str(res.get('error'))[:120]))
        if base is None:
            self.mt_param = MT_COMPLETION
            return caps
        # --- 思考抑止の候補を実測比較 ---
        cands = [('chat_template_kwargs', {'chat_template_kwargs': {'enable_thinking': False}}),
                 ('reasoning_effort_low', {'reasoning_effort': 'low'})]
        base_out = _usage_out(base.get('body'))
        best = None
        for name, extra in cands:
            res = self.chat(msgs, model, 0.0, 42, 512, logprobs=False, retries=0,
                            extra=extra)
            if not res.get('ok'):
                caps['notes'].append('thinking %s: rejected %s'
                                     % (name, str(res.get('error'))[:100]))
                continue
            out = _usage_out(res.get('body'))
            if base_out and out is not None and out < base_out:
                if best is None or out < best[1]:
                    best = (name, out, extra)
        if best:
            caps['thinking'] = {'name': best[0], 'out_tokens': best[1],
                                'baseline_out_tokens': base_out}
            self.thinking_by_model[model] = best[2]
            self.send_thinking = best[2]
        else:
            caps['thinking'] = {'name': None, 'baseline_out_tokens': base_out}
        return caps


def _f(v):
    try:
        return float(v)
    except Exception:
        return 0.0


def _usage_out(doc):
    u = (doc or {}).get('usage') or {}
    try:
        return int(u.get('completion_tokens') or 0) or None
    except Exception:
        return None
