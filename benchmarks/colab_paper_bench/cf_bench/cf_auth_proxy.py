"""cf_auth_proxy.py — 盲目認証プロキシ。`python cf_auth_proxy.py [--allow-main]`。
秘密は getpass で RAM にのみ（CLI/環境変数/ファイルからの読込は実装しない）。
上流は定数 UPSTREAM_HOST にハードコード（CLI 差し替え不可）。秘密の print/書込は 0 件。"""
import argparse, getpass, hashlib, json, os, re, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
UPSTREAM_HOST = 'https://api.cloudflare.com'          # ハードコード（変更不可）
TIMEOUT_S, MAX_TOKENS_CLAMP = 180.0, 8192
MODEL_CAP_HEADERS = ('content-type', 'date', 'retry-after', 'x-request-id', 'cf-ray',
                     'x-ratelimit-limit-requests', 'x-ratelimit-remaining-requests',
                     'x-ratelimit-reset-requests')
PRICES = {'@cf/google/gemma-4-26b-a4b-it': (9091.0, 27273.0),
          '@cf/openai/gpt-oss-20b': (18182.0, 27273.0)}
DEFAULT_PRICE = (50000.0, 100000.0)
BEARER_RE = re.compile(r'Bearer\s+[A-Za-z0-9._\-]+', re.I)
def scrub(text, secrets):
    if text is None:
        return None
    s = text if isinstance(text, str) else str(text)
    for sec in (secrets or ()):
        if sec and len(str(sec)) >= 6:
            s = s.replace(str(sec), '[REDACTED]')
    return BEARER_RE.sub('Bearer [REDACTED]', s)
def utc_day(): return time.strftime('%Y-%m-%d', time.gmtime())
def atomic_write_json(path, doc):
    tmp = str(path) + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(doc, f, ensure_ascii=False, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
class Ledger:
    """日次予算台帳（秘密・プロンプト非含有）。00:00 UTC で自動リセット。"""
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()
        self.doc = self._load()
    def _blank(self):
        return {'utc_day': utc_day(), 'total_neurons': 0.0, 'test_neurons': 0.0,
                'main_neurons': 0.0, 'real_calls': 0, 'cache_hits': 0, 'by_model': {}}
    def _load(self):
        try:
            doc = json.load(open(self.path, encoding='utf-8'))
            if isinstance(doc, dict) and doc.get('utc_day') == utc_day():
                return doc
        except Exception:
            pass
        return self._blank()
    def sync(self):
        if self.doc.get('utc_day') != utc_day():
            self.doc = self._blank()
        return self.doc
    def add(self, model, neurons, bucket, key):
        with self.lock:
            d = self.sync()
            d['total_neurons'] = round(float(d.get('total_neurons', 0.0)) + neurons, 2)
            d[bucket + '_neurons'] = round(float(d.get(bucket + '_neurons', 0.0)) + neurons, 2)
            d['real_calls'] = int(d.get('real_calls', 0)) + 1
            bm = d.setdefault('by_model', {}).setdefault(model, {})
            bm['neurons'] = round(float(bm.get('neurons', 0.0)) + neurons, 2)
            bm['calls'] = int(bm.get('calls', 0)) + 1
            atomic_write_json(self.path, d)
    def hit(self):
        with self.lock:
            d = self.sync(); d['cache_hits'] = int(d.get('cache_hits', 0)) + 1
            atomic_write_json(self.path, d)


def neurons_for(model, usage):
    pin, pout = PRICES.get(model, DEFAULT_PRICE)
    pt = int(usage.get('prompt_tokens') or 0)
    ct = int(usage.get('completion_tokens') or 0) or max(0, int(usage.get('total_tokens') or 0) - pt)
    return round(pt / 1e6 * pin + ct / 1e6 * pout, 2)
def cache_key(payload):
    keys = ('model', 'messages', 'temperature', 'seed', 'max_completion_tokens',
            'max_tokens', 'reasoning_effort', 'chat_template_kwargs', 'logprobs',
            'top_logprobs')
    canon = {k: payload.get(k) for k in keys if k in payload}
    return hashlib.sha256(json.dumps(canon, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k): return None
class State:
    def __init__(self, args, account, token):
        self.args, self.account, self.token = args, account, token
        self.secrets = (account, token)
        self.ledger = Ledger(args.ledger_path)
        self.allowed = set(x.strip() for x in args.allow_models.split(',') if x.strip())
        self.cache_dir = args.cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        self.rpm_times, self.fail_streak, self.cooldown_until = [], 0, 0.0
        self.lock = threading.Lock()
        self.opener = urllib.request.build_opener(NoRedirect())
    def upstream(self, method, path, payload=None):
        req = urllib.request.Request(
            UPSTREAM_HOST + path, method=method,
            data=json.dumps(payload).encode('utf-8') if payload is not None else None)
        req.add_header('Authorization', 'Bearer ' + self.token)
        req.add_header('Content-Type', 'application/json')
        t0 = time.time()
        try:
            with self.opener.open(req, timeout=TIMEOUT_S) as r:
                return (getattr(r, 'status', 200), r.read().decode('utf-8', 'replace'),
                        dict(r.headers.items()), time.time() - t0, None)
        except urllib.error.HTTPError as e:
            raw = ''
            try: raw = e.read().decode('utf-8', 'replace')
            except Exception: pass
            return int(e.code), raw, dict(e.headers or {}), time.time() - t0, None
        except Exception as e:
            return None, '', {}, time.time() - t0, '%s: %s' % (type(e).__name__, e)
class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    state = None
    def log_message(self, *a): pass
    def _json(self, code, doc, extra=None):
        body = json.dumps(doc, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        for k, v in (extra or {}).items(): self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)
    def _guard(self):
        host = (self.headers.get('Host') or '').lower()
        if host not in ('127.0.0.1:%d' % self.state.args.port,
                        'localhost:%d' % self.state.args.port):
            self._json(403, {'error': {'type': 'bad_host'}}); return False
        if self.headers.get('Origin'):
            self._json(403, {'error': {'type': 'origin_forbidden'}}); return False
        return True
    def do_GET(self):
        if not self._guard(): return
        if self.path.rstrip('/') != '/ai/v1/models':
            return self._json(403, {'error': {'type': 'path_not_allowed'}})
        st = self.state
        # Cloudflare は OpenAI 互換 /ai/v1/models を持たない（405）。
        # 実在するモデル検索 API を叩き、両方の形を順に試す。
        code, raw = 405, ''
        for _p in ('/client/v4/accounts/%s/ai/models/search' % st.account,
                   '/client/v4/accounts/%s/ai/models' % st.account):
            code, raw, _h, _e, _err = st.upstream('GET', _p)
            if code == 200:
                break
        doc = {}
        try: doc = json.loads(raw)
        except Exception: pass
        if isinstance(doc, dict) and isinstance(doc.get('result'), list):
            doc['result'] = [m for m in doc['result']
                             if isinstance(m, dict) and m.get('name') in st.allowed]
        self._json(code or 502,
                   json.loads(scrub(json.dumps(doc, ensure_ascii=False), st.secrets)))
    def do_POST(self):
        if not self._guard(): return
        if self.path.rstrip('/') != '/ai/v1/chat/completions':
            return self._json(403, {'error': {'type': 'path_not_allowed'}})
        st = self.state
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0))
                                 .decode('utf-8') or '{}')
        except Exception:
            return self._json(400, {'error': {'type': 'bad_json'}})
        mode = (self.headers.get('X-Proxy-Mode') or '').strip().lower()
        if mode not in ('test', 'main'):
            mode = 'test'                              # 未指定・不正は安全側
        if mode == 'main' and not st.args.allow_main:
            return self._json(403, {'error': {'type': 'main_mode_not_allowed'}})
        model = payload.get('model')
        if model not in st.allowed:
            return self._json(403, {'error': {'type': 'model_not_allowed',
                                              'model': scrub(str(model), st.secrets)}})
        for kk in ('max_completion_tokens', 'max_tokens'):
            if isinstance(payload.get(kk), int) and payload[kk] > MAX_TOKENS_CLAMP:
                payload[kk] = MAX_TOKENS_CLAMP   # クランプ
        now = time.time()
        with st.lock:
            if now < st.cooldown_until:
                return self._json(503, {'error': {'type': 'upstream_cooling'}})
            st.rpm_times = [t for t in st.rpm_times if now - t < 60]
            if len(st.rpm_times) >= st.args.max_rpm:
                return self._json(429, {'error': {'type': 'proxy_rpm_exceeded'}})
            st.rpm_times.append(now)
        ck = cache_key(payload)
        cpath = os.path.join(st.cache_dir, ck + '.json')
        bypass = (self.headers.get('X-Proxy-Bypass-Cache') == '1')
        if not bypass and os.path.exists(cpath):
            try:
                doc = json.load(open(cpath, encoding='utf-8'))
                st.ledger.hit()
                print('[CACHE HIT] %s key=%s' % (model, ck[:10]), flush=True)
                return self._json(200, doc, {'X-Proxy-Cache': 'HIT', 'X-Proxy-Mode': mode,
                                             'X-Proxy-Neurons': '0'})
            except Exception: pass
        led = st.ledger.sync()
        cap = st.args.total_cap
        bcap = st.args.main_cap if mode == 'main' else st.args.test_cap
        used = float(led.get('total_neurons', 0.0))
        if used >= cap or float(led.get(mode + '_neurons', 0.0)) >= bcap:
            return self._json(429, {'error': {'type': 'proxy_budget_exceeded',
                                              'bucket': mode, 'used': used, 'cap': bcap}})
        code, raw, hdrs, el, err = st.upstream(
            'POST', '/client/v4/accounts/%s/ai/v1/chat/completions' % st.account, payload)
        with st.lock:
            st.fail_streak = st.fail_streak + 1 if (err or (code or 500) >= 500) else 0
            if st.fail_streak >= 5: st.cooldown_until, st.fail_streak = time.time() + 60, 0
        out = {'X-Proxy-Mode': mode, 'X-Proxy-Cache': 'BYPASS' if bypass else 'MISS'}
        for k, v in hdrs.items():
            if k.lower() in MODEL_CAP_HEADERS: out[k] = scrub(str(v), st.secrets)[:200]
        doc = None
        try: doc = json.loads(scrub(raw, st.secrets))
        except Exception: pass
        if code == 200 and isinstance(doc, dict):
            fr = ((doc.get('choices') or [{}])[0] or {}).get('finish_reason')
            neu = neurons_for(model, (doc.get('usage') or {}))
            st.ledger.add(model, neu, mode, 'calls')
            out['X-Proxy-Neurons'] = str(neu)
            if doc.get('choices') and not doc.get('error') and fr != 'length' and not bypass:
                try: json.dump(doc, open(cpath, 'w', encoding='utf-8'), ensure_ascii=False)
                except Exception: pass
            u = doc.get('usage') or {}
            print('[REAL][%s] %s in=%s out=%s +%.2fN total=%.1f/%.1fN' % (
                mode, model, u.get('prompt_tokens'), u.get('completion_tokens'), neu,
                float(st.ledger.sync().get('total_neurons', 0.0)), st.args.total_cap),
                flush=True)
            return self._json(200, doc, out)
        print('[REAL][%s] %s http=%s %.1fs' % (mode, model, code, el), flush=True)
        self._json(code or 502, doc if doc is not None else
                   {'error': {'type': 'upstream_error',
                              'message': scrub(raw, st.secrets)[:500]}}, out)
def _ask(prompt):
    """getpass が使えない端末（パイプ・IDE 等）では stdin にフォールバック。"""
    try:
        return getpass.getpass(prompt).strip()
    except Exception:
        sys.stderr.write('(getpass unavailable; echo ON)' + chr(10))
        return input(prompt).strip()


def main():
    ap = argparse.ArgumentParser(description='Cloudflare Workers AI 盲目認証プロキシ')
    ap.add_argument('--port', type=int, default=18765)
    ap.add_argument('--allow-main', action='store_true', help='本番枠(8500N)も解放')
    ap.add_argument('--allow-models',
                    default='@cf/google/gemma-4-26b-a4b-it,@cf/openai/gpt-oss-20b')
    _d = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--ledger-path', default=os.path.join(_d, 'proxy_usage_ledger.json'))
    ap.add_argument('--cache-dir', default=os.path.join(_d, 'proxy_cache'))
    ap.add_argument('--total-cap', type=float, default=9500)
    ap.add_argument('--test-cap', type=float, default=1000)
    ap.add_argument('--main-cap', type=float, default=8500)
    ap.add_argument('--max-rpm', type=int, default=60)
    a = ap.parse_args()
    account = _ask('Cloudflare Account ID: ')
    token = _ask('Cloudflare API Token (hidden): ')
    if not account or not token:
        print('abort: empty credentials'); return 2
    Handler.state = State(a, account, token)
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    print('listening http://127.0.0.1:%d main_allowed=%s caps total=%.0f test=%.0f main=%.0f'
          % (a.port, bool(a.allow_main), a.total_cap, a.test_cap, a.main_cap)
          + ' ledger=%s cache=%s' % (a.ledger_path, a.cache_dir))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('bye')
    return 0
if __name__ == '__main__':
    sys.exit(main())
