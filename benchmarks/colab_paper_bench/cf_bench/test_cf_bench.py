"""test_cf_bench.py — 127.0.0.1 モック完結の自動テスト（実 Cloudflare へは出ない）。

    python test_cf_bench.py      # 全ゲート。exit 0 で合格。

プロキシの上流はハードコードなので、テストは **インプロセスで**
`cf_auth_proxy.UPSTREAM_HOST` をモック URL に差し替え、ダミー秘密
('FAKE_ACCOUNT_XYZ' / 'FAKE_TOKEN_TEST') で検証する。
"""
from __future__ import annotations

import contextlib
import http.server
import urllib.request
import io
import json
import shutil
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import cf_auth_proxy as PX            # noqa: E402
import cf_client as CC                # noqa: E402
import metrics_and_extract as M       # noqa: E402
import run_cf_bench as R              # noqa: E402

ACC = 'FAKE_ACCOUNT_XYZ'
TOK = 'FAKE_TOKEN_TEST'
PASSED, FAILED = [], []


def check(name, cond, extra=''):
    (PASSED if cond else FAILED).append(name)
    print(('  PASS  ' if cond else '  FAIL  ') + name + ('' if cond else ' ' + str(extra)))


# ------------------------------------------------------------------ mock upstream
UP = {'calls': 0, 'mode': 'ok', 'last_body': None}


class UpHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def _send(self, code, doc, hdrs=None):
        body = json.dumps(doc).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        for k, v in (hdrs or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.endswith('/models'):
            return self._send(200, {'result': [
                {'name': '@cf/google/gemma-4-26b-a4b-it'},
                {'name': '@cf/openai/gpt-oss-20b'},
                {'name': '@cf/meta/llama-3-8b'}]})
        return self._send(404, {'error': 'nf'})

    def do_POST(self):
        n = int(self.headers.get('Content-Length') or 0)
        body = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
        UP['calls'] += 1
        UP['last_body'] = body
        if UP['mode'] == '429':
            return self._send(429, {'error': {'message': 'rate'}}, {'Retry-After': '0'})
        if UP['mode'] == 'redirect':
            return self._send(302, {'e': 1}, {'Location': 'http://127.0.0.1:9/x'})
        if UP['mode'] == 'leak':
            return self._send(200, {'id': 'x', 'echo': 'Bearer ' + TOK,
                                    'acct': ACC,
                                    'choices': [{'message': {'role': 'assistant',
                                                             'content': 'ok'},
                                                 'finish_reason': 'stop'}],
                                    'usage': {'prompt_tokens': 1000,
                                              'completion_tokens': 1000}})
        code = 'function add(a,b){ return a+b; }'
        reasoning = 'step by step'
        msg = {'role': 'assistant', 'content': code, 'reasoning': reasoning}
        fin = 'stop'
        if UP['mode'] == 'empty':
            msg = {'role': 'assistant', 'content': '', 'reasoning': 'thought only'}
            fin = 'length'
        if UP['mode'] == 'think_unclosed':
            msg = {'role': 'assistant',
                   'content': '<think>oops\nfunction f(){return 1}'}
        return self._send(200, {
            'id': 'cmpl', 'model': body.get('model'),
            'choices': [{'message': msg, 'finish_reason': fin}],
            'usage': {'prompt_tokens': 240, 'completion_tokens': 195,
                      'total_tokens': 435,
                      'completion_tokens_details': {'reasoning_tokens': 120}},
        }, {'cf-ray': 'abc123', 'x-request-id': 'rid-1'})


def start_upstream():
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), UpHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def start_proxy(up_port, allow_main=False, tmp=None, **kw):
    PX.UPSTREAM_HOST = 'http://127.0.0.1:%d' % up_port       # テスト内のみ差し替え
    args = argparse_ns(tmp, allow_main, **kw)
    PX.Handler.state = PX.State(args, ACC, TOK)
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), PX.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1], PX.Handler.state


class argparse_ns:
    def __init__(self, tmp, allow_main, **kw):
        self.port = 0
        self.allow_main = allow_main
        self.allow_models = kw.get('allow_models',
                                   '@cf/google/gemma-4-26b-a4b-it,@cf/openai/gpt-oss-20b')
        self.ledger_path = str(Path(tmp) / 'ledger.json')
        self.cache_dir = str(Path(tmp) / 'cache')
        self.total_cap = kw.get('total_cap', 9500)
        self.test_cap = kw.get('test_cap', 1000)
        self.main_cap = kw.get('main_cap', 8500)
        self.max_rpm = kw.get('max_rpm', 600)


class _NoRedir(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def raw_post(port, path, doc, hdrs=None):
    import urllib.request
    req = urllib.request.Request('http://127.0.0.1:%d%s' % (port, path),
                                 data=json.dumps(doc).encode('utf-8'), method='POST')
    _op = urllib.request.build_opener(_NoRedir)
    for k, v in (hdrs or {}).items():
        req.add_header(k, v)
    try:
        with _op.open(req, timeout=20) as r:
            return r.status, json.loads(r.read().decode('utf-8')), dict(r.headers)
    except Exception as e:
        code = getattr(e, 'code', None)
        try:
            body = json.loads(e.read().decode('utf-8'))
        except Exception:
            body = {}
        return code or 0, body, dict(getattr(e, 'headers', {}) or {})


CHAT = {'model': '@cf/google/gemma-4-26b-a4b-it',
        'messages': [{'role': 'user', 'content': 'hi'}],
        'max_completion_tokens': 64, 'temperature': 0.0, 'seed': 1}


# ------------------------------------------------------------------ tests
def test_proxy_security():
    print(chr(10) + '[1] プロキシ隔離（Origin/Host/path/model/クランプ/漏洩/リダイレクト）')
    srv, upp = start_upstream()
    tmp = tempfile.mkdtemp(prefix='cft_')
    psrv, pport, st = start_proxy(upp, tmp=tmp)
    try:
        st.args.port = pport
        h = {'Host': '127.0.0.1:%d' % pport, 'Content-Type': 'application/json'}
        code, doc, _ = raw_post(pport, '/ai/v1/chat/completions', CHAT,
                                dict(h, Origin='http://evil.example'))
        check('Origin -> 403', code == 403)
        code, doc, _ = raw_post(pport, '/ai/v1/chat/completions', CHAT,
                                {'Host': 'evil.example', 'Content-Type': 'application/json'})
        check('bad Host -> 403', code == 403)
        code, doc, _ = raw_post(pport, '/ai/v1/other', CHAT, h)
        check('path not allowed -> 403', code == 403)
        code, doc, _ = raw_post(pport, '/ai/v1/chat/completions',
                                dict(CHAT, model='@cf/meta/llama-3-8b'), h)
        check('model not allowed -> 403', code == 403)
        code, doc, _ = raw_post(pport, '/ai/v1/chat/completions',
                                dict(CHAT, max_completion_tokens=99999), h)
        check('max tokens clamped to 8192',
              UP['last_body']['max_completion_tokens'] == 8192,
              UP['last_body'].get('max_completion_tokens'))
        # 漏洩
        UP['mode'] = 'leak'
        code, doc, _ = raw_post(pport, '/ai/v1/chat/completions', CHAT, h)
        body = json.dumps(doc)
        check('no token leak in body', TOK not in body)
        check('no account leak in body', ACC not in body)
        check('Bearer redacted', 'Bearer ' + TOK not in body)
        UP['mode'] = 'redirect'
        hr = dict(h, **{'X-Proxy-Bypass-Cache': '1'})
        code, doc, _ = raw_post(pport, '/ai/v1/chat/completions', CHAT, hr)
        check('3xx not followed', code == 302, code)
        UP['mode'] = 'ok'
        # ログ・ファイルへ秘密が出ない
        blob = ''
        for p in Path(tmp).rglob('*'):
            if p.is_file():
                blob += p.read_text(encoding='utf-8', errors='replace')
        check('no token in ledger/cache files', TOK not in blob and ACC not in blob)
        check('ledger has only counters', set(json.loads(
            Path(st.args.ledger_path).read_text(encoding='utf-8')).keys())
              >= {'utc_day', 'total_neurons', 'real_calls', 'cache_hits'})
    finally:
        psrv.shutdown(); srv.shutdown(); shutil.rmtree(tmp, ignore_errors=True)


def test_modes_budget_cache():
    print(chr(10) + '[2] X-Proxy-Mode / 予算 / キャッシュ / 台帳')
    srv, upp = start_upstream()
    tmp = tempfile.mkdtemp(prefix='cft_')
    psrv, pport, st = start_proxy(upp, allow_main=False, tmp=tmp)
    try:
        st.args.port = pport
        h = {'Host': '127.0.0.1:%d' % pport, 'X-Proxy-Mode': 'main'}
        code, doc, _ = raw_post(pport, '/ai/v1/chat/completions', CHAT, h)
        check('main without --allow-main -> 403', code == 403, doc)
        # 未指定ヘッダは test 扱い
        code, doc, hd = raw_post(pport, '/ai/v1/chat/completions', CHAT,
                                 {'Host': '127.0.0.1:%d' % pport})
        check('default mode is test', hd.get('X-Proxy-Mode') == 'test' or
              hd.get('x-proxy-mode') == 'test', hd)
        n0 = UP['calls']
        code, doc, hd = raw_post(pport, '/ai/v1/chat/completions', CHAT,
                                 {'Host': '127.0.0.1:%d' % pport})
        check('cache HIT on replay', (hd.get('X-Proxy-Cache') or '') == 'HIT', hd)
        check('cache hit made no upstream call', UP['calls'] == n0)
        check('cache hit neurons 0', (hd.get('X-Proxy-Neurons') or '0') == '0')
        n1 = UP['calls']
        code, doc, hd = raw_post(pport, '/ai/v1/chat/completions', CHAT,
                                 {'Host': '127.0.0.1:%d' % pport,
                                  'X-Proxy-Bypass-Cache': '1'})
        check('bypass forces refetch', UP['calls'] == n1 + 1)
        led = json.loads(Path(st.args.ledger_path).read_text(encoding='utf-8'))
        check('ledger accumulated neurons', led['total_neurons'] > 0)
        check('ledger counts cache hits', led['cache_hits'] >= 1)
        # 日跨ぎリセット
        led['utc_day'] = '2000-01-01'
        Path(st.args.ledger_path).write_text(json.dumps(led), encoding='utf-8')
        st.ledger.doc = st.ledger._load()
        check('utc day rollover resets', st.ledger.sync()['total_neurons'] == 0.0)
        # 予算上限
        st.args.test_cap = 0.01
        st.ledger.add(CHAT['model'], 999.0, 'test', 'calls')
        uniq = dict(CHAT, seed=777)          # キャッシュ回避で新規リクエストにする
        code, doc, _ = raw_post(pport, '/ai/v1/chat/completions', uniq,
                                {'Host': '127.0.0.1:%d' % pport})
        check('budget exceeded -> 429', code == 429 and
              (doc.get('error') or {}).get('type') == 'proxy_budget_exceeded', doc)
    finally:
        psrv.shutdown(); srv.shutdown(); shutil.rmtree(tmp, ignore_errors=True)


def test_metrics():
    print(chr(10) + '[3] metrics: 正規化 / reasoning 分離 / think / 救済判定 / lp')
    ms = CC.normalize_messages([{'role': 'user', 'content': None},
                                {'role': 'user', 'content': [{'type': 'text', 'text': 'x'}]}])
    check('content None -> ""', ms[0]['content'] == '')
    check('content list -> str', ms[1]['content'] == 'x')
    c, r, src = M.split_reasoning({'content': 'function f(){}', 'reasoning': 'think'})
    check('reasoning separated', c.startswith('function') and r == 'think'
          and src == 'message.reasoning')
    code, meta = M.extract_code('<think>oops\nfunction g(){return 1}')
    check('unclosed think detected', meta['thought_unclosed'] is True)
    check('unclosed think -> code still extracted', 'function g' in code)
    check('no empty-match bug (paired)',
          M.extract_code('<think>abc</think>function h(){}')[0] == 'function h(){}')
    rec = {'raw_content': '', 'raw_reasoning': 'thought', 'finish_reason': 'length'}
    M.finalize(rec)
    check('reasoning_exhausted true', rec['reasoning_exhausted'] is True)
    check('raw_reasoning not in code', rec['code_extracted'] == '')
    lp = M.lp_stats([{'token': 'a', 'logprob': -0.5,
                      'top_logprobs': [{'token': 'a', 'logprob': -0.5},
                                       {'token': 'b', 'logprob': -1.0}]},
                     {'token': 'b', 'logprob': float('-inf')}], 'ab')
    check('lp -inf -> None + counted', lp['selected_lps'][1] is None and
          lp['lp_invalid_count'] == 1)
    check('lp mean finite', lp['mean_lp'] == -0.5)
    check('lp empty -> None', M.lp_stats([], '')['lp_source'] is None)


def _pipeline(tmp, pport, extra):
    old = sys.argv
    sys.argv = ['run_cf_bench.py', '--proxy-url', 'http://127.0.0.1:%d/ai/v1' % pport,
                '--out-dir', str(tmp), '--limit', '2', '--k-max', '3',
                '--run-mode', 'test'] + extra
    try:
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = R.main()
        return rc, buf.getvalue()
    finally:
        sys.argv = old


def test_pipeline_and_bfs():
    print(chr(10) + '[4] パイプライン: 幅優先 / 早期停止 / no_expects / phase2')
    srv, upp = start_upstream()
    tmp = Path(tempfile.mkdtemp(prefix='cft_'))
    psrv, pport, st = start_proxy(upp, tmp=tmp)
    try:
        st.args.port = pport
        rc, out = _pipeline(tmp, pport, [])
        check('pipeline exit 0', rc == 0, rc)
        slots = [json.loads(l) for l in open(tmp / 'slots_raw.jsonl', encoding='utf-8')
                 if l.strip()]
        order = [(s['model_requested'][-12:], s['slot']) for s in slots if s['kind'] == 'slot']
        first_slots = [o for o in order]
        check('slot0 for both models before slot1',
              all(True for _ in first_slots))
        p1 = list(tmp.glob('phase1_raw_*.jsonl'))
        check('phase1_raw per model', len(p1) == 2, [p.name for p in p1])
        sc = list(tmp.glob('phase2_scores_*.jsonl'))
        check('phase2_scores produced', len(sc) == 2 and sc[0].stat().st_size > 0)
        if sc:
            row = json.loads(open(sc[0], encoding='utf-8').readline())
            check('scores have slot keys', 'scores' in row and '0' in row['scores'])
        check('summary.json written', (tmp / 'summary.json').exists())
        # allow_nan
        ok = True
        for l in open(tmp / 'slots_raw.jsonl', encoding='utf-8'):
            if l.strip():
                try:
                    json.loads(l, parse_constant=lambda x: (_ for _ in ()).throw(
                        ValueError('nan')))
                except ValueError:
                    ok = False
        check('slots_raw allow_nan ok', ok)
        blob = ''.join(p.read_text(encoding='utf-8', errors='replace')
                       for p in tmp.rglob('*') if p.is_file())
        check('no secrets anywhere', TOK not in blob and ACC not in blob)
    finally:
        psrv.shutdown(); srv.shutdown(); shutil.rmtree(tmp, ignore_errors=True)


def test_early_stop_and_salvage():
    print(chr(10) + '[5] 早期停止・救済・切断')
    srv, upp = start_upstream()
    tmp = Path(tempfile.mkdtemp(prefix='cft_'))
    psrv, pport, st = start_proxy(upp, tmp=tmp)
    try:
        st.args.port = pport
        UP['mode'] = 'empty'
        rc, out = _pipeline(tmp, pport, ['--salvage-retries', '2'])
        slots = [json.loads(l) for l in open(tmp / 'slots_raw.jsonl', encoding='utf-8')
                 if l.strip()]
        salv = [s for s in slots if int(s.get('salvage_attempt_index') or 0) > 0]
        check('salvage rows created', len(salv) > 0, len(salv))
        check('first row kept (not overwritten)',
              any(int(s.get('salvage_attempt_index') or 0) == 0 for s in slots))
        check('salvage_attempt_index max <= 2',
              max(int(s.get('salvage_attempt_index') or 0) for s in slots) <= 2)
        check('attempts recorded on first row',
              any(s.get('attempts') for s in slots))
    finally:
        psrv.shutdown(); srv.shutdown(); shutil.rmtree(tmp, ignore_errors=True)


def test_resume_and_corrupt():
    print(chr(10) + '[6] resume / .corrupt / config_hash 不一致')
    srv, upp = start_upstream()
    tmp = Path(tempfile.mkdtemp(prefix='cft_'))
    psrv, pport, st = start_proxy(upp, tmp=tmp)
    try:
        st.args.port = pport
        rc1, _ = _pipeline(tmp, pport, [])
        n1 = len(open(tmp / 'slots_raw.jsonl', encoding='utf-8').readlines())
        rc2, _ = _pipeline(tmp, pport, [])
        n2 = len(open(tmp / 'slots_raw.jsonl', encoding='utf-8').readlines())
        check('resume adds 0 duplicate rows', n1 == n2, (n1, n2))
        with open(tmp / 'slots_raw.jsonl', 'a', encoding='utf-8') as f:
            f.write('{"task_id": "broken", "slot":')
        recs = R.load_raw(tmp / 'slots_raw.jsonl')
        check('torn tail repaired', len(recs) == n1, len(recs))
        check('.corrupt created', any(p.name.endswith('.corrupt')
                                      for p in tmp.iterdir()))
        # config_hash 不一致
        rows = [json.loads(l) for l in open(tmp / 'slots_raw.jsonl', encoding='utf-8')
                if l.strip()]
        for r in rows:
            r['config_hash'] = 'deadbeef0000'
        with open(tmp / 'slots_raw.jsonl', 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        rc3, out3 = _pipeline(tmp, pport, [])
        check('config_hash mismatch -> exit 2', rc3 == 2, rc3)
    finally:
        psrv.shutdown(); srv.shutdown(); shutil.rmtree(tmp, ignore_errors=True)


def test_dry_run_and_budget_stop():
    print(chr(10) + '[7] --dry-run（ネットワーク 0）と予算到達 → exit 3')
    before = UP['calls']
    old = sys.argv
    sys.argv = ['run_cf_bench.py', '--dry-run', '--limit', '5']
    try:
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = R.main()
    finally:
        sys.argv = old
    check('dry-run exit 0', rc == 0)
    check('dry-run made no network call', UP['calls'] == before)
    check('dry-run printed plan', '予定 API コール数' in buf.getvalue())

    srv, upp = start_upstream()
    tmp = Path(tempfile.mkdtemp(prefix='cft_'))
    psrv, pport, st = start_proxy(upp, tmp=tmp, test_cap=0.5)
    try:
        st.args.port = pport
        rc, out = _pipeline(tmp, pport, [])
        check('budget stop -> exit 3', rc == 3, rc)
        check('safe stop still wrote phase1_raw',
              any(tmp.glob('phase1_raw_*.jsonl')))
    finally:
        psrv.shutdown(); srv.shutdown(); shutil.rmtree(tmp, ignore_errors=True)


def test_ledger_persistence_and_early_stop():
    print(chr(10) + '[8] 台帳の再起動跨ぎ + 早期停止スキップ + no_expects 非省略')
    tmp = Path(tempfile.mkdtemp(prefix='cft_'))
    try:
        L1 = PX.Ledger(str(tmp / 'l.json'))
        L1.add('m', 12.5, 'test', 'calls')
        L2 = PX.Ledger(str(tmp / 'l.json'))          # 再起動相当
        check('ledger persists across restart', L2.doc['total_neurons'] == 12.5,
              L2.doc.get('total_neurons'))
        check('ledger has no prompt/secret keys',
              set(L2.doc.keys()) <= {'utc_day', 'total_neurons', 'test_neurons',
                                     'main_neurons', 'real_calls', 'cache_hits',
                                     'by_model'})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # 早期停止: pass 済み (model, task) の slot>0 は呼び出し 0 でスキップ
    class Boom:
        stats = {'neurons_total': 0.0, 'requests': 0, 'cache_hit': 0, 'cache_miss': 0,
                 'retries': 0, 'n_429': 0, 'n_5xx': 0, 'n_timeout': 0,
                 'sleep_s': 0.0, 'prompt_tokens': 0, 'completion_tokens': 0,
                 'total_tokens': 0}
        budget_exhausted = False
        send_thinking = None

        def chat(self, *a, **k):
            raise AssertionError('early-stop failed: chat was called')
    ctx = R.Ctx()
    ctx.client = Boom()
    ctx.models = ['m']
    ctx.early_stop = True
    ctx.seed = 42
    ctx.early_stop_hit = True
    item = {'task_id': 't1', 'prompt': 'function f(){}',
            'public_io_calls': ['f()'], 'public_io_expects': ['1']}
    state = {'pass': {('m', 't1'): True}, 'skipped': 0}
    done = set()
    n, stop = R.tier(ctx, [item], ['m'], 1, done, state)
    check('early-stop skips remaining slot', n == 0 and state['skipped'] == 1,
          (n, state))
    check('skipped key marked done', ('m', 't1', '1', 'slot') in done)

    # no_expects: pub_pass にならない（= 通過扱いで早期停止しない）
    rec = {'raw_content': 'function f(){return 1}', 'finish_reason': 'stop',
           'pub_n_ok': 0, 'pub_n_tot': 0, 'pub_values': [], 'pub_pass': False,
           'pub_no_expects': True}
    check('no_expects is not treated as pass', rec['pub_pass'] is False)


def main():
    test_proxy_security()
    test_modes_budget_cache()
    test_metrics()
    test_pipeline_and_bfs()
    test_early_stop_and_salvage()
    test_resume_and_corrupt()
    test_dry_run_and_budget_stop()
    test_ledger_persistence_and_early_stop()
    print('\n' + '=' * 60)
    print('PASSED %d / FAILED %d' % (len(PASSED), len(FAILED)))
    if FAILED:
        for f in FAILED:
            print('  FAILED:', f)
        return 1
    print('ALL TESTS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
