"""hcmp_lib.py — Colab 側の比較ハーネス共通ライブラリ（Aider / OpenCode）。

外部 API には一切送らない。推論は http://127.0.0.1:8090/v1（llama-server, b13735）のみ。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

BASE = Path('/content/hcmp')
ITEMS_PATH = BASE / 'items_full161.jsonl'
PUBVERIFY = BASE / 'pubverify.js'
TMP_ROOT = BASE / 'tmp'
PORT = int(os.environ.get('HCMP_PORT', '8090'))
API_BASE = 'http://127.0.0.1:%d/v1' % PORT
def _newest_server_log():
    import glob as _g
    fs = sorted(_g.glob(str(BASE / 'logs' / 'server*.log')), key=lambda x: os.path.getmtime(x))
    return Path(fs[-1]) if fs else (BASE / 'logs' / 'server_8192.log')


SERVER_LOG = _newest_server_log()
AIDER_BIN = '/content/venv_aider/bin/aider'
MODEL_ARG = 'openai/qwen2.5-coder-3b-instruct'

_FENCE = '```'
_FUNC_RE = re.compile(r'(?:async\s+)?function\s+\w+\s*\(')
_THOUGHT_RE = re.compile(r'<(thinking|think)>.*?</\1>', re.S)


def load_items():
    return [json.loads(l) for l in ITEMS_PATH.open(encoding='utf-8') if l.strip()]


def extract_code(text):
    """phase1.extract_code と同じ規則（思考除去 → フェンス → 最初の function 以降）。"""
    raw = text or ''
    t = _THOUGHT_RE.sub('', raw).strip()
    i = t.find(_FENCE)
    if i >= 0:
        rest = t[i + 3:]
        nl = rest.find('\n')
        body = rest if nl < 0 else rest[nl + 1:]
        j = body.find(_FENCE)
        if j >= 0:
            body = body[:j]
        t = body.strip()
    m = _FUNC_RE.search(t)
    if m and m.start() > 0:
        t = t[m.start():]
    return t.strip()


def stub_text(item):
    """問題の JS ひな型（コメント + 空の関数本体）。"""
    p = (item.get('prompt') or '').rstrip()
    if not p.rstrip().endswith('}'):
        p = p + '\n}\n'
    return p + '\n'


def build_message(item):
    fn = item['fn_name']
    lines = ['Implement the JavaScript function `%s` in the file `%s.js`.' % (fn, fn),
             'The file currently holds the description as comments and an empty body.',
             'Replace the whole file with a complete, correct implementation '
             '(plain JavaScript, CommonJS-safe, no imports, no console output).',
             'It must satisfy these public examples exactly:']
    for c, e in zip(item['public_io_calls'], item['public_io_expects']):
        lines.append('- `%s` must return `%s`' % (c, e))
    lines.append('Keep the function name and parameter list exactly as given.')
    return '\n'.join(lines)


def pub_verify(item, code):
    examples = [[c, e] for c, e in zip(item['public_io_calls'], item['public_io_expects'])]
    if not examples:
        return {'pub_pass': None, 'pub_n_ok': None, 'pub_n_tot': 0, 'pub_error': 'no_public_io'}
    try:
        p = subprocess.run(['node', str(PUBVERIFY)],
                           input=json.dumps({'examples': examples,
                                             'candidates': [{'id': 0, 'code': code}]},
                                            ensure_ascii=False),
                           capture_output=True, text=True, timeout=300, encoding='utf-8')
    except Exception as e:
        return {'pub_pass': False, 'pub_n_ok': 0, 'pub_n_tot': len(examples),
                'pub_error': 'pubverify_exc:%r' % (e,)}
    if p.returncode != 0:
        return {'pub_pass': False, 'pub_n_ok': 0, 'pub_n_tot': len(examples),
                'pub_error': 'pubverify_rc=%d' % p.returncode}
    try:
        vr = json.loads(p.stdout)[0]
    except Exception as e:
        return {'pub_pass': False, 'pub_n_ok': 0, 'pub_n_tot': len(examples),
                'pub_error': 'pubverify_bad_json:%r' % (e,)}
    n_ok, n_tot = int(vr.get('n_ok') or 0), int(vr.get('n_tot') or len(examples))
    return {'pub_pass': bool(n_ok == n_tot and n_tot > 0), 'pub_n_ok': n_ok,
            'pub_n_tot': n_tot, 'pub_error': (vr.get('error') or None)}


def write_opencode_config(tmpdir):
    cfg = {
        '$schema': 'https://opencode.ai/config.json',
        'provider': {
            'openai': {
                'options': {'baseURL': API_BASE, 'apiKey': 'dummy'},
                'models': {'qwen2.5-coder-3b-instruct': {}},
            }
        },
        'model': 'openai/qwen2.5-coder-3b-instruct',
        'autoupdate': False,
        'share': 'disabled',
    }
    (tmpdir / 'opencode.json').write_text(json.dumps(cfg, indent=1), encoding='utf-8')
    # グローバル設定にも同じ内容を置く（プロジェクト設定だけでは provider が拾われない）
    gdir = Path('/root/.config/opencode')
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / 'opencode.json').write_text(json.dumps(cfg, indent=1), encoding='utf-8')


def harness_cmd(harness, item, fname, msg):
    if harness == 'aider':
        return [AIDER_BIN, '--model', MODEL_ARG,
                '--openai-api-base', API_BASE, '--openai-api-key', 'dummy',
                '--edit-format', 'whole', '--yes-always', '--no-git',
                '--no-auto-commits', '--no-analytics', '--message', msg, fname]
    if harness == 'opencode':
        return ['opencode', 'run', '--model', 'openai/qwen2.5-coder-3b-instruct',
                '--format', 'json', '--auto', msg]
    raise ValueError(harness)


def harness_env(harness):
    env = dict(os.environ)
    env['OPENAI_API_KEY'] = 'dummy'
    env['OPENAI_BASE_URL'] = API_BASE
    env['OPENAI_API_BASE'] = API_BASE
    env['HCMP_PORT'] = str(PORT)
    for k in ('ANTHROPIC_API_KEY', 'GEMINI_API_KEY', 'GROQ_API_KEY', 'MISTRAL_API_KEY',
              'OPENROUTER_API_KEY', 'DEEPSEEK_API_KEY', 'HF_TOKEN', 'COHERE_API_KEY'):
        env.pop(k, None)
    if harness == 'aider':
        env['AIDER_ANALYTICS_DISABLE'] = '1'
    if harness == 'opencode':
        env['OPENCODE_DISABLE_AUTOUPDATE'] = '1'
        env['OPENCODE_DISABLE_MODELS_FETCH'] = '1'
    return env


def server_log_mark():
    try:
        return SERVER_LOG.stat().st_size
    except Exception:
        return 0


def server_log_delta(mark):
    try:
        with SERVER_LOG.open('rb') as f:
            f.seek(mark)
            return f.read().decode('utf-8', 'replace')
    except Exception:
        return ''


_TOK_RE = re.compile(r'n_prompt\s*=\s*(\d+)|prompt eval.*?(\d+) tokens|n_tokens\s*=\s*(\d+)')
_POST_RE = re.compile(r'POST /v1/chat/completions')


TOK_LINE = re.compile('Tok' + 'ens:' + r'\s*([\d.]+k?)\s+sent,\s*([\d.]+k?)\s+received')


def _num2(x):
    x = x.strip().lower()
    return int(float(x[:-1]) * 1000) if x.endswith('k') else int(float(x))


def aider_tokens(out):
    """Aider 自身が表示する 'Tokens: X sent, Y received' を正とする。

    注意: llama-server ログの `prompt eval time / N tokens` は **未キャッシュ分だけ**、
    `eval time / M tokens` は **prompt_n + predicted_n** を含むため、そのまま
    prompt/completion に使うと二重計上になる（2026-12-29 の初回集計で発生）。
    """
    m = TOK_LINE.findall(out or '')
    if not m:
        return None, None
    return (sum(_num2(a) for a, _b in m), sum(_num2(b) for _a, b in m))


def opencode_tokens(out):
    """step_finish の tokens は input(未キャッシュ) + cache.read + output = total。"""
    tp = tc = 0
    seen = False
    for line in (out or '').splitlines():
        line = line.strip()
        if not line.startswith('{'):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get('type') != 'step_finish':
            continue
        tk = (ev.get('part') or {}).get('tokens') or {}
        cache = tk.get('cache') or {}
        tp += int(tk.get('input') or 0) + int(cache.get('read') or 0)
        tc += int(tk.get('output') or 0)
        seen = True
    return (tp, tc) if seen else (None, None)


def parse_server_delta(delta):
    """サーバログ差分から LLM コール数とトークン数を拾う（取れなければ None）。"""
    pe = re.findall(r'prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens', delta)
    ev = re.findall(r'eval time =\s*([\d.]+) ms /\s*(\d+) tokens', delta)
    tt = re.findall(r'total time =\s*([\d.]+) ms', delta)
    return {'n_llm_calls': len(pe) or None,
            'tok_prompt': sum(int(b) for _a, b in pe) if pe else None,
            'tok_completion': sum(int(b) for _a, b in ev) if ev else None,
            'server_ms_sum': sum(float(x) for x in tt) if tt else None}


def run_one(harness, item, timeout=180.0):
    """1 問を隔離ディレクトリで実行し、行レコードを返す。"""
    fn = item['fn_name']
    tid = item['task_id']
    tmpdir = TMP_ROOT / ('%s_%s' % (harness, tid))
    if tmpdir.exists():
        shutil.rmtree(tmpdir, ignore_errors=True)
    tmpdir.mkdir(parents=True, exist_ok=True)
    fpath = tmpdir / ('%s.js' % fn)
    fpath.write_text(stub_text(item), encoding='utf-8')
    if harness == 'opencode':
        write_opencode_config(tmpdir)
    msg = build_message(item)
    cmd = harness_cmd(harness, item, fpath.name, msg)
    env = harness_env(harness)
    mark = server_log_mark()
    t0 = time.time()
    timed_out = False
    try:
        p = subprocess.run(cmd, cwd=str(tmpdir), capture_output=True, text=True,
                           timeout=timeout, env=env, encoding='utf-8', errors='replace',
                           start_new_session=True)
        out, err, rc = p.stdout or '', p.stderr or '', p.returncode
    except subprocess.TimeoutExpired as e:
        timed_out = True
        out = (e.stdout or b'').decode('utf-8', 'replace') if isinstance(e.stdout, bytes) else (e.stdout or '')
        err = (e.stderr or b'').decode('utf-8', 'replace') if isinstance(e.stderr, bytes) else (e.stderr or '')
        rc = -9
        subprocess.run('pkill -f "opencode run" || true', shell=True)
        subprocess.run('pkill -f "venv_aider/bin/aider" || true', shell=True)
    wall = round(time.time() - t0, 2)
    delta = server_log_delta(mark)
    srv = parse_server_delta(delta)
    m_tok = re.findall(r'Tokens:\s*([\d.]+\s*k?)\s*sent,\s*([\d.]+\s*k?)\s*received', out or '')
    if m_tok and srv.get('tok_prompt') is None:
        def _num(x):
            x = x.strip().lower()
            return int(float(x[:-1]) * 1000) if x.endswith('k') else int(float(x))
        srv['tok_prompt'] = sum(_num(a) for a, b in m_tok)
        srv['tok_completion'] = sum(_num(b) for a, b in m_tok)

    # --- ハーネス出力テキスト（opencode: JSON イベント / aider: stdout 全文）---
    text_answer = ''
    srv['token_source'] = 'llama_server_log(uncached_prompt, eval)'
    if harness == 'opencode':
        for line in (out or '').splitlines():
            line = line.strip()
            if not line.startswith('{'):
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get('type') == 'text':
                text_answer += ((ev.get('part') or {}).get('text') or '') + '\n'
        tp, tc = opencode_tokens(out)
        if tp is not None:
            srv['tok_prompt'], srv['tok_completion'] = tp, tc
            srv['token_source'] = 'opencode_step_finish(input+cache.read, output)'
    else:
        text_answer = out or ''
        sent, recv = aider_tokens(out)
        if sent is not None:
            srv['tok_prompt'], srv['tok_completion'] = sent, recv
            srv['token_source'] = 'aider_stdout_tokens_line(sent, received)'

    file_text = fpath.read_text(encoding='utf-8', errors='replace')
    code = extract_code(file_text)
    # モデルが存在しないパス（例: path/to/<fn>.js）へ書き込んだ場合の救済:
    # 一時ディレクトリ内の別 .js に実装があればそれを採用する（fallback_js に記録）。
    fallback_js = None
    if not (_FUNC_RE.search(code or '')):
        for cand in sorted(tmpdir.rglob('*.js')):
            if cand == fpath:
                continue
            try:
                c2 = extract_code(cand.read_text(encoding='utf-8', errors='replace'))
            except Exception:
                continue
            if _FUNC_RE.search(c2 or ''):
                code, fallback_js = c2, str(cand.relative_to(tmpdir))
                break
    extract_ok = bool(code and _FUNC_RE.search(code))
    pv = pub_verify(item, code) if extract_ok else {
        'pub_pass': False, 'pub_n_ok': 0, 'pub_n_tot': len(item['public_io_calls']),
        'pub_error': 'no_code_extracted'}
    apply_ok = bool(file_text.strip() and file_text.strip() != stub_text(item).strip())

    err_type = None
    if timed_out:
        err_type = 'timeout'
    elif rc != 0:
        err_type = 'non_zero_exit'
    elif not extract_ok:
        err_type = 'extract_failed'
    elif not apply_ok:
        err_type = 'apply_failed'

    if fallback_js and err_type == 'extract_failed':
        err_type = None
    text_code = extract_code(text_answer) if text_answer else ''
    text_extract_ok = bool(text_code and _FUNC_RE.search(text_code))
    pv_text = pub_verify(item, text_code) if text_extract_ok else None

    row = {
        'task_id': tid, 'harness': harness,
        'harness_version': HARNESS_VERSION.get(harness),
        'model_tag': 'qwen2.5-coder-3b-instruct-q4_k_m',
        'seed': None, 'format_mode': 'whole' if harness == 'aider' else 'agent-edit',
        'temperature': None,
        'wall_sec_item': wall, 'api_elapsed_s': srv.get('server_ms_sum') and round(srv['server_ms_sum'] / 1000.0, 3),
        'prompt_tokens': srv.get('tok_prompt'),
        'completion_tokens': srv.get('tok_completion'),
        'total_tokens': (srv['tok_prompt'] + srv['tok_completion'])
        if srv.get('tok_prompt') is not None and srv.get('tok_completion') is not None else None,
        'n_llm_calls': srv.get('n_llm_calls'), 'token_source': srv.get('token_source'),
        'exit_code': rc, 'timed_out': timed_out,
        'extract_ok': extract_ok, 'apply_ok': apply_ok, 'error_type': err_type,
        'fallback_js': fallback_js,
        'raw_code': code,
        'raw_stdout_tail': out[-1500:], 'raw_stderr_tail': err[-1500:],
        'pub_pass': pv['pub_pass'], 'pub_n_ok': pv['pub_n_ok'],
        'pub_n_tot': pv['pub_n_tot'], 'pub_error': pv['pub_error'],
        # ハーネスがファイルに書けなかった場合の参考値（**主指標はファイル側**）
        'text_extract_ok': text_extract_ok,
        'text_code': text_code[:4000],
        'pub_pass_text': (pv_text or {}).get('pub_pass'),
        'pub_n_ok_text': (pv_text or {}).get('pub_n_ok'),
    }
    shutil.rmtree(tmpdir, ignore_errors=True)
    return row


HARNESS_VERSION = {}


def read_jsonl_tolerant(path):
    """末尾破損行を .corrupt へ退避してから読み込む（resume 用）。"""
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_text(encoding='utf-8', errors='replace')
    rows = []
    lines = raw.split('\n')
    bad = []
    for ln in lines:
        if not ln.strip():
            continue
        try:
            rows.append(json.loads(ln))
        except Exception:
            bad.append(ln)
    if bad:
        cor = path.with_suffix(path.suffix + '.corrupt')
        with cor.open('a', encoding='utf-8') as f:
            for b in bad:
                f.write(b + '\n')
        good = '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n'
        path.write_text(good, encoding='utf-8')
    return rows


def append_row(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
