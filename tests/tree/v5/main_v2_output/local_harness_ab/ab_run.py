"""HumanEval-JS 20 問で A（素のモデル）/B（探索+投票）/C（+FIX_LOOP）を A/B 実測する。

隔離ディレクトリ: v5/main_v2_output/local_harness_ab/ のみに書き込む。
参照のみ: v5/main_v2_output/humaneval_js_try/（items / smoke20 / hidden tests / judge_extract.js）、
          diag/runner.js、v3/next_modules/harness/（Step 0 で動作確認: 109 tests OK・不使用）。

設計の要点（公平性）:
  - 全条件で **まったく同じプロンプト**（HumanEval-JS の prompt 列 = 関数シグネチャ+説明コメント+公開例）。
  - 全条件で **同じ最小後処理**（思考除去 → Markdown コードブロック抽出 → 最初の function 以降）。
  - 隠しテスト（tests_hidden.jsonl）は **最終採点のみ**。B/C の検証・クラスタ・FIX フィードバックは
    問題文中の **公開 IO 例** と構文/実行時エラーのみを使う。
  - A = N1 / T0 / 単発。B = N5 / T0.7 / 公開 IO 通過クラスタ多数決。C = B + 公開エラー限定 FIX_LOOP (最大2回)。

2026-12-28 改修（Section 1 / 2 / 4）
  - MAX_TOKENS 180 → 1024（512/768/1024/none 切替）＋ finish_reason=length の自動継続生成。
  - n_ctx >= 4096 起動時検査。公開エラーは全件（err_mode=all 既定）をモデルへ渡す。
  - 後方互換: single_3b.py / oracle_b.py が使う ``llm`` / ``postprocess`` / ``node_eval_public``
    （4 タプル）のシグネチャは維持。情報量は ``*_full`` 側で拡張。
  - 既存 results/*.jsonl は上書きしない（新規名のみ）。
"""
from __future__ import annotations
import json, os, re, subprocess, sys, time, urllib.request, hashlib, argparse, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
HV = HERE.parent / 'humaneval_js_try'
CPULLM = HERE.parents[2]
RUNNER = CPULLM / 'diag' / 'runner.js'
JUDGE_EXTRACT = HV / 'judge_extract.js'
BASE_URL = 'http://127.0.0.1:8080/v1'
MODEL_TAG = 'qwen2.5-coder-1.5b-instruct-q4_k_m'

SEED = 42
# --- Section 1: トークン / 継続生成 ---
MAX_TOKENS_CHOICES = (512, 768, 1024, None)
LEGACY_MAX_TOKENS = 180                # 旧切り捨て cap（--allow-legacy-cap 明示時のみ許可）


def parse_max_tokens(s, allow_legacy=False):
    """'512' / '768' / '1024' / 'none' → int | None（未対応値は fail-fast）。

    旧 180 は**既定拒否**。`allow_legacy=True`（`--allow-legacy-cap` 明示）時のみ許可
    ＝単一因子 A/B（180 vs 1024）比較用（phase1.py と同一仕様）。
    """
    t = str(s).strip().lower()
    if t in ('none', 'null', 'server'):
        v = None
    else:
        try:
            v = int(t)
        except ValueError:
            raise SystemExit(f'FATAL: --max-tokens must be one of '
                             f'{[str(x) for x in MAX_TOKENS_CHOICES]}, got {s!r}')
    allowed = (MAX_TOKENS_CHOICES if not allow_legacy
               else MAX_TOKENS_CHOICES + (LEGACY_MAX_TOKENS,))
    if v not in allowed:
        raise SystemExit(f'FATAL: --max-tokens must be one of '
                         f'{[str(x) for x in allowed]}, got {s!r}'
                         + ('' if allow_legacy else
                            ' (180 requires explicit --allow-legacy-cap)'))
    return v
MAX_TOKENS = 1024                    # 旧 180 を置換
TOTAL_MAX_TOKENS = 2048              # 継続生成の安全上限（2048〜4096）
MAX_CONTINUATION_ROUNDS = 3
MIN_N_CTX = 4096
N_CTX_FAIL_FAST = False
GEN_TIMEOUT = 180                    # >= 120s
# --- Section 2 / 4 ---
ERR_MODE = 'all'                     # 'all' | 'first'（既定 all）
COMMENT_POLICY = 'default'           # 'default' | 'no_comments'（max_tokens と独立）
# no_comments はプロンプト側の指示で適用（生成後のコメント除去 = 破壊なのでしない）。
COMMENT_INSTRUCTION = (' Do not include any comments (// or /* */) in the output code.')
FIX_TEMPS = (0.0, 0.3)               # FIX r1/r2 温度（配列で柔軟）
RUN_MODE = 'collect'                 # 'collect'（研究・収集: 全 FIX 試行）| 'prod'（early-stop 可）
PREV_CODE_CAP = None                 # None = 前回コード全文（旧 [:1200] 撤廃）
ERR_CAP = None                       # None = 公開エラー全文（旧 [:200] 撤廃）
REPEAT_MIN_RUN = 24
REPEAT_MIN_TIMES = 3
CONTINUE_NUDGE = ('Continue exactly where you stopped. Do not repeat any text you have '
                  'already written. Output only the remaining code.')
# n_ctx × total_max_tokens の予算矛盾対策（phase1.py と同一式）:
#   残り予算 = min(max_tokens, total_max_tokens - used, n_ctx - prompt - used - MARGIN)
N_CTX_MARGIN = 256

N_B = 5
T_B = 0.7
FIX_ROUNDS = 2
BUDGET_CAP = N_B + FIX_ROUNDS          # 1 問あたりの総生成回数上限（=7）

# 実行時に main() が上書きする（llm() 互換ラッパーから参照）
CFG = {'max_tokens': MAX_TOKENS, 'total_max_tokens': TOTAL_MAX_TOKENS,
       'max_continuation_rounds': MAX_CONTINUATION_ROUNDS, 'timeout_s': GEN_TIMEOUT,
       'min_n_ctx': MIN_N_CTX, 'n_ctx_fail_fast': N_CTX_FAIL_FAST,
       'err_mode': ERR_MODE, 'mode': RUN_MODE, 'n_ctx': None,
       'comment_policy': COMMENT_POLICY, 'audit_warnings': []}


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


# ---------------------------------------------------------------- n_ctx 検査（Section 1）
def _find_n_ctx(doc):
    if isinstance(doc, dict):
        if isinstance(doc.get('n_ctx'), int):
            return doc['n_ctx']
        for v in doc.values():
            got = _find_n_ctx(v)
            if got is not None:
                return got
    elif isinstance(doc, list):
        for v in doc:
            got = _find_n_ctx(v)
            if got is not None:
                return got
    return None


def check_n_ctx(port=8080, min_n_ctx=MIN_N_CTX, fail_fast=N_CTX_FAIL_FAST, warnings=None):
    """llama-server `/props` → `/v1/models` の順に n_ctx を読む。取れなければ黙らず警告。"""
    warn = CFG['audit_warnings'] if warnings is None else warnings
    last = None
    for path in ('props', 'v1/models'):
        try:
            req = urllib.request.Request(f'http://127.0.0.1:{port}/{path}')
            with urllib.request.urlopen(req, timeout=15) as r:
                doc = json.loads(r.read().decode('utf-8'))
            n = _find_n_ctx(doc)
            if n is not None:
                CFG['n_ctx'] = n
                if n < min_n_ctx:
                    msg = (f'n_ctx_insufficient: server n_ctx={n} < required {min_n_ctx} '
                           f'(worst-case input ~953tok + output {CFG["max_tokens"]}tok)')
                    if fail_fast:
                        raise SystemExit('FATAL: ' + msg)
                    warn.append(msg)
                return n
        except SystemExit:
            raise
        except Exception as e:
            last = f'{type(e).__name__}: {e}'
    warn.append('n_ctx_unavailable: could not read n_ctx (/props, /v1/models); '
                f'last_error={last}')
    return None


# ---------------------------------------------------------------- 反復検出（Section 1）
def detect_repeat_loop(text, min_run=REPEAT_MIN_RUN, min_times=REPEAT_MIN_TIMES):
    """**明確な**同一フレーズ反復のときだけ True（部分一致は検出しない）。"""
    if not text:
        return False
    n = len(text)
    max_unit = min(min_run, n // min_times)
    for unit_len in range(8, max_unit + 1):
        unit = text[n - unit_len:]
        need = unit * min_times
        if n >= len(need) and text[n - len(need):] == need:
            return True
    return False


def _cap(s, cap):
    return s if cap is None else s[:cap]


# ---------------------------------------------------------------- model call
def llm(prompt: str, temperature: float, seed: int, max_tokens: int = None):
    """OpenAI 互換 /v1/chat/completions（llama-server）へ直列 1 リクエスト。

    finish_reason=length なら安全上限まで自動継続する。旧シグネチャ互換のため
    ``text`` / ``sec`` / ``n_tok`` / ``tps`` を必ず返し、観測項目を追加で載せる。
    """
    per_round = CFG['max_tokens'] if max_tokens is None else int(max_tokens)
    # comment_policy を初回メッセージに適用（max_tokens と独立・出力の破壊はしない）
    first_prompt = (prompt + COMMENT_INSTRUCTION
                    if CFG.get('comment_policy') == 'no_comments' else prompt)
    messages = [{'role': 'user', 'content': first_prompt}]
    chunks, full = [], ''
    ptok_first = ptok_tot = ctok_tot = 0
    elapsed = 0.0
    finish = None
    rounds = 0
    repeat = False
    clipped = False
    seed_echo = False
    tps = 0.0

    while True:
        mt = per_round
        if CFG['total_max_tokens'] is not None:
            remain = CFG['total_max_tokens'] - ctok_tot
            if remain <= 0:
                break
            mt = min(mt, remain)
        # n_ctx 予算の動的クリップ（round>0 のみ。round0 は check_n_ctx が担保）
        if rounds > 0 and CFG.get('n_ctx') is not None:
            room = CFG['n_ctx'] - ptok_first - ctok_tot - N_CTX_MARGIN
            if room < mt:
                clipped = True
                if room <= 0:
                    CFG['audit_warnings'].append(
                        f'n_ctx_budget_exhausted: round={rounds} '
                        f'n_ctx={CFG["n_ctx"]} prompt={ptok_first} used={ctok_tot} '
                        f'margin={N_CTX_MARGIN}')
                    break
                CFG['audit_warnings'].append(
                    f'n_ctx_budget_clipped: round={rounds} mt {mt}->{room} '
                    f'(n_ctx={CFG["n_ctx"]} prompt={ptok_first} used={ctok_tot} '
                    f'margin={N_CTX_MARGIN})')
                mt = room
        payload = {'model': MODEL_TAG, 'messages': messages,
                   'temperature': float(temperature), 'seed': int(seed),
                   'max_tokens': int(mt)}
        req = urllib.request.Request(BASE_URL + '/chat/completions',
                                     data=json.dumps(payload).encode('utf-8'),
                                     headers={'Content-Type': 'application/json'})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=float(CFG['timeout_s'])) as r:
            doc = json.loads(r.read().decode('utf-8'))
        el = time.time() - t0
        elapsed += el
        ch = (doc.get('choices') or [{}])[0]
        text = ((ch.get('message') or {}).get('content') or '')
        usage = doc.get('usage') or {}
        tim = doc.get('timings') or {}
        ptok = int(usage.get('prompt_tokens') or 0)
        ctok = int(usage.get('completion_tokens') or 0)
        finish = ch.get('finish_reason')
        seed_echo = bool(doc.get('seed') is not None and int(doc.get('seed')) == int(seed))
        if not tps:
            tps = round(float(tim.get('predicted_per_second') or 0), 2)
        if rounds == 0:
            ptok_first = ptok
        ptok_tot += ptok
        ctok_tot += ctok
        chunks.append({'round': rounds, 'raw': text, 'prompt_tokens': ptok,
                       'completion_tokens': ctok, 'finish_reason': finish,
                       'elapsed_s': round(el, 3), 'max_tokens_sent': int(mt)})
        full += text

        if finish != 'length':
            break
        if detect_repeat_loop(full):          # 明確な反復のみ停止（生出力は全保存）
            repeat = True
            break
        if rounds >= CFG['max_continuation_rounds']:
            break
        if CFG['total_max_tokens'] is not None and ctok_tot >= CFG['total_max_tokens']:
            break
        rounds += 1
        messages = messages + [{'role': 'assistant', 'content': full},
                               {'role': 'user', 'content': CONTINUE_NUDGE}]

    return {'text': full, 'raw': full, 'chunks': chunks,
            'finish_reason': finish, 'continued_rounds': rounds,
            'repeat_loop_detected': repeat,
            'n_ctx_budget_clipped': clipped,
            'truncated': bool(finish == 'length'),
            'prompt_tokens': ptok_first, 'prompt_tokens_total': ptok_tot,
            'completion_tokens': ctok_tot,
            'sec': round(elapsed, 3), 'n_tok': ctok_tot, 'tps': tps,
            'seed_echo': seed_echo, 'nondeterministic': (not seed_echo)}


# ---------------------------------------------------------------- postprocess
_FENCE_OPEN = '```'
_FUNC_RE = re.compile(r'(?:async\s+)?function\s+\w+\s*\(')
# 表示層が <thinking>…</thinking> を HTML として消すため、素のツール表示では .*? に見える。
# 実バイトは '<thinking>.*?</thinking>'（原ファイルの hex で確認済み）。
# <thinking>…</thinking> /  thinking… の両対応（後方参照で異種タグ誤マッチを防ぐ）。
# 閉じタグ欠落時はマッチしない＝本文は消さない（thought_unclosed として別記録）。
_THOUGHT_RE = re.compile(r'<(thinking|think)>.*?</>', re.S)
_THOUGHT_OPEN_RE = re.compile(r'<(thinking|think)>')


def count_comment_lines(code):
    n = 0
    for ln in (code or '').splitlines():
        s = ln.strip()
        if s.startswith('//') or s.startswith('/*') or s.startswith('*') or s.endswith('*/'):
            n += 1
    return n


def extract_code(text: str):
    """思考除去 → コードブロック抽出 → 最初の function 以降。**コード本体は切り捨てない**。

    閉じ ``` 欠落でもフェンス内側を全量保持し ``code_fence_closed=False`` を記録する。
    """
    raw = text or ''
    t, n_thought = _THOUGHT_RE.subn('', raw)
    thought_chars = (len(raw) - len(t)) if n_thought else 0
    thought_unclosed = bool(_THOUGHT_OPEN_RE.search(t))
    t = t.strip()
    fence_used, fence_closed, lang = False, True, None
    i = t.find(_FENCE_OPEN)
    if i >= 0:
        fence_used = True
        rest = t[i + 3:]
        nl = rest.find('\n')
        lang = ((rest if nl < 0 else rest[:nl]).strip().lower()) or None
        body = rest if nl < 0 else rest[nl + 1:]
        j = body.find(_FENCE_OPEN)
        if j >= 0:
            body = body[:j]
        else:
            fence_closed = False
        t = body.strip()
    m2 = _FUNC_RE.search(t)
    if m2 and m2.start() > 0:
        t = t[m2.start():]
    code = t.strip()
    return code, {'code_fence_closed': bool(fence_closed), 'fence_used': bool(fence_used),
                  'fence_lang': lang, 'comment_lines': count_comment_lines(code),
                  'thought_removed': bool(n_thought),
                  'thought_unclosed': bool(thought_unclosed),
                  'thought_chars': int(thought_chars), 'truncated': False}


def postprocess(text: str) -> str:
    """後方互換（single_3b.py / oracle_b.py が str を期待）。メタは extract_code を使う。"""
    return extract_code(text)[0]


# ---------------------------------------------------------------- public IO
def parse_public_examples(io_str: str):
    """items.jsonl の io 文字列 'call => result ; ...' を [(call, expected_literal)] に。"""
    out = []
    if not io_str:
        return out
    for part in io_str.split(' ; '):
        if ' => ' not in part:
            continue
        call, res = part.rsplit(' => ', 1)
        out.append((call.strip(), res.strip()))
    return out


# 公開 IO 検証 JS。**全失敗を記録**する（旧: 最初の1件のみ if(!err)）。
_PUBLIC_JS = r'''
const vm=require('node:vm');
let buf='';process.stdin.on('data',d=>buf+=d);process.stdin.on('end',()=>{
  const req=JSON.parse(buf); const ex=req.examples||[]; const out=[];
  for(const c of (req.candidates||[])){
    let sb;
    try{ sb={console:{log(){},error(){},warn(){}}}; vm.createContext(sb);
         vm.runInContext(c.code+'\n;globalThis.__defined=true;', sb, {timeout:2000});
    }catch(e){ out.push({id:c.id, compile_error:(e.name?e.name+': ':'')+e.message,
                        n_ok:0, n_tot:ex.length, error:(e.name?e.name+': ':'')+e.message,
                        errors:[], values:[], detail:[], compiled:false}); continue; }
    const vals=[], errs=[], detail=[]; let okn=0;
    for(const [call, expLit] of ex){
      try{
        const got=vm.runInContext(call, sb, {timeout:2000});
        const exp=vm.runInContext('('+expLit+')', sb, {timeout:2000});
        const g=JSON.stringify(got), e=JSON.stringify(exp);
        const ok=(got===undefined&&exp===undefined)||(g===e);
        vals.push(g);
        if(ok){ okn+=1; detail.push({call:String(call),expected:e,actual:g,ok:true,error:null}); }
        else{ const m='Mismatch: '+call+' expected '+String(e)+' got '+String(g);
              errs.push(m); detail.push({call:String(call),expected:e,actual:g,ok:false,error:m}); }
      }catch(e2){
        const m=(e2.name?e2.name+': ':'')+String(e2.message);
        vals.push('ERR'); errs.push(m);
        detail.push({call:String(call),expected:String(expLit),actual:'ERR',ok:false,error:m});
      }
    }
    out.push({id:c.id, n_ok:okn, n_tot:ex.length, error:errs[0]||null,
              errors:errs, values:vals, detail:detail, compiled:true});
  }
  process.stdout.write(JSON.stringify(out));
});'''


def node_eval_public_full(code: str, examples):
    """公開 IO 例で検証し**全結果**を返す（dict）。

    ``detail`` に全例の input / expected / actual / ok / error を持つ。
    ``errors`` に全失敗メッセージ（旧は最初の1件のみ）。
    """
    if not examples:
        return {'n_ok': 0, 'n_tot': 0, 'error': None, 'errors': [], 'values': [],
                'detail': [], 'vkey': None, 'compiled': None, 'examples': []}
    # JS 側は candidates 配列を読む（単数 code では out=[] が返り AttributeError になる）
    payload = json.dumps({'examples': [[c, e] for c, e in examples],
                          'candidates': [{'id': 0, 'code': code}]},
                         ensure_ascii=False)
    p = subprocess.run(['node', '-e', _PUBLIC_JS], input=payload, capture_output=True,
                       text=True, timeout=60, encoding='utf-8')
    if p.returncode != 0:
        return {'n_ok': 0, 'n_tot': len(examples),
                'error': 'node_crash:' + (p.stderr or ''),
                'errors': ['node_crash:' + (p.stderr or '')], 'values': [], 'detail': [],
                'vkey': None, 'compiled': False, 'examples': []}
    d = json.loads(p.stdout)
    if isinstance(d, list):                 # JS は候補ごとに 1 件 push（本関数は単一候補）
        if not d:
            return {'n_ok': 0, 'n_tot': len(examples),
                    'error': 'node_empty_result', 'errors': ['node_empty_result'],
                    'values': [], 'detail': [], 'vkey': None, 'compiled': False,
                    'examples': []}
        d = d[0]
    if not isinstance(d, dict):
        return {'n_ok': 0, 'n_tot': len(examples),
                'error': f'node_bad_shape:{type(d).__name__}',
                'errors': [f'node_bad_shape:{type(d).__name__}'],
                'values': [], 'detail': [], 'vkey': None, 'compiled': False,
                'examples': []}
    if 'compile_error' in d:
        return {'n_ok': 0, 'n_tot': len(examples), 'error': d['compile_error'],
                'errors': [d['compile_error']], 'values': [], 'detail': [],
                'vkey': None, 'compiled': False, 'examples': []}
    values = d.get('values')
    return {'n_ok': d.get('n_ok', 0), 'n_tot': len(examples),
            'error': d.get('error'), 'errors': d.get('errors') or [],
            'values': values, 'detail': d.get('detail') or [],
            'vkey': json.dumps(values) if values is not None else None,
            'compiled': True, 'examples': [[c, e] for c, e in examples]}


def node_eval_public(code: str, examples):
    """後方互換（single_3b.py / oracle_b.py が 4 タプルを期待）。

    戻り値: (n_ok, n_total, error_or_None, values_key_for_cluster)
    """
    r = node_eval_public_full(code, examples)
    return r['n_ok'], r['n_tot'], r['error'], r['vkey']


def public_detail(res, examples, err_mode=None, cap=ERR_CAP):
    """FIX へ渡す公開エラー情報の組み立て（切り捨てなし）。

    - 'all'（既定）: 全例の input / expected / actual ＋ 全エラー全文。
    - 'first'      : 最初のエラー全文のみ（文字数スライスなし）。
    """
    mode = CFG['err_mode'] if err_mode is None else err_mode
    if not examples:
        return ''
    head = str(res.get('error') or '')
    if cap is not None:
        head = head[:cap]
    if mode == 'first':
        return head
    rows = []
    for i, (call, exp) in enumerate(examples):
        act = '<missing>'
        detail = res.get('detail') or []
        if i < len(detail):
            act = detail[i].get('actual', '<missing>')
        rows.append(f'[{i + 1}] input:    {call}\n'
                    f'    expected: {exp}\n'
                    f'    actual:   {act}')
    allerrs = [str(e) for e in (res.get('errors') or [])] or ([head] if head else [])
    return (f'Public IO results ({res.get("n_ok", 0)}/{res.get("n_tot", len(examples))} '
            f'passed):\n' + ('\n'.join(rows) if rows else '<no examples>') +
            '\nAll errors (full text):\n' + ('\n'.join(allerrs) or '<none>'))


def hidden_score(code: str, calls, expects):
    """最終採点: 隠しテストを diag/runner.js で実行（ここでだけ tests_hidden を使う）。"""
    if not code or not calls:
        return None, 'no_code'
    case = {'id': 0, 'code': code, 'calls': calls, 'expects': expects}
    p = subprocess.run(['node', str(RUNNER)], input=json.dumps({'cases': [case]}),
                       capture_output=True, text=True, timeout=120,
                       encoding='utf-8', errors='replace')
    if p.returncode != 0:
        return None, 'runner_crash:' + (p.stderr or '')
    out = json.loads(p.stdout)[0]
    if out.get('ok'):
        return True, None
    err = out.get('error') or ''
    if out.get('fail'):
        return False, 'AssertionFail'
    for k in ('SyntaxError', 'ReferenceError', 'TypeError', 'RangeError'):
        if k in err:
            return False, k
    if re.search(r'time.?out', err or '', re.I):
        return False, 'Timeout'
    return False, 'Other'


# ---------------------------------------------------------------- prompts
def common_prompt(item) -> str:
    """全条件共通プロンプト（関数シグネチャ・期待関数名・説明コメント・公開例のみ）。"""
    raw = item['prompt_raw'].rstrip()
    return ('Complete the JavaScript function below. Output only the full function definition, '
            'no explanation.\n\n```js\n' + raw + '\n```\n')


def fix_prompt(base_prompt: str, prev_code: str, public_err: str) -> str:
    """C 用: 公開エラー情報**だけ**を返して修正させる（隠しテスト情報は入れない）。

    前回コード・エラーとも**全文**を渡す（旧 [:1200] / スライス撤廃）。
    """
    return (base_prompt +
            '\nYour previous attempt:\n```js\n' + _cap(prev_code or '', PREV_CODE_CAP) +
            '\n```\nIt failed:\n' + str(_cap(public_err or '', ERR_CAP)) +
            '\nFix it and output the complete corrected function definition only.')


# ---------------------------------------------------------------- conditions
def run_condition_A(prompt, item):
    r = llm(prompt, 0.0, SEED)
    code = postprocess(r['text'])
    return {'final_code': code, 'gens': 1, 'gen_sec': r['sec'], 'n_tok': r['n_tok'],
            'tps': r['tps'], 'candidates': [code],
            'finish_reason': r.get('finish_reason'),
            'continued_rounds': r.get('continued_rounds', 0),
            'repeat_loop_detected': r.get('repeat_loop_detected', False),
            'n_ctx_budget_clipped': r.get('n_ctx_budget_clipped', False),
            'truncated': r.get('truncated', False),
            'chunks': r.get('chunks') or []}


def run_condition_B(prompt, item, examples, cap=BUDGET_CAP):
    """N=5 / T=0.7 → 公開 IO 例で検証 → 出力値クラスタ多数決。"""
    cands, gen_sec, n_tok = [], 0.0, 0
    tps = []
    for i in range(N_B):
        r = llm(prompt, T_B, SEED + i)
        gen_sec += r['sec']; n_tok += r['n_tok']; tps.append(r['tps'])
        c = postprocess(r['text'])
        ev = node_eval_public_full(c, examples)
        cands.append({'code': c, 'n_ok': ev['n_ok'], 'n_tot': ev['n_tot'],
                      'pub_err': ev['error'], 'pub_errors': ev['errors'],
                      'pub_detail': ev['detail'], 'vkey': ev['vkey'],
                      'finish_reason': r.get('finish_reason'),
                      'continued_rounds': r.get('continued_rounds', 0),
                      'repeat_loop_detected': r.get('repeat_loop_detected', False),
                      'n_ctx_budget_clipped': r.get('n_ctx_budget_clipped', False),
                      'truncated': r.get('truncated', False),
                      'chunks': r.get('chunks') or []})
    # クラスタ: 公開例の出力値ベクトルで一致するものを束ねる（無ければエラー種別で束ねる）
    clusters = {}
    for cd in cands:
        key = cd['vkey'] if cd['vkey'] else 'NOIO:' + (cd['pub_err'] or 'ok')
        clusters.setdefault(key, []).append(cd)
    ranked = sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    if not ranked:                     # 候補が空の場合に IndexError にしない
        return {'final_code': '', 'gens': N_B, 'gen_sec': gen_sec, 'n_tok': n_tok,
                'tps': sum(tps) / max(1, len(tps)), 'candidates': [c['code'] for c in cands],
                'cluster_sizes': [], 'pub_ok': 0, 'pub_tot': 0, 'pub_err': None,
                'pub_errors': [], 'pub_detail': [], 'audit_warnings': ['no_candidates']}
    passing = [(k, v) for k, v in ranked if v[0]['n_tot'] > 0 and v[0]['n_ok'] == v[0]['n_tot']]
    chosen_pool = passing[0][1] if passing else ranked[0][1]
    chosen = chosen_pool[0]
    return {'final_code': chosen['code'], 'gens': N_B, 'gen_sec': gen_sec, 'n_tok': n_tok,
            'tps': sum(tps) / max(1, len(tps)), 'candidates': [c['code'] for c in cands],
            'cluster_sizes': [len(v) for _, v in ranked], 'pub_ok': chosen['n_ok'],
            'pub_tot': chosen['n_tot'], 'pub_err': chosen['pub_err'],
            'pub_errors': chosen['pub_errors'], 'pub_detail': chosen['pub_detail'],
            'candidates_meta': cands}


def run_condition_C(prompt, item, examples, cap=BUDGET_CAP):
    """B と同じ探索のあと、公開エラーがある場合だけ最大 2 回 FIX（総生成 ≤ cap）。

    ``mode='collect'``（研究・収集・既定）は early-stop せず全 FIX 試行を行い、
    全試行を記録する。``mode='prod'``（本番・評価シミュレーション）のみ通過で停止する。
    最終コードは「最初に通過した試行」を優先するため、collect でも結果は劣化しない。
    """
    b = run_condition_B(prompt, item, examples)
    total_gens = b['gens']; gen_sec = b['gen_sec']; n_tok = b['n_tok']
    tps = b['tps']
    code = b['final_code']
    # B 段の結果を再利用（追加の node 呼び出しはしない）。FIX 前のエラーを別変数で保持する。
    ev = {'n_ok': b.get('pub_ok', 0), 'n_tot': b.get('pub_tot', 0),
          'error': b.get('pub_err'), 'errors': b.get('pub_errors') or [],
          'detail': b.get('pub_detail') or []}
    b_err = public_detail(ev, examples)
    public_err = b_err
    attempts = []
    rounds = 0
    fixed = 0
    first_passing = None
    early_stopped = False
    while (ev['n_tot'] > 0 and ev['n_ok'] != ev['n_tot']
           and rounds < FIX_ROUNDS and total_gens < cap):
        fp = fix_prompt(prompt, code, public_err)
        temp = FIX_TEMPS[rounds] if rounds < len(FIX_TEMPS) else FIX_TEMPS[-1]
        r = llm(fp, temp, SEED + 100 + rounds)
        total_gens += 1; gen_sec += r['sec']; n_tok += r['n_tok']
        rounds += 1
        cand = postprocess(r['text'])
        nev = node_eval_public_full(cand, examples)
        attempts.append({'round': rounds, 'code': cand, 'n_ok': nev['n_ok'],
                         'n_tot': nev['n_tot'], 'error': nev['error'],
                         'errors': nev['errors'], 'detail': nev['detail'],
                         'error_passed_to_model': public_err,
                         'finish_reason': r.get('finish_reason'),
                         'continued_rounds': r.get('continued_rounds', 0),
                         'repeat_loop_detected': r.get('repeat_loop_detected', False),
                         'n_ctx_budget_clipped': r.get('n_ctx_budget_clipped', False),
                         'truncated': r.get('truncated', False),
                         'chunks': r.get('chunks') or [],
                         'temperature': temp, 'seed_used': SEED + 100 + rounds})
        if nev['n_tot'] == 0 or nev['n_ok'] == nev['n_tot']:
            if first_passing is None and (nev['n_tot'] == 0 or nev['n_ok'] == nev['n_tot']):
                first_passing = cand
            fixed += 1
        code = cand
        public_err = public_detail(nev, examples)
        ev = nev
        if CFG['mode'] == 'prod' and (nev['n_tot'] == 0 or nev['n_ok'] == nev['n_tot']):
            early_stopped = True
            break
    if first_passing is not None:
        code = first_passing          # collect でも「最初に通過した試行」を最終採用
    return {**b, 'final_code': code, 'gens': total_gens, 'gen_sec': gen_sec,
            'n_tok': n_tok, 'fix_rounds': rounds, 'fixed_by_loop': fixed,
            'pub_err': public_err, 'pub_err_before_fix': b_err,
            'fix_attempts': attempts,
            'fix_early_stopped': early_stopped,
            'fix_mode': CFG['mode'],
            'budget_exhausted': rounds >= FIX_ROUNDS}


def round_ok(code, examples):
    """True=公開例全通過 / False=未通過 / None=公開例なし。"""
    if not examples:
        return None
    ev = node_eval_public_full(code, examples)
    return ev['n_ok'] == ev['n_tot']


# ---------------------------------------------------------------- main
def load_sets():
    items = {json.loads(l)['task_id']: json.loads(l)
             for l in open(HV / 'items.jsonl', encoding='utf-8') if l.strip()}
    smoke = [json.loads(l) for l in open(HV / 'smoke20.jsonl', encoding='utf-8') if l.strip()]
    hidden = json.load(open(HV / 'tests_hidden_map.json', encoding='utf-8'))
    return items, smoke, hidden


def hidden_calls_for(item, hidden_map):
    """隠しテストから (calls, expects) を抽出（採点専用・judge_extract.js を読取専用で呼ぶ）。"""
    stub = f"function {item['fn_name']}(){{}}"
    inp = json.dumps({'code': stub, 'fn': item['fn_name'], 'tests': hidden_map[item['task_id']]},
                     ensure_ascii=False)
    p = subprocess.run(['node', str(JUDGE_EXTRACT)], input=inp, capture_output=True,
                       text=True, timeout=60, encoding='utf-8')
    d = json.loads(p.stdout)
    return d.get('calls', []), d.get('expects', [])


def eval_item(item, hidden_map, conditions=('A', 'B', 'C'), err_mode=None, task_flags=None):
    prompt = common_prompt(item)
    examples = parse_public_examples(item.get('io', ''))
    calls, expects = hidden_calls_for(item, hidden_map)
    mode = CFG['err_mode'] if err_mode is None else err_mode
    out = {'task_id': item['task_id'], 'fn': item['fn_name'],
           'n_public_examples': len(examples), 'n_hidden_asserts': len(calls),
           'err_mode': mode, 'task_flags': list(task_flags or []),
           'results': {}}
    if not examples:
        out.setdefault('audit_warnings', []).append(
            f'public_n_tot==0: {item["task_id"]} has no public IO examples (UNVERIFIED only)')
    for cond in conditions:
        t0 = time.time()
        if cond == 'A':
            r = run_condition_A(prompt, item)
        elif cond == 'B':
            r = run_condition_B(prompt, item, examples)
        else:
            r = run_condition_C(prompt, item, examples)
        ok, cls = hidden_score(r['final_code'], calls, expects)
        rec = {'pass': bool(ok), 'error_class': cls,
               'sec': round(time.time() - t0, 2),
               'gen_sec': round(r.get('gen_sec', 0), 2),
               'gens': r.get('gens'), 'n_tok': r.get('n_tok'),
               'tps': r.get('tps', 0),
               'final_code': r.get('final_code', ''),       # 旧 [:2000] 撤廃・全文
               'n_candidates': len(r.get('candidates') or []),
               'pub_err': (r.get('pub_err') or ''),          # 旧 [:200] 撤廃・全文
               'pub_errors': list(r.get('pub_errors') or []),
               'pub_detail': list(r.get('pub_detail') or []),
               'fix_rounds': r.get('fix_rounds'), 'fixed_by_loop': r.get('fixed_by_loop'),
               'cluster_sizes': r.get('cluster_sizes'),
               'finish_reason': r.get('finish_reason'),
               'continued_rounds': r.get('continued_rounds', 0),
               'repeat_loop_detected': r.get('repeat_loop_detected', False),
               'n_ctx_budget_clipped': (
                   bool(r.get('n_ctx_budget_clipped'))
                   or any(c.get('n_ctx_budget_clipped')
                          for c in (r.get('candidates_meta') or []))
                   or any(a.get('n_ctx_budget_clipped')
                          for a in (r.get('fix_attempts') or []))),
               'truncated': r.get('truncated', False),
               'chunks': list(r.get('chunks') or []),
               'public_all_results': (mode == 'all'),
               'err_mode': mode}
        if cond == 'C':
            rec['pub_err_before_fix'] = (r.get('pub_err_before_fix') or '')
            rec['fix_attempts'] = list(r.get('fix_attempts') or [])
            rec['fix_early_stopped'] = r.get('fix_early_stopped', False)
            rec['fix_mode'] = r.get('fix_mode', RUN_MODE)
            rec['budget_exhausted'] = r.get('budget_exhausted', False)
        out['results'][cond] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', default='smoke5', choices=['smoke5', 'full20'])
    ap.add_argument('--out', default=None,
                    help='出力 JSONL。既存 results/*.jsonl は上書きしない（既定は新規名）')
    ap.add_argument('--only', default=None, help='task_id をカンマ区切りで指定')
    ap.add_argument('--max-tokens', default=str(MAX_TOKENS),
                    help=' / '.join(str(x) for x in MAX_TOKENS_CHOICES))
    ap.add_argument('--allow-legacy-cap', action='store_true',
                    help='旧 max_tokens=180 を明示許可（単一因子 A/B 用・既定は拒否）')
    ap.add_argument('--total-max-tokens', type=int, default=TOTAL_MAX_TOKENS)
    ap.add_argument('--max-continuation-rounds', type=int, default=MAX_CONTINUATION_ROUNDS)
    ap.add_argument('--min-n-ctx', type=int, default=MIN_N_CTX)
    ap.add_argument('--n-ctx-fail-fast', action='store_true')
    ap.add_argument('--timeout', type=float, default=GEN_TIMEOUT)
    ap.add_argument('--err-mode', choices=('all', 'first'), default=ERR_MODE)
    ap.add_argument('--comment-policy', choices=('default', 'no_comments'),
                    default=COMMENT_POLICY)
    ap.add_argument('--mode', choices=('collect', 'prod'), default=RUN_MODE,
                    help='collect=研究・収集（全 FIX 試行） / prod=early-stop 可')
    a = ap.parse_args()

    mt = parse_max_tokens(a.max_tokens, allow_legacy=a.allow_legacy_cap)
    legacy_override = bool(a.allow_legacy_cap and mt == LEGACY_MAX_TOKENS)
    if legacy_override:
        log(f'WARN: legacy max_tokens={LEGACY_MAX_TOKENS} enabled by --allow-legacy-cap '
            f'(single-factor A/B only; recorded as legacy_cap_override=True in .meta.json)')
    if not (2048 <= a.total_max_tokens <= 4096):
        raise SystemExit('FATAL: --total-max-tokens must be within 2048..4096')
    if a.timeout < 120:
        log(f'WARN: --timeout {a.timeout} < 120s; long generations may be cut')

    CFG.update({'max_tokens': mt, 'total_max_tokens': a.total_max_tokens,
                'max_continuation_rounds': a.max_continuation_rounds,
                'timeout_s': a.timeout, 'min_n_ctx': a.min_n_ctx,
                'n_ctx_fail_fast': bool(a.n_ctx_fail_fast),
                'err_mode': a.err_mode, 'mode': a.mode,
                'comment_policy': a.comment_policy, 'audit_warnings': []})
    if legacy_override:                        # 既定ランの config_hash は不変のまま刻印
        CFG['legacy_cap_override'] = True

    n_ctx = check_n_ctx(min_n_ctx=a.min_n_ctx, fail_fast=a.n_ctx_fail_fast)
    log(f'n_ctx={n_ctx} (required >= {a.min_n_ctx}) max_tokens={mt} '
        f'err_mode={a.err_mode} mode={a.mode} comment_policy={a.comment_policy} '
        f'timeout={a.timeout}')
    for w in CFG['audit_warnings']:
        log('WARN', w)

    items, smoke, hidden = load_sets()
    if a.only:
        wanted = [w for w in a.only.split(',') if w]
    elif a.which == 'smoke5':
        wanted = [smoke[i]['task_id'] for i in (0, 3, 8, 14, 19)]
    else:
        wanted = [s['task_id'] for s in smoke]
    # 既存 results/*.jsonl と重複しない新規名（既定）
    outp = HERE / 'results' / (a.out or f'{a.which}_mt{mt}_{a.mode}_rerun20261228.jsonl')
    if outp.exists():
        log(f'WARN: {outp} already exists; appending (existing rows are kept, never rewritten)')

    cfg_hash = hashlib.sha256(
        json.dumps({k: CFG[k] for k in sorted(CFG) if k != 'audit_warnings'},
                   sort_keys=True, ensure_ascii=False,
                   separators=(',', ':')).encode('utf-8')).hexdigest()[:12]
    resolved = {k: CFG[k] for k in sorted(CFG) if k != 'audit_warnings'}
    resolved.update({'config_hash': cfg_hash, 'model_tag': MODEL_TAG, 'base_url': BASE_URL,
                     'seed': SEED, 'n_b': N_B, 't_b': T_B, 'fix_rounds': FIX_ROUNDS,
                     'fix_temps': list(FIX_TEMPS), 'budget_cap': BUDGET_CAP,
                     'comment_policy': a.comment_policy,
                     'started': time.strftime('%Y-%m-%d %H:%M')})
    outp.parent.mkdir(parents=True, exist_ok=True)
    (outp.parent / (outp.stem + '.meta.json')).write_text(
        json.dumps(resolved, ensure_ascii=False, indent=1), encoding='utf-8')

    audit = list(CFG['audit_warnings'])
    with open(outp, 'a', encoding='utf-8') as f:
        for k, tid in enumerate(wanted):
            item = items[tid]
            try:
                rec = eval_item(item, hidden, err_mode=a.err_mode)
                rec['difficulty'] = next(s['difficulty'] for s in smoke
                                         if s['task_id'] == tid)
                rec['k'] = k
                rec['config_hash'] = cfg_hash
                rec['n_ctx'] = n_ctx
                rec['max_tokens'] = mt
            except Exception as e:
                rec = {'task_id': tid, 'error': repr(e),
                       'error_traceback': traceback.format_exc(),
                       'config_hash': cfg_hash, 'max_tokens': mt, 'n_ctx': n_ctx,
                       'audit_warnings': ['exception_during_item: ' + repr(e)]}
                log('ERR', tid, repr(e))
                audit.append(f'{tid}: {e!r}')
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
            if 'results' in rec:
                cl = {c: ('PASS' if rec['results'][c]['pass']
                          else (rec['results'][c]['error_class'] or 'FAIL'))
                      for c in rec['results']}
                log(f"[{k + 1}/{len(wanted)}] {tid:40s} {cl}")
    if audit:
        (outp.parent / (outp.stem + '.audit.json')).write_text(
            json.dumps({'config_hash': cfg_hash, 'audit_warnings': audit},
                       ensure_ascii=False, indent=1), encoding='utf-8')
        log(f'audit_warnings={len(audit)} -> {outp.stem}.audit.json')
    log('done ->', outp)


if __name__ == '__main__':
    main()
