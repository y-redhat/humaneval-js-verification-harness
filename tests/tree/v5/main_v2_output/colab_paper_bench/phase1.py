"""Phase 1（推論・公開検証のみ / 隠しテストは一切読まない）

- 入力: items_full161.jsonl（公開情報のみ）。tests_hidden_* はコマンドラインにも出てこない。
- 各問 8 スロット: slot0 = T0.0（greedy anchor）, slot1..7 = T0.7（i.i.d.）
- 抽出 → 公開 IO 例（docstring 由来）で検証 → 値クラスタキーを記録
- FIX_LOOP（条件 C）: B1（slots 0..4）の採用コードが公開検証未通過のときだけ、
  公開エラー情報を返して最大 2 回修正（r1=0.0, r2=0.3, 総予算 5+2=7）
- 1 問ごとに JSONL flush、`--resume` で再開可能

2026-12-28 改修（Section 1 / 2 / 4）
  - MAX_TOKENS 180 → 1024（512/768/1024/none 切替）、finish_reason=length の自動継続生成。
  - n_ctx >= 4096 を起動時検査し .meta.json（＝resolved_config 相当）に記録。
  - 切り捨ての全面撤廃: raw/code 全文、公開エラー全文、FIX の前回コード全文。
  - err_mode=all|first（既定 all）で全公開 IO（入力・期待値・実出力・例外全文）をモデルへ渡す。
  - 閉じ ``` 欠落でもコード本体を抽出し code_fence_closed を記録。
  - 問題フラグ（no_pub_io / pub_io_bug / ext_dep_or_spec）を読込時付与（items_full161.jsonl は不改変）。
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, subprocess, sys, time, traceback, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ------------------------------------------------------- トークン / 継続生成（Section 1）
# 旧: MAX_TOKENS = 180 のまま finish_reason=length で切れていた（3B で 92/1288 = 7.14%・24/161 問）。
# 既定を 1024 に置換し、512 / 768 / 1024 / None（サーバ既定）で切替可能にする。
MAX_TOKENS_CHOICES = (512, 768, 1024, None)
LEGACY_MAX_TOKENS = 180                # 旧切り捨て cap（--allow-legacy-cap 明示時のみ許可）
MAX_TOKENS = 1024                    # 既定（旧 180 を置換）
TOTAL_MAX_TOKENS = 2048              # 継続生成の安全上限（2048〜4096 で設定可）
MAX_CONTINUATION_ROUNDS = 3          # finish_reason=length 時の最大継続回数
MIN_N_CTX = 4096                     # 最悪入力 ~953tok + 出力 1024tok → n_ctx >= 4096 必須
N_CTX_FAIL_FAST = False              # True = n_ctx 不足で即停止 / False = 警告のみ（audit_warnings）
GEN_TIMEOUT = 180                    # HTTP タイムアウト（>= 120s を確保）
ERR_MODE = 'all'                     # 'all' | 'first'（FIX へ渡す公開エラーの粒度・既定 all）
COMMENT_POLICY = 'default'           # 'default' | 'no_comments'（max_tokens 緩和と**独立**）
# no_comments の適用方法は**プロンプト側の指示**（生成後のコメント除去 = 破壊なのでしない）。
# 生出力は保存どおり、comment_lines で効果を観測する。
COMMENT_INSTRUCTION = (' Do not include any comments (// or /* */) in the output code.')
FIX_TEMPS = (0.0, 0.3)               # FIX r1/r2 の温度（配列で柔軟に変更可）
FIX_MAX_ROUNDS = 2                   # 旧 fix_max_retries=2 の明示化（上限到達でも候補・ログは非破棄）
RAW_CAP = None                       # None = raw/code 全文保存（旧 [:6000] 撤廃）
PUB_ERROR_CAP = None                 # None = 公開エラー全文を渡す（旧 [:200]/[:300] 撤廃）
PREV_CODE_CAP = None                 # None = 前回コード全文を渡す（旧 [:1200] 撤廃）
LOGPROBS = True                      # OpenAI互換 logprobs を要求（--no-logprobs で無効）
TOP_LOGPROBS = 2                     # top_logprobs の数（top1 margin 用・2 で十分）
REPEAT_MIN_RUN = 24                  # 同一フレーズ反復検出の最小単位（文字）
REPEAT_MIN_TIMES = 3                 # これだけ繰り返したら「明確な反復」とみなす
SLOT_N = 8                           # 研究/収集モードは slots 0..7 を全本保持
B1_SLOTS = (0, 1, 2, 3, 4)           # 条件 B1 の採用母集団（FIX の入力元）
CONTINUE_NUDGE = ('Continue exactly where you stopped. Do not repeat any text you have '
                  'already written. Output only the remaining code.')
# n_ctx × total_max_tokens の予算矛盾対策: 継続リクエストの残り予算を
#   min(max_tokens, total_max_tokens - used, n_ctx - prompt - used - N_CTX_MARGIN)
# で動的クリップする。MARGIN はチャットテンプレート＋nudge＋応答ラッパの予備。
N_CTX_MARGIN = 256

SAMPLER = {'top_k': 40, 'top_p': 0.95, 'min_p': 0.05, 'repeat_penalty': 1.0,
           'max_tokens': MAX_TOKENS}


# ------------------------------------------------------- 問題フラグ（Section 2）
# items_full161.jsonl は**直接編集しない**（凍結・SHA-256 管理）。フラグは読込時付与、
# または別サイドカー items_full161.flags.json に出力する。
# n=161 → 157（pub_io_bug 4 問を除外）→ 152（ext_dep_or_spec 5 問を除外）→ 149（no_pub_io 3 問を除外）
TASK_FLAG_GROUPS = {
    'no_pub_io': ['HumanEval_41_car_race_collision', 'HumanEval_83_starts_one_ends',
                  'HumanEval_160_do_algebra'],
    'pub_io_bug': ['HumanEval_47_median', 'HumanEval_116_sort_array',
                   'HumanEval_133_sum_squares', 'HumanEval_142_sum_squares'],
    'ext_dep_or_spec': ['HumanEval_103_rounded_avg', 'HumanEval_128_prod_signs',
                        'HumanEval_148_bf', 'HumanEval_149_sorted_list_sum',
                        'HumanEval_162_string_to_md5'],
}


def load_task_flags(path=None):
    """問題フラグを読む。サイドカーがあればそれを優先し、無ければインライン表から付与する。"""
    p = Path(path) if path else (HERE / 'items_full161.flags.json')
    if p.exists():
        try:
            doc = json.loads(p.read_text(encoding='utf-8'))
            return {k: list(v) for k, v in (doc.get('flags') or {}).items()}
        except Exception:
            pass
    inv = {}
    for flag, tids in TASK_FLAG_GROUPS.items():
        for t in tids:
            inv.setdefault(t, []).append(flag)
    return inv


def flags_for(tid, flag_map):
    return list(flag_map.get(tid) or [])


PROMPT_TEMPLATE = ('Complete the JavaScript function below. Output only the full function '
                   'definition, no explanation.\n\n```js\n{raw}\n```\n')


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def derive_seed_sha(seed: int, item_id: str, stage: int, slot: int, depth: int = 0) -> int:
    """決定シード SHA-256(seed | item_id | stage | slot | depth)。"""
    h = hashlib.sha256(f'{seed}|{item_id}|{stage}|{slot}|{depth}'.encode('utf-8')).hexdigest()
    return int(h[:8], 16) % (2 ** 31 - 1)


def _p10(vals):
    """10 パーセンタイル（線形補間・有限値のみ入力）。"""
    if not vals:
        return None
    a = sorted(vals)
    k = 0.10 * (len(a) - 1)
    f = int(k)
    c = min(f + 1, len(a) - 1)
    return round(a[f] + (a[c] - a[f]) * (k - f), 6)


# ------------------------------------------------------- 抽出（切り捨てなし）
_FENCE_OPEN = '```'
_FUNC_RE = re.compile(r'(?:async\s+)?function\s+\w+\s*\(')
# 注: 表示層が <thinking>…</thinking> を HTML として消すため、素のツール表示では .*? に見える。
# 実バイトは '<thinking>.*?</thinking>'（バックアップの hex で確認済み）。
# <thinking>…</thinking> と  thinking… の両対応（後方参照で異種タグの誤マッチを防ぐ）。
# 閉じタグ欠落時はマッチしない＝本文は消さない（thought_unclosed として別記録）。
_THOUGHT_RE = re.compile(r'<(thinking|think)>.*?</\1>', re.S)
_THOUGHT_OPEN_RE = re.compile(r'<(thinking|think)>')


def count_comment_lines(code: str) -> int:
    """生成コード中のコメント行数（comment_policy の観測用・削除はしない）。"""
    n = 0
    for ln in (code or '').splitlines():
        s = ln.strip()
        if s.startswith('//') or s.startswith('/*') or s.startswith('*') or s.endswith('*/'):
            n += 1
    return n


def extract_code(text: str):
    """思考除去 → コードブロック抽出 → 最初の function 以降。**コード本体は切り捨てない**。

    閉じ ``` が欠落していても、開いたフェンスの内側（＝EOF まで）をすべてコードとして保持する。
    戻り値 ``(code, meta)``:
      - ``code_fence_closed``: フェンスを1つも使わなかった場合か、すべて閉じた場合 True。
        開いたまま EOF に達した場合のみ False（Section 1・Section 5 の観測項目）。
      - ``fence_used`` / ``fence_lang`` / ``comment_lines`` / ``thought_removed``
      - ``truncated``: 本実装では常に False（暗黙の切り捨てを行わない）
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
            fence_closed = False          # 閉じタグ欠落 → それでも内側は全量保持
        t = body.strip()
    m2 = _FUNC_RE.search(t)
    if m2 and m2.start() > 0:
        t = t[m2.start():]
    code = t.strip()
    return code, {
        'code_fence_closed': bool(fence_closed),
        'fence_used': bool(fence_used),
        'fence_lang': lang,
        'comment_lines': count_comment_lines(code),
        'thought_removed': bool(n_thought),
        'thought_unclosed': bool(thought_unclosed),
        'thought_chars': int(thought_chars),
        'truncated': False,
    }


def postprocess(text: str) -> str:
    """後方互換の薄いラッパー（コード文字列だけ欲しい既存呼び出し用）。"""
    return extract_code(text)[0]


def detect_repeat_loop(text: str, min_run: int = REPEAT_MIN_RUN,
                       min_times: int = REPEAT_MIN_TIMES) -> bool:
    """**明確な**同一フレーズ反復のときだけ True。

    末尾が長さ 8..min_run の単位で min_times 回繰り返されている場合のみ検出する。
    部分一致・曖昧な場合 False（誤検出による生出力の喪失を避ける）。
    """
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
    """cap が None なら全文、設定時のみ切り詰め（暗黙キャップは使わない）。"""
    if cap is None:
        return s
    return s[:cap]


# ------------------------------------------------------- LLM（継続生成・n_ctx 検査）
class LLM:
    def __init__(self, port: int, tag: str, max_tokens=MAX_TOKENS,
                 total_max_tokens=TOTAL_MAX_TOKENS,
                 max_continuation_rounds=MAX_CONTINUATION_ROUNDS,
                 timeout_s=GEN_TIMEOUT, min_n_ctx=MIN_N_CTX,
                 n_ctx_fail_fast=N_CTX_FAIL_FAST,
                 comment_policy=COMMENT_POLICY,
                 logprobs=LOGPROBS, top_logprobs=TOP_LOGPROBS):
        self.port = int(port)
        self.tag = tag
        self.url = f'http://127.0.0.1:{self.port}/v1/chat/completions'
        self.max_tokens = max_tokens
        self.total_max_tokens = int(total_max_tokens)
        self.max_continuation_rounds = int(max_continuation_rounds)
        self.timeout_s = float(timeout_s)
        self.min_n_ctx = int(min_n_ctx)
        self.n_ctx_fail_fast = bool(n_ctx_fail_fast)
        self.comment_policy = comment_policy
        self.logprobs = bool(logprobs)
        self.top_logprobs = int(top_logprobs)
        self.n_ctx = None
        self.audit_warnings = []

    # -- n_ctx 起動時検査（Section 1） --------------------------------
    @staticmethod
    def _find_n_ctx(doc):
        if isinstance(doc, dict):
            if isinstance(doc.get('n_ctx'), int):
                return doc['n_ctx']
            for v in doc.values():
                got = LLM._find_n_ctx(v)
                if got is not None:
                    return got
        elif isinstance(doc, list):
            for v in doc:
                got = LLM._find_n_ctx(v)
                if got is not None:
                    return got
        return None

    def check_n_ctx(self):
        """llama-server `/props`（なければ `/v1/models`）から n_ctx を取得し検査する。

        取得できない場合は黙殺せず ``n_ctx_unavailable`` を audit_warnings に残す。
        """
        last = None
        for path in ('props', 'v1/models'):
            try:
                req = urllib.request.Request(f'http://127.0.0.1:{self.port}/{path}')
                with urllib.request.urlopen(req, timeout=15) as r:
                    doc = json.loads(r.read().decode('utf-8'))
                self.n_ctx = self._find_n_ctx(doc)
                if self.n_ctx is not None:
                    break
            except Exception as e:                     # 取得失敗は警告に回す（黙殺しない）
                last = f'{type(e).__name__}: {e}'
        if self.n_ctx is None:
            self.audit_warnings.append(
                'n_ctx_unavailable: could not read n_ctx from server '
                f'(/props, /v1/models); last_error={last}')
            return None
        if self.n_ctx < self.min_n_ctx:
            msg = (f'n_ctx_insufficient: server n_ctx={self.n_ctx} < required '
                   f'{self.min_n_ctx} (worst-case input ~953tok + output '
                   f'{self.max_tokens}tok); raise -n-ctx / restart server')
            if self.n_ctx_fail_fast:
                raise SystemExit('FATAL: ' + msg)
            self.audit_warnings.append(msg)
        return self.n_ctx

    # -- 1 発（＋ finish_reason=length なら自動継続） --------------------
    def chat(self, prompt: str, temperature: float, seed: int, max_tokens=None):
        """1 スロット分の生成。finish_reason=length なら安全上限まで自動継続する。

        戻り値には全 chunk（raw / prompt_tokens / completion_tokens / finish_reason）、
        最終結合 raw、continued_rounds、repeat_loop_detected を必ず含める。
        生出力は削らずすべて保存する。
        """
        per_round = self.max_tokens if max_tokens is None else int(max_tokens)
        # comment_policy を初回メッセージに適用（max_tokens と独立・出力の破壊はしない）
        first_prompt = (prompt + COMMENT_INSTRUCTION
                        if self.comment_policy == 'no_comments' else prompt)
        messages = [{'role': 'user', 'content': first_prompt}]
        chunks = []
        full = ''
        prompt_tokens_first = 0
        prompt_tokens_total = 0
        completion_total = 0
        elapsed_total = 0.0
        finish = None
        rounds = 0
        repeat = False
        seed_echo = False
        tps = 0.0

        clipped = False
        stop_reason = None
        lp_all, lp_tokens, lp_margins = [], [], []
        lp_invalid = 0
        lp_source = None
        while True:
            mt = per_round
            if self.total_max_tokens is not None:
                remain = self.total_max_tokens - completion_total
                if remain <= 0:
                    stop_reason = 'total_max_tokens'
                    break
                mt = min(mt, remain)
            # n_ctx 予算の動的クリップ（round>0 のみ。round0 は check_n_ctx が担保）:
            #   残り = n_ctx - 原prompt - 生成済み - テンプレ/nudge予備
            if rounds > 0 and self.n_ctx is not None:
                room = (self.n_ctx - prompt_tokens_first
                        - completion_total - N_CTX_MARGIN)
                if room < mt:
                    clipped = True
                    if room <= 0:
                        self.audit_warnings.append(
                            f'n_ctx_budget_exhausted: round={rounds} '
                            f'n_ctx={self.n_ctx} prompt={prompt_tokens_first} '
                            f'used={completion_total} margin={N_CTX_MARGIN}')
                        stop_reason = 'n_ctx_budget'
                        break
                    self.audit_warnings.append(
                        f'n_ctx_budget_clipped: round={rounds} mt {mt}->{room} '
                        f'(n_ctx={self.n_ctx} prompt={prompt_tokens_first} '
                        f'used={completion_total} margin={N_CTX_MARGIN})')
                    mt = room
            payload = {'model': self.tag, 'messages': messages,
                       'temperature': float(temperature), 'seed': int(seed),
                       **({'logprobs': True, 'top_logprobs': self.top_logprobs}
                          if self.logprobs else {}),
                       'max_tokens': int(mt)}
            req = urllib.request.Request(self.url, data=json.dumps(payload).encode('utf-8'),
                                         headers={'Content-Type': 'application/json'})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                doc = json.loads(r.read().decode('utf-8'))
            el = time.time() - t0
            elapsed_total += el
            ch = (doc.get('choices') or [{}])[0]
            # ---- logprobs（OpenAI 互換 content 配列）----
            lpd = ch.get('logprobs')
            lp_content = (lpd.get('content') if isinstance(lpd, dict) else None) or []
            if lp_content and lp_source is None:
                lp_source = 'openai_chat_logprobs'
            for _it in lp_content:
                if not isinstance(_it, dict):
                    lp_invalid += 1; lp_all.append(None); lp_tokens.append(''); lp_margins.append(None)
                    continue
                _v = _it.get('logprob')
                try:
                    _fv = float(_v)
                except Exception:
                    _fv = None
                if _fv is None or not math.isfinite(_fv):
                    lp_invalid += 1; _fv = None
                lp_all.append(_fv)
                _tk = _it.get('token')
                lp_tokens.append(_tk if isinstance(_tk, str) else '')
                _tl = _it.get('top_logprobs') or []
                try:
                    if isinstance(_tl, list) and len(_tl) >= 2:
                        _m = float(_tl[0].get('logprob')) - float(_tl[1].get('logprob'))
                        lp_margins.append(_m if math.isfinite(_m) else None)
                    else:
                        lp_margins.append(None)
                except Exception:
                    lp_margins.append(None)
            text = ((ch.get('message') or {}).get('content') or '')
            usage = doc.get('usage') or {}
            tim = doc.get('timings') or {}
            ptok = int(usage.get('prompt_tokens') or 0)
            ctok = int(usage.get('completion_tokens') or 0)
            finish = ch.get('finish_reason')
            seed_echo = bool(doc.get('seed') is not None
                             and int(doc.get('seed')) == int(seed))
            if not tps:
                tps = round(float(tim.get('predicted_per_second') or 0), 2)
            if rounds == 0:
                prompt_tokens_first = ptok
            prompt_tokens_total += ptok
            completion_total += ctok
            chunks.append({'round': rounds, 'raw': text, 'prompt_tokens': ptok,
                           'completion_tokens': ctok, 'finish_reason': finish,
                           'elapsed_s': round(el, 3),
                           'max_tokens_sent': int(mt)})
            full += text

            if finish != 'length':
                stop_reason = 'api_' + str(finish)
                break
            # 明確な同一フレーズ反復のみ停止（生出力は削らず全保存）
            if detect_repeat_loop(full):
                repeat = True
                stop_reason = 'repeat_loop'
                break
            if rounds >= self.max_continuation_rounds:
                stop_reason = 'max_rounds'
                break
            if self.total_max_tokens is not None and completion_total >= self.total_max_tokens:
                stop_reason = 'total_max_tokens'
                break
            rounds += 1
            messages = messages + [{'role': 'assistant', 'content': full},
                                   {'role': 'user', 'content': CONTINUE_NUDGE}]

        # ---- logprobs 統計（全 chunk 連結後に再計算・chunk 平均の平均は使わない）----
        finite = [v for v in lp_all if v is not None]
        _mg = [m for m in lp_margins if m is not None]
        lp_stats = {
            'first_lp': (lp_all[0] if lp_all else None),
            'mean_lp': (round(sum(finite) / len(finite), 6) if finite else None),
            'min_lp': (min(finite) if finite else None),
            'sum_lp': (round(sum(finite), 6) if finite else None),
            'p10_lp': _p10(finite),
            'n_lp_tokens': len(lp_all),
            'lp_source': lp_source,
            'lp_invalid_count': int(lp_invalid),
            'mean_top1_margin': (round(sum(_mg) / len(_mg), 6) if _mg else None),
            'min_top1_margin': (min(_mg) if _mg else None),
            'selected_lps': lp_all,
            'top2_margins': lp_margins,
            'lp_text_matches_raw': (''.join(lp_tokens) == full) if lp_tokens else None,
        }
        # コード本体（フェンス/説明文を除く）の logprob 統計
        code_mean_lp = code_min_lp = None
        if lp_all and lp_tokens:
            _joined = ''; _spans = []
            for _tk in lp_tokens:
                _st = len(_joined); _joined += _tk; _spans.append((_st, len(_joined)))
            _mf = _FUNC_RE.search(full)
            if _mf:
                _cs = _mf.start(); _ce = len(full)
                _k = full.find('```', _cs)
                if _k >= 0: _ce = _k
                _cl = [lp_all[i] for i, (_b, _e) in enumerate(_spans)
                       if _e > _cs and _b < _ce and lp_all[i] is not None]
                if _cl:
                    code_mean_lp = round(sum(_cl) / len(_cl), 6); code_min_lp = min(_cl)
        lp_stats['code_mean_lp'] = code_mean_lp
        lp_stats['code_min_lp'] = code_min_lp

        if self.logprobs and lp_source is None:
            self.audit_warnings.append('logprobs_missing: requested but no choices[*].logprobs.content returned')

        truncated = (finish == 'length')
        if truncated and not repeat and completion_total >= (self.total_max_tokens or 0):
            self.audit_warnings.append(
                f'total_max_tokens_exhausted: task round={rounds} '
                f'completion_total={completion_total} cap={self.total_max_tokens}')

        return {'raw': full, 'chunks': chunks, 'finish_reason': finish,
                'first_finish_reason': (chunks[0]['finish_reason'] if chunks else None),
                'chunk_finish_reasons': [c['finish_reason'] for c in chunks],
                'stop_reason': stop_reason, **lp_stats,
                'prompt_tokens': prompt_tokens_first,
                'prompt_tokens_total': prompt_tokens_total,
                'completion_tokens': completion_total,
                'elapsed_s': round(elapsed_total, 3),
                'tps': tps, 'seed_echo': seed_echo,
                'nondeterministic': (not seed_echo),
                'continued_rounds': rounds,
                'repeat_loop_detected': repeat,
                'n_ctx_budget_clipped': clipped,
                'truncated': truncated}


# ------------------------------------------------------- 公開 IO 検証
def pub_verify(candidates, examples):
    """公開 IO 例だけで候補を検証（pubverify.js・読取専用）。

    注意: pubverify.js は **最初のエラー1件**（firstErr）しか返さない（read-only 制約により
    改変不可）。ただし ``values`` は全例の実出力を含むため、err_mode='all' では
    examples + values から全公開 IO（入力・期待値・実出力）を復元できる。
    """
    if not candidates:
        return []
    ps = subprocess.run(['node', str(HERE / 'pubverify.js')],
                        input=json.dumps({'examples': examples, 'candidates': candidates},
                                         ensure_ascii=False),
                        capture_output=True, text=True, timeout=300, encoding='utf-8')
    if ps.returncode != 0:
        return [{'id': c['id'], 'n_ok': 0, 'n_tot': len(examples), 'error': 'pubverify_crash',
                 'error_type': 'Crash', 'values': [], 'compiled': False}
                for c in candidates]
    return json.loads(ps.stdout)


def values_key(values):
    return hashlib.md5(json.dumps(values).encode('utf-8')).hexdigest()[:10]


def public_detail(err_mode, vr, examples, n_public, cap=PUB_ERROR_CAP):
    """FIX へ渡す公開エラー情報の組み立て（切り捨てなし）。

    - err_mode='all'（既定）: 全例の入力・期待値・実出力 ＋ 最初のエラー全文。
    - err_mode='first'      : 最初のエラー全文のみ（文字数スライスなし）。
    """
    if n_public == 0:
        return ''
    vals = vr.get('values') or []
    err = str(vr.get('error') or '')
    et = str(vr.get('error_type') or '')
    # error が既に型名で始まる場合（例: 'ReferenceError: ...'）は二重プレフィックスにしない
    head = (f'{et}: {err}' if (et and err and not err.startswith(et + ': '))
            else (err or et))
    if cap is not None:
        head = head[:cap]
    if err_mode == 'first':
        return head
    rows = []
    for i, pair in enumerate(examples):
        call, exp = (pair + ['', ''])[:2] if isinstance(pair, (list, tuple)) else ('', '')
        act = vals[i] if i < len(vals) else '<missing>'
        rows.append(f'[{i + 1}] input:    {call}\n'
                    f'    expected: {exp}\n'
                    f'    actual:   {act}')
    n_ok = vr.get('n_ok', 0)
    n_tot = vr.get('n_tot', n_public)
    body = '\n'.join(rows) if rows else '<no examples>'
    tail = f'First error (full text):\n{head or "<none>"}'
    # 2件目以降のエラー本文（pubverify.js が errors 配列を返す場合のみ取得・未パッチでも不変）
    errs = vr.get('errors') or []
    other = [e for e in errs[1:] if isinstance(e, dict)]
    if other:
        lines = [f'[{int(e.get("index", 0)) + 1}] {e.get("type", "")}: {e.get("message", "")}'
                 for e in other]
        tail += '\nOther errors (full text):\n' + '\n'.join(lines)
    return (f'Public IO results ({n_ok}/{n_tot} passed):\n{body}\n{tail}')


def make_candidate(slot_id, meta, raw):
    """候補レコード。raw/code は**全文保存**（旧 [:6000] 撤廃）。"""
    code, cmeta = extract_code(raw)
    parse_ok = bool(re.match(r'(async\s+)?function\s', code or ''))
    rec = dict(slot=slot_id, is_anchor=meta.get('is_anchor', False),
               temperature=meta['temperature'], seed_used=meta['seed_used'],
               raw=_cap(raw, RAW_CAP), code=_cap(code, RAW_CAP), parse_ok=parse_ok,
               finish_reason=meta['finish_reason'],
               prompt_tokens=meta['prompt_tokens'], completion_tokens=meta['completion_tokens'],
               elapsed_s=meta['elapsed_s'], tps=meta['tps'], seed_echo=meta['seed_echo'],
               continued_rounds=meta.get('continued_rounds', 0),
               repeat_loop_detected=meta.get('repeat_loop_detected', False),
               n_ctx_budget_clipped=meta.get('n_ctx_budget_clipped', False),
               truncated=meta.get('truncated', False),
               nondeterministic=meta.get('nondeterministic', False),
               chunks=meta.get('chunks') or [],
               prompt_tokens_total=meta.get('prompt_tokens_total', meta['prompt_tokens']))
    rec.update(cmeta)            # code_fence_closed / fence_used / comment_lines / thought_* / truncated
    rec['truncated'] = bool(meta.get('truncated', False)) or bool(rec.get('truncated'))
    # --- 2026-12-28 追加: チャンク別 finish_reason / 停止理由 / logprobs 統計 ---
    for _k in ('first_finish_reason', 'chunk_finish_reasons', 'stop_reason',
               'first_lp', 'mean_lp', 'min_lp', 'sum_lp', 'p10_lp', 'n_lp_tokens',
               'lp_source', 'lp_invalid_count', 'mean_top1_margin', 'min_top1_margin',
               'selected_lps', 'top2_margins', 'lp_text_matches_raw',
               'code_mean_lp', 'code_min_lp'):
        rec[_k] = meta.get(_k)
    return rec


def attach_public(rec, vr, n_public, err_mode=ERR_MODE):
    """pubverify.js の結果を候補レコードに付与（隠しテストには一切触れない）。"""
    if n_public == 0:
        rec['public_verdict'] = 'unverified'
        rec['public_n_ok'] = 0
        rec['public_n_tot'] = 0
        rec['public_error'] = None
        rec['public_error_type'] = None
        rec['public_values_key'] = None
        rec['public_values'] = []
        rec['public_all_results'] = True
        rec['compiled'] = bool(vr.get('compiled'))
        return rec
    rec['public_n_ok'] = int(vr.get('n_ok', 0))
    rec['public_n_tot'] = int(vr.get('n_tot', n_public))
    rec['public_error'] = (str(vr.get('error') or '') or None)   # 旧 [:200] 撤廃・全文
    rec['public_error_type'] = vr.get('error_type')
    rec['public_values'] = vr.get('values') or []                # 全例の実出力
    rec['public_values_key'] = values_key(rec['public_values'])
    rec['public_all_results'] = (err_mode == 'all')
    rec['compiled'] = bool(vr.get('compiled', True))
    ok = rec['compiled'] and rec['public_n_ok'] == rec['public_n_tot']
    rec['public_verdict'] = 'pass' if ok else 'fail'
    return rec


def _vr_from_record(rec):
    """FIX 経路: スロットレコード（public_* キー）→ public_detail() が読む verify 形状へ。

    旧版は rec['public_error'] を直接渡していたが、public_detail 化に伴い
    形状（values / error / n_ok / n_tot）が異なるためここで正規化する
    （2026-12-28 スモークで検出: actual=<missing> / First error=<none> の回帰）。
    """
    return {'n_ok': rec.get('public_n_ok', 0),
            'n_tot': rec.get('public_n_tot', 0),
            'values': rec.get('public_values') or [],
            'error': rec.get('public_error'),
            'error_type': rec.get('public_error_type')}


def select_b(cands, n_public):
    """条件 B の選択（パイロットと同一ロジック）: 公開 IO 全通過クラスタ優先 → 多数決クラスタ優先。"""
    pools = {}
    for c in cands:
        key = (c['public_values_key'] if c['public_values_key']
               else 'NOIO:' + (c['public_error_type'] or 'ok'))
        pools.setdefault(key, []).append(c)
    ranked = sorted(pools.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    if not ranked:
        return None, ranked
    passing = [(k, v) for k, v in ranked
               if v[0].get('public_verdict') == 'pass' and v[0].get('public_n_tot', 0) > 0]
    chosen = (passing[0][1] if passing else ranked[0][1])[0]
    return chosen, ranked


def run_item(item, llm, seed, idx, n, err_mode=ERR_MODE, flag_map=None, config_hash=''):
    tid = item['task_id']
    tflags = flags_for(tid, flag_map or {})
    prompt = PROMPT_TEMPLATE.format(raw=item['prompt'].rstrip())
    examples = [[c, e] for c, e in zip(item['public_io_calls'], item['public_io_expects'])]
    n_public = len(examples)
    t_item = time.time()

    # --- 8 slots（研究/収集モード: 全スロット 0..7 を無条件で保持） ---
    raw_cands = []
    for slot in range(SLOT_N):
        temp = 0.0 if slot == 0 else 0.7
        s = derive_seed_sha(seed, tid, 0, slot, 0)
        r = llm.chat(prompt, temp, s)
        rec = make_candidate(slot, dict(r, is_anchor=(slot == 0), temperature=temp, seed_used=s), r['raw'])
        raw_cands.append(rec)
    vr = pub_verify([{'id': i, 'code': c['code']} for i, c in enumerate(raw_cands)], examples)
    for i, c in enumerate(raw_cands):
        attach_public(c, vr[i], n_public, err_mode)

    # --- FIX_LOOP (条件 C): B1 = slots[0,1,2,3,4] ---
    b1 = [c for c in raw_cands if c['slot'] in B1_SLOTS]
    chosen, ranked = select_b(b1, n_public)
    fix = {'b1_selected_slot': (chosen['slot'] if chosen else None),
           'b1_selected_pass': bool(chosen and chosen.get('public_verdict') == 'pass'),
           'b1_clusters': [[len(v), v[0]['slot']] for k, v in ranked],
           'attempts': [],
           'err_mode': err_mode,
           'budget_exhausted': False}
    if chosen is not None and n_public > 0 and chosen.get('public_verdict') != 'pass':
        prev = chosen
        err = public_detail(err_mode, _vr_from_record(prev), examples, n_public)
        for rnd in range(1, FIX_MAX_ROUNDS + 1):
            temp = FIX_TEMPS[rnd - 1] if rnd - 1 < len(FIX_TEMPS) else FIX_TEMPS[-1]
            prev_code = _cap(prev.get('code') or '', PREV_CODE_CAP)
            fp = (prompt + '\nYour previous attempt:\n```js\n' + prev_code
                  + '\n```\nIt failed:\n' + str(err)
                  + '\nFix it and output the complete corrected function definition only.')
            s = derive_seed_sha(seed, tid, rnd, 0, 0)
            r = llm.chat(fp, temp, s)
            rec = make_candidate(f'r{rnd}', dict(r, is_anchor=False, temperature=temp, seed_used=s), r['raw'])
            vv = pub_verify([{'id': 0, 'code': rec['code']}], examples)[0]
            attach_public(rec, vv, n_public, err_mode)
            # 観測: どのスロットの・どのコードのエラーを渡したか（Section 4）
            rec['error_passed_to_model'] = str(err)
            rec['error_src_slot'] = prev.get('slot')
            rec['error_src_code'] = _cap(prev.get('code') or '', PREV_CODE_CAP)
            rec['fix_prev_slot'] = prev.get('slot')
            rec['fix_origin_slot'] = fix['b1_selected_slot']
            rec['fix_round'] = rnd
            fix['attempts'].append(rec)
            prev = rec
            if rec.get('public_verdict') == 'pass':
                break
            err = public_detail(err_mode, _vr_from_record(rec), examples, n_public)
        if len(fix['attempts']) >= FIX_MAX_ROUNDS:
            fix['budget_exhausted'] = True      # 上限到達でも候補・ログは非破棄

    audit = []
    if n_public == 0:
        audit.append(f'public_n_tot==0: {tid} has no public IO examples (UNVERIFIED only)')
    if any(c.get('truncated') for c in raw_cands):
        audit.append(f'finish_reason=length after continuation: {tid}')
    if any(c.get('repeat_loop_detected') for c in raw_cands):
        audit.append(f'repeat_loop_detected: {tid}')

    out = dict(task_id=tid, fn_name=item['fn_name'], diff_tier=item.get('diff_tier'),
               n_public_io=n_public, has_public_io=n_public > 0,
               task_flags=tflags, config_hash=config_hash, err_mode=err_mode,
               public_all_results=(err_mode == 'all'),
               slots=raw_cands, fix=fix, audit_warnings=audit,
               wall_sec_item=round(time.time() - t_item, 2))
    log(f"[{idx + 1}/{n}] {tid:40s} B1pass={out['fix']['b1_selected_pass']} "
        f"fix_rounds={len(fix['attempts'])} flags={','.join(tflags) or '-'} "
        f"{out['wall_sec_item']}s")
    return out


def parse_max_tokens(s, allow_legacy=False):
    """'512' / '768' / '1024' / 'none' → int | None（未対応値は fail-fast）。

    旧 180 は**既定拒否**。`allow_legacy=True`（`--allow-legacy-cap` 明示）時のみ許可
    ＝単一因子 A/B（180 vs 1024）比較用。バックアップ差し替えでは `_THOUGHT_RE` 全消し
    バグ等が残るため、現行コード上で比較できるようにする。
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


def config_hash_of(d):
    """resolved_config 相当のハッシュ（SHA-256 先頭 12 文字・harness と同一規則）。"""
    blob = json.dumps(d, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()[:12]



# ------------------------------------------------------- resume / 破損ガード (2026-12-28)
def _sanitize_nan(o):
    """NaN / ±inf を None に落とす（allow_nan=False で JSON を壊さないため）。"""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _sanitize_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sanitize_nan(v) for v in o]
    return o


def _dumps_line(rec):
    """必ず有効な JSON 1 行（NaN/Infinity を書かない）。"""
    try:
        return json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n'
    except ValueError:
        return json.dumps(_sanitize_nan(rec), ensure_ascii=False, allow_nan=False) + '\n'


def _read_existing(path: Path):
    """rb で読み、行ごとに utf-8 decode → json.loads（バイト途中切断に強い）。

    戻り値 (valid, corrupt, last_nonblank_lineno)
      valid   : [(lineno, raw_bytes, rec), ...]
      corrupt : [(lineno, reason), ...]
    """
    data = path.read_bytes()
    raw_lines = data.splitlines(keepends=True)
    valid, corrupt, last_nb = [], [], None
    for i, raw in enumerate(raw_lines, 1):
        if not raw.strip():
            continue
        last_nb = i
        try:
            txt = raw.decode('utf-8')
        except UnicodeDecodeError as e:
            corrupt.append((i, 'utf8_decode: ' + str(e)[:80])); continue
        try:
            rec = json.loads(txt)
        except Exception as e:
            corrupt.append((i, 'json_parse: ' + repr(e)[:80])); continue
        if not isinstance(rec, dict):
            corrupt.append((i, 'not_a_dict')); continue
        valid.append((i, raw, rec))
    return valid, corrupt, last_nb


def _atomic_write_bytes(path: Path, chunks):
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        for b in chunks:
            f.write(b)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def load_and_repair(outp: Path):
    """既存 JSONL を検査し、末尾 torn line だけを退避して切り詰める（途中破損は停止）。

    戻り値 (valid_recs, repaired_flag)。手順は原子的（.corrupt/.bak を確定 → .tmp → os.replace）。
    """
    if not outp.exists():
        return [], False
    valid, corrupt, last_nb = _read_existing(outp)
    if not corrupt:
        return [r for _, _, r in valid], False
    corrupt_lines = [i for i, _ in corrupt]
    if not (len(corrupt_lines) == 1 and corrupt_lines[0] == last_nb):
        # 途中破損（切断以外の異常）→ 自動切り詰めせず即停止（手動確認待ち）
        detail = ', '.join(f'line {i} ({why})' for i, why in corrupt[:5])
        raise SystemExit(f'FATAL: corrupt JSONL line(s) not at EOF: {detail} '
                         f'(file={outp}); manual inspection required — NOT auto-truncating')
    ts = time.strftime('%Y%m%d_%H%M%S')
    bak = outp.with_name(outp.name + f'.{ts}.pre_repair.bak')
    cor = outp.with_name(outp.name + f'.{ts}.corrupt')
    orig = outp.read_bytes()
    bak.write_bytes(orig)                       # 原本丸ごと退避
    cor.write_bytes(orig.splitlines(keepends=True)[last_nb - 1])   # 破損行テキスト
    _atomic_write_bytes(outp, [raw for _, raw, _ in valid])        # 有効行のみへ原子的に切り詰め
    log(f'WARN: torn tail line repaired: corrupt line {last_nb} -> {cor.name} ; '
        f'original -> {bak.name} ; kept {len(valid)} valid row(s)')
    return [r for _, _, r in valid], True


def archive_error_rows(outp: Path, valid_recs):
    """'error' 行（実行時例外）を .errors_archived.jsonl へ退避し本体をクリーンにする。

    再開時に error 行を再試行するため、重複行を残さない（後勝ち事故の予防）。
    """
    errs = [r for r in valid_recs if 'error' in r]
    if not errs:
        return valid_recs, 0
    arch = outp.with_name(outp.stem + '.errors_archived.jsonl')
    with open(arch, 'a', encoding='utf-8') as f:
        for r in errs:
            f.write(_dumps_line(r))
        f.flush(); os.fsync(f.fileno())
    keep = [(i, raw) for i, raw, r in _read_existing(outp)[0] if 'error' not in r]
    # 再読込の raw を正とする（原子置換）
    valid_keep = [r for r in valid_recs if 'error' not in r]
    rows = _read_existing(outp)[0]
    _atomic_write_bytes(outp, [raw for _, raw, r in rows if 'error' not in r])
    log(f'WARN: archived {len(errs)} error row(s) -> {arch.name} (they will be retried)')
    return valid_keep, len(errs)


def existing_config_hashes(valid_recs, meta_path: Path):
    """config_hash の 2 重チェック: .meta.json と 各行の config_hash の集合。"""
    hs = {}
    if meta_path.exists():
        try:
            m = json.loads(meta_path.read_text(encoding='utf-8'))
            h = m.get('config_hash')
            if h:
                hs[h] = hs.get(h, 0) + 1
        except Exception:
            pass
    for r in valid_recs:
        h = r.get('config_hash')
        if h:
            hs[h] = hs.get(h, 0) + 1
    return hs


def _sha256_of(path: Path):
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except Exception:
        return None


def main():
    global SAMPLER
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--item-ids', default=None, help='カンマ区切りの task_id（パリティ用）')
    ap.add_argument('--model-path', default='')
    ap.add_argument('--model-sha', default='')
    # --- Section 1: トークン / 継続生成 ---
    ap.add_argument('--max-tokens', default=str(MAX_TOKENS),
                    help=f'{" / ".join(str(x) for x in MAX_TOKENS_CHOICES)}（既定 {MAX_TOKENS}）')
    ap.add_argument('--allow-legacy-cap', action='store_true',
                    help='旧 max_tokens=180 を明示許可（単一因子 A/B 用・既定は拒否）')
    ap.add_argument('--total-max-tokens', type=int, default=TOTAL_MAX_TOKENS,
                    help='継続生成の安全上限（2048〜4096）')
    ap.add_argument('--max-continuation-rounds', type=int, default=MAX_CONTINUATION_ROUNDS)
    ap.add_argument('--min-n-ctx', type=int, default=MIN_N_CTX)
    ap.add_argument('--n-ctx-fail-fast', action='store_true',
                    help='n_ctx < --min-n-ctx で即停止（既定は警告のみ）')
    ap.add_argument('--timeout', type=float, default=GEN_TIMEOUT,
                    help='HTTP タイムアウト秒（>= 120 推奨）')
    # --- Section 2 / 4: 粒度とポリシー ---
    ap.add_argument('--err-mode', choices=('all', 'first'), default=ERR_MODE,
                    help='FIX へ渡す公開エラーの粒度（既定 all）')
    ap.add_argument('--comment-policy', choices=('default', 'no_comments'),
                    default=COMMENT_POLICY, help='コメント方針（max_tokens と独立）')
    ap.add_argument('--flags', default=None, help='問題フラグのサイドカー JSON')
    ap.add_argument('--no-logprobs', action='store_true',
                    help='logprobs を要求しない（既定は要求・保存）')
    ap.add_argument('--allow-mixed-hash', action='store_true',
                    help='config_hash 不一致でも追記を許す（既定は停止）')
    a = ap.parse_args()

    max_tokens = parse_max_tokens(a.max_tokens, allow_legacy=a.allow_legacy_cap)
    legacy_override = bool(a.allow_legacy_cap and max_tokens == LEGACY_MAX_TOKENS)
    if legacy_override:
        log(f'WARN: legacy max_tokens={LEGACY_MAX_TOKENS} enabled by --allow-legacy-cap '
            f'(single-factor A/B only; recorded as legacy_cap_override=True in .meta.json)')
    if not (2048 <= a.total_max_tokens <= 4096):
        raise SystemExit('FATAL: --total-max-tokens must be within 2048..4096')
    if a.timeout < 120:
        log(f'WARN: --timeout {a.timeout} < 120s; long generations may be cut by HTTP timeout')

    items = [json.loads(l) for l in open(HERE / 'items_full161.jsonl', encoding='utf-8')
             if l.strip()]
    flag_map = load_task_flags(a.flags)
    if a.item_ids:
        want = set(a.item_ids.split(','))
        items = [it for it in items if it['task_id'] in want]
    if a.limit:
        items = items[:a.limit]
    outp = Path(a.out)
    meta_path = outp.parent / (outp.stem + '.meta.json')
    valid_recs = []
    if outp.exists():
        valid_recs, _repaired = load_and_repair(outp)          # 末尾 torn line のみ退避・切り詰め
        valid_recs, _nerr = archive_error_rows(outp, valid_recs)   # error 行は退避して再試行対象に
    done = {r['task_id'] for r in valid_recs if r.get('task_id') and 'error' not in r}
    items = [it for it in items if it['task_id'] not in done]
    log(f'tag={a.tag} seed={a.seed} todo={len(items)} (done={len(done)})')
    if not items:
        log('nothing to do (all requested items already done) -> exit 0 (meta untouched)')
        return

    SAMPLER = dict(SAMPLER, max_tokens=max_tokens)
    llm = LLM(a.port, a.tag, max_tokens=max_tokens,
              total_max_tokens=a.total_max_tokens,
              max_continuation_rounds=a.max_continuation_rounds,
              timeout_s=a.timeout, min_n_ctx=a.min_n_ctx,
              n_ctx_fail_fast=a.n_ctx_fail_fast,
              comment_policy=a.comment_policy,
              logprobs=(not a.no_logprobs))
    n_ctx = llm.check_n_ctx()                      # 起動時検査（警告 or fail-fast）
    log(f'n_ctx={n_ctx} (required >= {a.min_n_ctx}) max_tokens={max_tokens} '
        f'total_max_tokens={a.total_max_tokens} err_mode={a.err_mode} '
        f'comment_policy={a.comment_policy} timeout={a.timeout}')
    for w in llm.audit_warnings:
        log('WARN', w)

    # -- resolved_config 相当（.meta.json）に全設定を刻印 --
    resolved = {
        'tag': a.tag, 'seed': a.seed, 'port': a.port,
        'model_path': a.model_path, 'model_sha': a.model_sha,
        'sampler': SAMPLER, 'prompt_template': PROMPT_TEMPLATE,
        'max_tokens': max_tokens, 'max_tokens_choices': list(MAX_TOKENS_CHOICES),
        'total_max_tokens': a.total_max_tokens,
        'max_continuation_rounds': a.max_continuation_rounds,
        'n_ctx': n_ctx, 'min_n_ctx': a.min_n_ctx,
        'n_ctx_fail_fast': bool(a.n_ctx_fail_fast),
        'timeout_s': float(a.timeout),
        'err_mode': a.err_mode, 'comment_policy': a.comment_policy,
        'fix_temps': list(FIX_TEMPS), 'fix_max_rounds': FIX_MAX_ROUNDS,
        'slot_n': SLOT_N, 'b1_slots': list(B1_SLOTS),
        'raw_cap': RAW_CAP, 'pub_error_cap': PUB_ERROR_CAP,
        'prev_code_cap': PREV_CODE_CAP,
        'seed_rule': 'SHA-256(seed|item_id|stage|slot|depth)[:8] mod 2^31-1',
        'fix_rule': {'rounds': FIX_MAX_ROUNDS, 'temps': list(FIX_TEMPS),
                     'budget': len(B1_SLOTS) + FIX_MAX_ROUNDS},
        'task_flag_groups': {k: len(v) for k, v in TASK_FLAG_GROUPS.items()},
        'audit_warnings': list(llm.audit_warnings),
    }
    if legacy_override:                        # 既定ランの config_hash は不変のまま刻印
        resolved['legacy_cap_override'] = True
    # config_hash は「設定」のハッシュ → 実行時刻は入れない（同一設定＝同一 hash）
    cfg_hash = config_hash_of(resolved)
    resolved['config_hash'] = cfg_hash
    now = time.strftime('%Y-%m-%d %H:%M')

    # ---- config_hash ガード（2 重チェック: .meta.json と 既存 JSONL 各行）----
    existing = existing_config_hashes(valid_recs, meta_path)
    bad = sorted(h for h in existing if h != cfg_hash)
    nbad = sum(existing[h] for h in bad)
    if bad:
        msg = (f'FATAL: config_hash mismatch: expected {cfg_hash} / found {bad} '
               f'({nbad} rows) — same --out with different settings; '
               f'pass --allow-mixed-hash to append mixed rows anyway')
        if not a.allow_mixed_hash:
            sys.stderr.write(msg + chr(10)); sys.stderr.flush()
            raise SystemExit(2)
        log('WARN: ' + msg)

    obs = {
        'logprobs': (not a.no_logprobs),
        'top_logprobs': (TOP_LOGPROBS if not a.no_logprobs else None),
        'phase1_sha256': _sha256_of(Path(__file__).resolve()),
        'pubverify_sha256': _sha256_of(HERE / 'pubverify.js'),
        'flags_sha256': _sha256_of(Path(a.flags) if a.flags else (HERE / 'items_full161.flags.json')),
        'allow_mixed_hash': bool(a.allow_mixed_hash),
    }

    if meta_path.exists():
        try:
            meta_doc = json.loads(meta_path.read_text(encoding='utf-8'))
            if not isinstance(meta_doc, dict):
                meta_doc = {}
        except Exception:
            meta_doc = {}
        if bad:
            meta_doc.setdefault('mixed_hashes', []).append(
                {'at': now, 'old_hashes': bad, 'new_hash': cfg_hash, 'rows': nbad})
        meta_doc['resumed_at'] = list(meta_doc.get('resumed_at') or []) + [now]
        meta_doc['resume_count'] = int(meta_doc.get('resume_count') or 0) + 1
        meta_doc['observability'] = obs
        meta_doc['config_hash'] = cfg_hash
        meta_path.write_text(json.dumps(meta_doc, ensure_ascii=False, indent=1), encoding='utf-8')
    else:
        resolved['started'] = now
        resolved['observability'] = obs
        meta_path.write_text(json.dumps(resolved, ensure_ascii=False, indent=1), encoding='utf-8')

    run_audit = []                    # llm.audit_warnings は実行中も追記される（コピーしない）
    with open(outp, 'a', encoding='utf-8') as f:
        for k, it in enumerate(items):
            rec = None
            for attempt in (1, 2):                      # 同一ラン内の再試行は最大 1 回
                try:
                    rec = run_item(it, llm, a.seed, k, len(items),
                                   err_mode=a.err_mode, flag_map=flag_map,
                                   config_hash=cfg_hash)
                    break
                except Exception as e:
                    log(f'ERR(attempt {attempt})', it['task_id'], repr(e)[:200])
                    if attempt == 1:
                        time.sleep(2)
                        continue
                    rec = {'task_id': it['task_id'], 'error': repr(e),
                           'error_traceback': traceback.format_exc(),
                           'config_hash': cfg_hash,
                           'task_flags': flags_for(it['task_id'], flag_map),
                           'audit_warnings': ['exception_during_item: ' + repr(e)]}
                    run_audit.append(f'{it["task_id"]}: {e!r}')
            f.write(_dumps_line(rec))                   # allow_nan=False・NaN は None 化
            f.flush()
            os.fsync(f.fileno())                        # Drive FUSE の遅延対策
    all_audit = list(llm.audit_warnings) + run_audit   # 起動時（n_ctx 等）＋実行中の警告を併合
    if all_audit:
        (outp.parent / (outp.stem + '.audit.json')).write_text(
            json.dumps({'config_hash': cfg_hash, 'audit_warnings': all_audit},
                       ensure_ascii=False, indent=1), encoding='utf-8')
        log(f'audit_warnings={len(all_audit)} -> {outp.stem}.audit.json')
    log('DONE ->', outp)


if __name__ == '__main__':
    main()
