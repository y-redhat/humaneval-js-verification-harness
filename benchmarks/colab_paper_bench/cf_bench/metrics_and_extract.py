"""metrics_and_extract.py — reasoning 分離・コード抽出・logprobs 統計・公開 IO 検証。

思考タグの正規表現は **このモジュール内で自前定義** し、phase1.py の
`_THOUGHT_RE` と挙動一致することをテストで確認する（過去の空一致バグ対策）。
"""
from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent        # .../colab_paper_bench
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import phase1 as P                                    # noqa: E402  (読取専用 import)

# ---- 自前の思考タグ正規表現（後方参照・空一致なし）------------------------
THOUGHT_RE = re.compile(r'<(think|thinking)>.*?</\1>', re.S | re.I)
THOUGHT_OPEN_RE = re.compile(r'<(think|thinking)>', re.I)
_FENCE = '```'
_FUNC_RE = re.compile(r'(?:async\s+)?function\s+\w+\s*\(')
_REASONING_KEYS = ('reasoning', 'reasoning_content', 'thinking')

derive_seed_sha = P.derive_seed_sha
select_b = P.select_b
public_detail = P.public_detail
vr_from_record = P._vr_from_record
pub_verify = P.pub_verify
values_key = P.values_key
config_hash_of = P.config_hash_of
dumps_line = P._dumps_line
sanitize_nan = P._sanitize_nan
load_and_repair = P.load_and_repair
sha256_of = P._sha256_of
PROMPT_TEMPLATE = P.PROMPT_TEMPLATE
B1_SLOTS = P.B1_SLOTS


def build_prompt(item):
    return PROMPT_TEMPLATE.format(raw=item['prompt'].rstrip())


def prompt_sha256(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False)
                          .encode('utf-8')).hexdigest()


def code_sha256(code):
    return hashlib.sha256((code or '').encode('utf-8')).hexdigest()


import json  # noqa: E402  (prompt_sha256 用・上の import 群と分離)


def split_reasoning(message):
    """(content, reasoning, field_source)。raw_reasoning はコード抽出に混ぜない。"""
    msg = message or {}
    content = msg.get('content')
    content = content if isinstance(content, str) else ''
    reasoning, src = '', None
    for k in _REASONING_KEYS:
        v = msg.get(k)
        if isinstance(v, str) and v.strip():
            reasoning, src = v, 'message.' + k
            break
    if not reasoning and content and THOUGHT_OPEN_RE.search(content):
        m = THOUGHT_RE.search(content)
        if m:
            reasoning, src = m.group(2), 'inline_tag'
            content = (content[:m.start()] + content[m.end():]).strip()
        else:
            src = 'inline_tag_unclosed'
    return content, reasoning, src


def extract_code(text):
    """phase1.extract_code と同一規則のローカル実装（思考タグは自前正規表現）。"""
    raw = text or ''
    t, n_thought = THOUGHT_RE.subn('', raw)
    thought_chars = (len(raw) - len(t)) if n_thought else 0
    thought_unclosed = bool(THOUGHT_OPEN_RE.search(t))
    t = t.strip()
    fence_used, fence_closed, lang = False, True, None
    i = t.find(_FENCE)
    if i >= 0:
        fence_used = True
        rest = t[i + 3:]
        nl = rest.find('\n')
        lang = ((rest if nl < 0 else rest[:nl]).strip().lower()) or None
        body = rest if nl < 0 else rest[nl + 1:]
        j = body.find(_FENCE)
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


def count_comment_lines(code):
    n = 0
    for ln in (code or '').splitlines():
        s = ln.strip()
        if s.startswith('//') or s.startswith('/*') or s.startswith('*') or s.endswith('*/'):
            n += 1
    return n


def detect_repeat_loop(text, min_run=24, min_times=3):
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


def lp_stats(lp_content, full_text=''):
    """logprobs 統計。math.isfinite 厳守・取得不能は None（0 捏造しない）。"""
    out = {'lp_source': None, 'n_lp_tokens': 0, 'lp_invalid_count': 0,
           'first_lp': None, 'mean_lp': None, 'min_lp': None, 'p10_lp': None,
           'sum_lp': None, 'code_mean_lp': None, 'code_min_lp': None,
           'mean_top1_margin': None, 'min_top1_margin': None, 'selected_lps': [],
           'top2_margins': []}
    if not lp_content:
        return out
    out['lp_source'] = 'openai_chat_logprobs'
    lp_all, lp_tokens, margins, inv = [], [], [], 0
    for it in lp_content:
        if not isinstance(it, dict):
            inv += 1
            lp_all.append(None); lp_tokens.append(''); margins.append(None)
            continue
        try:
            fv = float(it.get('logprob'))
        except Exception:
            fv = None
        if fv is None or not math.isfinite(fv):
            inv += 1
            fv = None
        lp_all.append(fv)
        lp_tokens.append(it.get('token') if isinstance(it.get('token'), str) else '')
        m = None
        tl = it.get('top_logprobs') or []
        try:
            if isinstance(tl, list) and len(tl) >= 2:
                mm = float(tl[0].get('logprob')) - float(tl[1].get('logprob'))
                m = mm if math.isfinite(mm) else None
        except Exception:
            m = None
        margins.append(m)
    finite = [v for v in lp_all if v is not None]
    mg = [m for m in margins if m is not None]
    out.update({'n_lp_tokens': len(lp_all), 'lp_invalid_count': inv,
                'selected_lps': lp_all, 'top2_margins': margins,
                'first_lp': lp_all[0] if lp_all else None})
    if finite:
        out['mean_lp'] = round(sum(finite) / len(finite), 6)
        out['min_lp'] = min(finite)
        out['sum_lp'] = round(sum(finite), 6)
        out['p10_lp'] = P._p10(finite)
    if mg:
        out['mean_top1_margin'] = round(sum(mg) / len(mg), 6)
        out['min_top1_margin'] = min(mg)
    if lp_all and lp_tokens:
        joined, spans = '', []
        for tk in lp_tokens:
            st = len(joined); joined += tk; spans.append((st, len(joined)))
        mf = _FUNC_RE.search(full_text or '')
        if mf:
            cs, ce = mf.start(), len(full_text or '')
            k = (full_text or '').find('```', cs)
            if k >= 0:
                ce = k
            cl = [lp_all[i] for i, (b, e) in enumerate(spans)
                  if e > cs and b < ce and lp_all[i] is not None]
            if cl:
                out['code_mean_lp'] = round(sum(cl) / len(cl), 6)
                out['code_min_lp'] = min(cl)
    return out


def parse_response(res):
    """プロキシ応答 1 件 → 正規化辞書（content と reasoning を完全分離）。"""
    body = res.get('body') or {}
    ch = ((body.get('choices') or [{}])[0] if isinstance(body.get('choices'), list)
          else {})
    msg = ch.get('message') or {}
    content, reasoning, rsrc = split_reasoning(msg)
    usage = body.get('usage') or {}
    lpd = ch.get('logprobs') or {}
    lp_content = lpd.get('content') if isinstance(lpd, dict) else None
    ctd = usage.get('completion_tokens_details')
    return {
        'content': content, 'raw_reasoning': reasoning,
        'reasoning_field_source': rsrc, 'refusal': msg.get('refusal'),
        'finish_reason': ch.get('finish_reason'), 'usage_raw': usage,
        'prompt_tokens': usage.get('prompt_tokens'),
        'completion_tokens': usage.get('completion_tokens'),
        'total_tokens': usage.get('total_tokens'),
        'reasoning_tokens': (ctd.get('reasoning_tokens')
                             if isinstance(ctd, dict) else None),
        'lp_content': lp_content, 'model_returned': body.get('model'),
        'response_id': body.get('id'), 'seed_echo_raw': body.get('seed'),
    }


def finalize(rec):
    """抽出系フィールドを埋める（raw_reasoning は絶対に抽出元にしない）。"""
    content = rec.get('raw_content') or ''
    code, cmeta = extract_code(content)
    rec['code_extracted'] = code
    rec['code_sha256'] = code_sha256(code)
    rec['code_fence_closed'] = cmeta['code_fence_closed']
    rec['fence_used'] = cmeta['fence_used']
    rec['fence_lang'] = cmeta['fence_lang']
    rec['comment_lines'] = cmeta['comment_lines']
    rec['thought_removed'] = bool(cmeta['thought_removed'])
    rec['thought_unclosed'] = bool(cmeta['thought_unclosed']) or (
        rec.get('reasoning_field_source') == 'inline_tag_unclosed')
    rec['thought_chars'] = int(cmeta['thought_chars'])
    rec['repeat_loop_detected'] = detect_repeat_loop(content)
    rec['code_lines'] = len([l for l in code.splitlines() if l.strip()])
    rec['parse_ok'] = bool(re.match(r'(async\s+)?function\s', code or ''))
    rec['reasoning_exhausted'] = bool(rec.get('finish_reason') == 'length'
                                      and not rec['parse_ok'])
    ct = rec.get('completion_tokens') or 0
    raw_len = len(content) + len(rec.get('raw_reasoning') or '')
    rec['chars_per_token'] = round(raw_len / ct, 4) if ct else None
    return rec


def make_phase1_candidate(rec):
    """slots_raw → phase1.py の候補レコード（make_candidate と同一スキーマ）。"""
    meta = {
        'is_anchor': bool(rec.get('is_anchor')),
        'temperature': rec.get('temperature'), 'seed_used': rec.get('seed_sent'),
        'finish_reason': rec.get('finish_reason'),
        'prompt_tokens': rec.get('prompt_tokens'),
        'completion_tokens': rec.get('completion_tokens'),
        'elapsed_s': rec.get('elapsed_s'), 'tps': rec.get('tps'),
        'seed_echo': bool(rec.get('seed_echo')),
        'continued_rounds': int(rec.get('continued_rounds') or 0),
        'repeat_loop_detected': bool(rec.get('repeat_loop_detected')),
        'n_ctx_budget_clipped': False,
        'truncated': bool(rec.get('finish_reason') == 'length'),
        'nondeterministic': bool(rec.get('nondeterministic')),
        'chunks': rec.get('chunk_finish_reasons') or [],
        'prompt_tokens_total': rec.get('prompt_tokens'),
        'first_finish_reason': rec.get('first_finish_reason'),
        'chunk_finish_reasons': rec.get('chunk_finish_reasons'),
        'stop_reason': rec.get('stop_reason'),
    }
    for k in ('first_lp', 'mean_lp', 'min_lp', 'sum_lp', 'p10_lp', 'n_lp_tokens',
              'lp_source', 'lp_invalid_count', 'mean_top1_margin', 'min_top1_margin',
              'selected_lps', 'top2_margins', 'code_mean_lp', 'code_min_lp'):
        meta[k] = rec.get(k)
    cand = P.make_candidate(rec.get('slot'), meta, rec.get('raw_content') or '')
    cand['public_values'] = rec.get('pub_values') or []
    cand['public_n_ok'] = rec.get('pub_n_ok', 0)
    cand['public_n_tot'] = rec.get('pub_n_tot', 0)
    cand['public_error'] = rec.get('pub_error')
    cand['public_error_type'] = rec.get('pub_err_type')
    cand['public_values_key'] = (values_key(cand['public_values'])
                                 if cand['public_values'] else None)
    tot = cand['public_n_tot'] or 0
    ok = bool(rec.get('pub_pass'))
    cand['compiled'] = bool(rec.get('pub_pass') or rec.get('pub_n_ok'))
    cand['public_verdict'] = 'pass' if ok else ('fail' if tot > 0 else 'unverified')
    cand['public_all_results'] = True
    for k in ('kind', 'raw_reasoning', 'reasoning_field_source', 'code_extracted',
              'code_sha256', 'reasoning_exhausted', 'chars_per_token',
              'reasoning_tokens', 'http_status', 'retries', 'backoff_s',
              'model_returned', 'request_id', 'prompt_sha256', 'usage_raw',
              'salvage_mode', 'salvage_attempt_index', 'est_neurons',
              'cache_status', 'error', 'thinking_param_sent'):
        if k in rec:
            cand[k] = rec[k]
    return cand
