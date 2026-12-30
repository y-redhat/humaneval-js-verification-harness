"""run_cf_bench.py — Cloudflare Workers AI 2モデル×2条件 (単発 / ハーネス) の 1日完走ランチャー。

  python run_cf_bench.py                # テスト枠で --probe-only
  python run_cf_bench.py --run-mode main # 本番（プロキシは --allow-main が必要）

幅優先 3 段階: Tier1=s lot0(両モデル) -> Tier2=slots1..2(両モデル) -> Tier3=slots3..4。
予算到達で即セーフ停止（exit 3）し、完了済みの最大対称 k で採点・レポート生成できる。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                       # .../colab_paper_bench
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cf_client as CC                   # noqa: E402
import metrics_and_extract as M          # noqa: E402

SMOKE_IDS = ('HumanEval_81_numerical_letter_grade', 'HumanEval_124_valid_date',
             'HumanEval_129_minPath', 'HumanEval_156_int_to_mini_roman',
             'HumanEval_94_skjkasdkd', 'HumanEval_127_intersection',
             'HumanEval_39_prime_fib', 'HumanEval_93_encode', 'HumanEval_49_modp')
FORCED_DIRECT = ('\n\nOutput ONLY the complete JavaScript function code block now. '
                 'Do not include any thinking, explanation, or commentary.')


def slug(model):
    return model.replace('@cf/', '').replace('/', '_').replace('.', '_')


class Ctx:
    def __init__(self):
        self.out_dir = None
        self.raw_path = None
        self.log_path = None
        self.tag = 'cf'
        self.cfg_hash = 'pending'
        self.client = None
        self.models = []
        self.k_max = 5
        self.early_stop = True
        self.max_tokens = 4096
        self.salvage_max_tokens = 8192
        self.salvage_retries = 2
        self.budget = 0.0
        self.run_mode = 'test'
        self.bypass_cache = False
        self.flag_map = {}

    def log(self, *a):
        line = time.strftime('[%H:%M:%S] ') + ' '.join(str(x) for x in a)
        print(line, flush=True)
        if self.log_path:
            with open(self.log_path, 'a', encoding='utf-8') as f:
                f.write(line + '\n')


# --------------------------------------------------------------------- 引数
def build_parser():
    ap = argparse.ArgumentParser(description='Cloudflare Workers AI HumanEval-JS bench')
    ap.add_argument('--proxy-url', default=CC.DEFAULT_PROXY)
    ap.add_argument('--run-mode', choices=('test', 'main', 'rep'), default='test')
    ap.add_argument('--models', default='@cf/google/gemma-4-26b-a4b-it,'
                                        '@cf/openai/gpt-oss-20b')
    ap.add_argument('--k-max', type=int, choices=(1, 3, 5, 8), default=5)
    ap.add_argument('--early-stop', dest='early_stop', action='store_true', default=True)
    ap.add_argument('--no-early-stop', dest='early_stop', action='store_false')
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--salvage-max-tokens', type=int, default=8192)
    ap.add_argument('--salvage-retries', type=int, default=2)
    ap.add_argument('--thinking-mode', default='auto_off')
    ap.add_argument('--main-budget', type=float, default=8500)
    ap.add_argument('--test-budget', type=float, default=1000)
    ap.add_argument('--no-logprobs', action='store_true')
    ap.add_argument('--bypass-cache', action='store_true')
    ap.add_argument('--probe-only', action='store_true')
    ap.add_argument('--smoke-only', action='store_true')
    ap.add_argument('--resume-dir', default=None)
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--skip-phase2', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    return ap


def resolved_config(a, models):
    return {
        'tag': 'cf', 'seed': a.seed, 'proxy_url': a.proxy_url,
        'models': list(models), 'k_max': a.k_max, 'early_stop': bool(a.early_stop),
        'max_tokens': a.max_tokens, 'salvage_max_tokens': a.salvage_max_tokens,
        'salvage_retries': a.salvage_retries, 'thinking_mode': a.thinking_mode,
        'logprobs': (not a.no_logprobs), 'top_logprobs': 2,
        'b1_slots': list(M.B1_SLOTS), 'slot_n': a.k_max,
        'prompt_template': M.PROMPT_TEMPLATE,
        'seed_rule': 'SHA-256(seed|item_id|stage|slot|depth)[:8] mod 2^31-1',
        'pipeline': 'cf_workers_ai_v1',
    }


# --------------------------------------------------------------------- 記録
def _cand_meta(rec, parent):
    return {'is_anchor': bool(rec.get('is_anchor')), 'temperature': rec.get('temperature'),
            'seed_used': rec.get('seed_sent'), 'finish_reason': rec.get('finish_reason'),
            'prompt_tokens': rec.get('prompt_tokens'),
            'completion_tokens': rec.get('completion_tokens'),
            'elapsed_s': rec.get('elapsed_s'), 'tps': rec.get('tps'),
            'seed_echo': bool(rec.get('seed_echo')), 'continued_rounds': 0,
            'repeat_loop_detected': bool(rec.get('repeat_loop_detected')),
            'n_ctx_budget_clipped': False,
            'truncated': bool(rec.get('finish_reason') == 'length'),
            'nondeterministic': bool(rec.get('nondeterministic')),
            'chunks': rec.get('chunk_finish_reasons') or [],
            'prompt_tokens_total': rec.get('prompt_tokens'),
            'first_finish_reason': rec.get('first_finish_reason'),
            'chunk_finish_reasons': rec.get('chunk_finish_reasons'),
            'stop_reason': rec.get('stop_reason')}


def call_once(ctx, model, item, slot_label, kind, temperature, seed, is_anchor,
              messages, max_tokens=None, extra=None, salvage_mode=None,
              salvage_attempt=0):
    """1 コール → slots_raw 1 行（要求スキーマ）。"""
    mt = int(max_tokens or ctx.max_tokens)
    res = ctx.client.chat(messages, model, temperature, seed, mt,
                          logprobs=(not ctx.client.__dict__.get('_nolog')),
                          top_logprobs=2, extra=extra)
    pm = M.parse_response(res) if res.get('ok') else {}
    hdrs = res.get('headers') or {}
    rec = {
        'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'utc_day': time.strftime('%Y-%m-%d', time.gmtime()),
        'run_mode': ctx.run_mode, 'model_requested': model,
        'model_returned': pm.get('model_returned'), 'task_id': item['task_id'],
        'slot': slot_label, 'kind': kind, 'is_anchor': bool(is_anchor),
        'temperature': float(temperature), 'seed_sent': int(seed),
        'seed_echo': bool(pm.get('seed_echo_raw') is not None and
                          str(pm.get('seed_echo_raw')) == str(seed)),
        'config_hash': ctx.cfg_hash,
        'request_id': pm.get('response_id') or hdrs.get('x-request-id'),
        'http_status': res.get('status'), 'cache_status': res.get('cache_status'),
        'retries': int(res.get('retries') or 0), 'backoff_s': float(res.get('backoff_s') or 0),
        'response_headers_safe': hdrs,
        'prompt_sha256': M.prompt_sha256(messages),
        'prompt_messages': messages,
        'raw_content': pm.get('content'), 'raw_reasoning': pm.get('raw_reasoning'),
        'reasoning_field_source': pm.get('reasoning_field_source'),
        'refusal': pm.get('refusal'),
        'max_tokens_param': ctx.client.mt_param, 'max_tokens_sent': mt,
        'thinking_param_sent': (dict(ctx.client.thinking_by_model.get(model) or {})
                                or dict(ctx.client.send_thinking or {}) or None),
        'chunk_finish_reasons': [pm.get('finish_reason')] if pm else [],
        'first_finish_reason': pm.get('finish_reason'),
        'finish_reason': pm.get('finish_reason'),
        'stop_reason': ('api_' + str(pm.get('finish_reason'))) if pm else None,
        'usage_raw': pm.get('usage_raw'), 'prompt_tokens': pm.get('prompt_tokens'),
        'completion_tokens': pm.get('completion_tokens'),
        'reasoning_tokens': pm.get('reasoning_tokens'),
        'total_tokens': pm.get('total_tokens'),
        'est_neurons': res.get('neurons'), 'elapsed_s': res.get('elapsed'),
        'salvage_mode': salvage_mode, 'salvage_attempt_index': int(salvage_attempt),
        'attempts': [], 'error': res.get('error'),
    }
    ct = rec.get('completion_tokens') or 0
    rec['tps'] = round(ct / rec['elapsed_s'], 2) if rec.get('elapsed_s') else 0.0
    # 公開 IO 検証（隠しテストは触らない）
    calls = item.get('public_io_calls') or []
    exps = item.get('public_io_expects') or []
    rec['pub_no_expects'] = (len(calls) == 0)
    code, _ = M.extract_code(rec.get('raw_content') or '')
    rec['code_extracted'] = code
    if calls:
        vr = M.pub_verify([{'id': 0, 'code': code}], list(zip(calls, exps)))[0]
        rec['pub_n_ok'] = int(vr.get('n_ok') or 0)
        rec['pub_n_tot'] = int(vr.get('n_tot') or len(calls))
        rec['pub_values'] = vr.get('values') or []
        rec['pub_error'] = str(vr.get('error') or '') or None
        rec['pub_errors'] = vr.get('errors') or []
        rec['pub_err_type'] = vr.get('error_type')
        rec['pub_pass'] = bool(vr.get('compiled', True)
                               and rec['pub_n_ok'] == rec['pub_n_tot'])
    else:
        rec['pub_n_ok'] = 0
        rec['pub_n_tot'] = 0
        rec['pub_values'] = []
        rec['pub_error'] = None
        rec['pub_errors'] = []
        rec['pub_err_type'] = None
        rec['pub_pass'] = False          # UNVERIFIED は通過扱いにしない
    if extra:
        rec.update(extra)
    rec.update(M.lp_stats(pm.get('lp_content'), rec.get('raw_content') or ''))
    M.finalize(rec)
    return rec


def append_raw(ctx, rec):
    with open(ctx.raw_path, 'a', encoding='utf-8') as f:
        f.write(M.dumps_line(rec))
        f.flush()
        os.fsync(f.fileno())


def needs_salvage(rec):
    """切断/空抽出なら救済対象。"""
    if rec.get('error'):
        return False
    if rec.get('code_extracted') and rec.get('code_fence_closed', True):
        return False
    return True


def run_with_salvage(ctx, model, item, slot_label, kind, temperature, seed,
                     is_anchor, messages, extra=None):
    """初回 + 最大 salvage_retries 回の救済。attempts[] に全て残す。"""
    first = call_once(ctx, model, item, slot_label, kind, temperature, seed,
                      is_anchor, messages, extra=extra)
    append_raw(ctx, first)
    if not (ctx.early_stop and first.get('pub_pass')):
        pass
    attempts = []
    cur = first
    for i in range(ctx.salvage_retries):
        if not needs_salvage(cur):
            break
        mode = 'bump_max_tokens' if i == 0 else 'forced_direct'
        msgs = list(messages)
        ex = dict(extra or {})
        mt = ctx.max_tokens
        if mode == 'bump_max_tokens':
            mt = min(ctx.salvage_max_tokens, max(ctx.max_tokens * 2, ctx.max_tokens))
            if ctx.client.send_thinking is None:
                ex.setdefault('reasoning_effort', 'low')
        else:
            msgs = msgs + [{'role': 'user', 'content': FORCED_DIRECT}]
            ex.setdefault('chat_template_kwargs', {'enable_thinking': False})
        rec = call_once(ctx, model, item, slot_label, kind, temperature, seed,
                        is_anchor, msgs, max_tokens=mt, extra=ex,
                        salvage_mode=mode, salvage_attempt=i + 1)
        append_raw(ctx, rec)
        attempts.append({'salvage_mode': mode, 'salvage_attempt_index': i + 1,
                         'http_status': rec.get('http_status'),
                         'finish_reason': rec.get('finish_reason'),
                         'code_len': len(rec.get('code_extracted') or ''),
                         'pub_pass': rec.get('pub_pass'),
                         'completion_tokens': rec.get('completion_tokens'),
                         'est_neurons': rec.get('est_neurons')})
        cur = rec
    if attempts:
        first['attempts'] = attempts
        append_raw(ctx, first)          # 同じキー(attempt_index=0)で上書き（collapse は後勝ち）
    return first, cur


# --------------------------------------------------------------------- Stage 0
def stage0_probe(ctx, a, models):
    st = ctx.client
    r = st.list_models()
    ids = []
    if not r.get('ok'):
        # /models は Cloudflare に無いことがある。モデル許可リストはプロキシが強制するので
        # 一覧が取れなくても続行する（記録は残す）。
        ctx.log('WARN: /models unavailable ->', str(r.get('error'))[:160])
    else:
        res = (r.get('body') or {}).get('result') or (r.get('body') or {}).get('data') or []
        ids = [m.get('name') or m.get('id') for m in res if isinstance(m, dict)]
    ctx.log('probe: models visible =', len(ids))
    caps = {'models_visible': ids, 'per_model': {}, 'notes': []}
    for m in models:
        c = st.probe_capabilities(m)
        caps['per_model'][m] = c
        ctx.log('  caps', m, json.dumps({k: v for k, v in c.items() if k != 'notes'},
                                       ensure_ascii=False)[:300])
    (ctx.out_dir / 'probe_capabilities.json').write_text(
        json.dumps(M.sanitize_nan(caps), ensure_ascii=False, indent=1, allow_nan=False),
        encoding='utf-8')
    return caps


def forecast(caps, models, k_max):
    """1 日完走の予測表（実測トークン × 単価の概算）。"""
    rows = []
    for m in models:
        c = (caps.get('per_model') or {}).get(m) or {}
        rows.append({'model': m, 'thinking': (c.get('thinking') or {}).get('name'),
                     'max_tokens_param': c.get('max_tokens_param'),
                     'logprobs': c.get('logprobs')})
    return rows


# --------------------------------------------------------------------- Stage 1
def stage1_smoke(ctx, items_by_id, models, done):
    ctx.log('--- Stage 1: smoke 9 問 (slot 0, 両モデル) ---')
    avail = [t for t in SMOKE_IDS if t in items_by_id]
    if not avail:
        ctx.log('smoke gate skipped (no smoke ids in selection)')
        return True
    ok_n = code_n = 0
    for tid in avail:
        it = items_by_id[tid]
        for model in models:
            key = (model, tid, '0', 'slot')
            if key in done:
                ok_n += 1; code_n += 1
                continue
            seed = M.derive_seed_sha(ctx.seed, tid, 0, 0, 0)
            msgs = [{'role': 'user', 'content': M.build_prompt(it)}]
            first, cur = run_with_salvage(ctx, model, it, 0, 'slot', 0.0, seed, True, msgs)
            done.add(key)
            if cur.get('error') is None:
                ok_n += 1
            if cur.get('code_extracted'):
                code_n += 1
            ctx.log('  smoke %-42s %-28s code=%s pub=%s fin=%s' % (
                tid, slug(model)[:28], len(cur.get('code_extracted') or ''),
                'PASS' if cur.get('pub_pass') else 'fail', cur.get('finish_reason')))
            if ctx.client.budget_exhausted:
                ctx.log('STOP: proxy budget exhausted during smoke')
                return ok_n > 0 and code_n > 0
    if ok_n == 0 or code_n == 0:
        ctx.log('FATAL: smoke gate failed (0 responses or 0 extracted code)')
        return False
    ctx.log('smoke gate passed: %d responses, %d with code' % (ok_n, code_n))
    return True


# --------------------------------------------------------------------- Tier
def budget_hit(ctx):
    return bool(ctx.client.budget_exhausted
                or ctx.client.stats['neurons_total'] >= ctx.budget)


def tier(ctx, items, models, slot, done, state):
    """1 スロットぶんを両モデル交互で回す（対称性の維持）。"""
    temp = 0.0 if slot == 0 else 0.7
    n_new = 0
    for it in items:
        tid = it['task_id']
        for model in models:
            key = (model, tid, str(slot), 'slot')
            if key in done:
                continue
            if slot > 0 and ctx.early_stop and state['pass'].get((model, tid)):
                done.add(key)
                state['skipped'] += 1
                continue
            if budget_hit(ctx):
                return n_new, True
            seed = M.derive_seed_sha(ctx.seed, tid, 0, slot, 0)
            msgs = [{'role': 'user', 'content': M.build_prompt(it)}]
            first, cur = run_with_salvage(ctx, model, it, slot, 'slot', temp, seed,
                                          slot == 0, msgs)
            done.add(key)
            n_new += 1
            if cur.get('pub_pass'):
                state['pass'][(model, tid)] = True
            if n_new % 10 == 0:
                s = ctx.client.stats
                ctx.log('  slot%d +%d http=%d hit=%d miss=%d retries=%d N=%.1f/%.0f' % (
                    slot, n_new, s['requests'], s['cache_hit'], s['cache_miss'],
                    s['retries'], s['neurons_total'], ctx.budget))
    return n_new, budget_hit(ctx)


# --------------------------------------------------------------------- 組み立て
def assemble(ctx, items, recs_by_task_model):
    """model ごとに phase1.py 互換の raw JSONL を作る。"""
    out = {}
    for model in ctx.models:
        rows = []
        for it in items:
            tid = it['task_id']
            recs = recs_by_task_model.get((model, tid)) or []
            slot_recs = sorted([r for r in recs if r['kind'] == 'slot'],
                               key=lambda r: int(r['slot']))
            if not slot_recs:
                continue
            cands = [M.make_phase1_candidate(r) for r in slot_recs]
            b1 = [c for c in cands if c.get('slot') in M.B1_SLOTS]
            chosen, ranked = M.select_b(b1, len(it.get('public_io_calls') or []))
            fix = {'b1_selected_slot': (chosen.get('slot') if chosen else None),
                   'b1_selected_pass': bool(chosen and chosen.get('public_verdict') == 'pass'),
                   'b1_clusters': [[len(v), v[0]['slot']] for _k, v in ranked],
                   'attempts': [], 'err_mode': 'all', 'budget_exhausted': False}
            rows.append({
                'task_id': tid, 'fn_name': it.get('fn_name'),
                'diff_tier': it.get('diff_tier'),
                'n_public_io': len(it.get('public_io_calls') or []),
                'has_public_io': bool(it.get('public_io_calls')),
                'task_flags': ctx.flag_map.get(tid, []), 'config_hash': ctx.cfg_hash,
                'err_mode': 'all', 'public_all_results': True, 'model': model,
                'slots': cands, 'fix': fix, 'audit_warnings': [],
                'wall_sec_item': round(sum(float(r.get('elapsed_s') or 0) for r in recs), 2),
            })
        p = ctx.out_dir / ('phase1_raw_%s_%s.jsonl' % (ctx.tag, slug(model)))
        with open(p, 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(M.dumps_line(M.sanitize_nan(r)))
        out[model] = p
        ctx.log('assembled %s: %d rows -> %s' % (model, len(rows), p.name))
    return out


def run_phase2(ctx, paths):
    scores = {}
    for model, p in paths.items():
        sp = ctx.out_dir / ('phase2_scores_%s_%s.jsonl' % (ctx.tag, slug(model)))
        cmd = [sys.executable, str(ROOT / 'phase2.py'), '--phase1', str(p),
               '--hidden', str(ROOT / 'tests_hidden_full161.jsonl'), '--out', str(sp)]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
        if proc.returncode != 0:
            ctx.log('phase2 failed for', model, (proc.stderr or '')[-400:])
        else:
            ctx.log('phase2 ok ->', sp.name)
        scores[model] = sp
    return scores


# --------------------------------------------------------------------- main
def load_raw(path):
    if not path.exists():
        return []
    try:
        recs, _ = M.load_and_repair(path)
    except SystemExit as e:
        print('FATAL:', e)
        raise
    return recs


def collapse(recs):
    best = {}
    for r in recs:
        k = (r.get('model_requested'), r.get('task_id'), str(r.get('slot')),
             r.get('kind'), int(r.get('salvage_attempt_index') or 0))
        if r.get('error') is None:
            best[k] = r
        elif k not in best:
            best[k] = r
    return best


def main():
    ap = build_parser()
    a = ap.parse_args()
    models = [x.strip() for x in a.models.split(',') if x.strip()]
    ctx = Ctx()
    ctx.models, ctx.k_max, ctx.early_stop = models, a.k_max, bool(a.early_stop)
    ctx.max_tokens, ctx.salvage_max_tokens = a.max_tokens, a.salvage_max_tokens
    ctx.salvage_retries = a.salvage_retries
    ctx.run_mode = a.run_mode
    ctx.bypass_cache = bool(a.bypass_cache)
    ctx.budget = a.main_budget if a.run_mode == 'main' else a.test_budget
    ctx.seed = a.seed
    ctx.flag_map = __import__('phase1').load_task_flags(None)

    items = [json.loads(l) for l in
             open(ROOT / 'items_full161.jsonl', encoding='utf-8') if l.strip()]
    if a.limit:
        items = items[:a.limit]
    items_by_id = {it['task_id']: it for it in items}

    if a.dry_run:
        n = len(items)
        est = {'items': n, 'models': len(models), 'k_max': a.k_max,
               'slot_calls': n * len(models) * a.k_max,
               'smoke_calls': min(9, n) * len(models),
               'probe_calls': len(models) * 3 + 1}
        print('DRY RUN — ネットワークには一切アクセスしない')
        print(json.dumps(est, ensure_ascii=False, indent=1))
        print('予定 API コール数: %d' % (est['slot_calls'] + est['smoke_calls']
                                          + est['probe_calls']))
        return 0

    rid = 'cf_%s_%s' % (a.run_mode, time.strftime('%Y%m%d_%H%M%S'))
    out_dir = Path(a.out_dir or a.resume_dir or (HERE / 'runs' / rid)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx.out_dir, ctx.raw_path = out_dir, out_dir / 'slots_raw.jsonl'
    ctx.log_path = out_dir / 'run.log'
    ctx.tag = 'cf'
    ctx.log('run_id=', out_dir.name, 'models=', models, 'k_max=', a.k_max,
            'mode=', a.run_mode, 'budget=%.0fN' % ctx.budget)

    ctx.client = CC.CfClient(base_url=a.proxy_url, run_mode=a.run_mode)
    ctx.client.on_wait = lambda s: ctx.log('  ... wait %.1fs' % s)
    ctx.client._nolog = bool(a.no_logprobs)

    caps = stage0_probe(ctx, a, models)
    if caps is None:
        return 3

    resolved = resolved_config(a, models)
    ctx.cfg_hash = M.config_hash_of(resolved)
    recs = load_raw(ctx.raw_path)
    best = collapse(recs)
    old = {r.get('config_hash') for r in recs if r.get('config_hash')}
    if old and old != {ctx.cfg_hash}:
        sys.stderr.write('FATAL: config_hash mismatch: %s vs %s\n'
                         % (sorted(old), ctx.cfg_hash))
        return 2
    done = {(k[0], k[1], k[2], k[3]) for k, r in best.items() if r.get('error') is None}
    state = {'pass': {}, 'skipped': 0}
    for k, r in best.items():
        if r.get('error') is None and r.get('pub_pass'):
            state['pass'][(r['model_requested'], r['task_id'])] = True
    ctx.log('resume: %d rows, %d (model,task,slot,kind) done, early-stop passed=%d'
            % (len(recs), len(done), len(state['pass'])))

    exit_code = 0
    if a.probe_only:
        return 0
    if not stage1_smoke(ctx, items_by_id, models, done):
        return 4
    if not a.smoke_only:
        tier(ctx, items, models, 0, done, state)
        ctx.log('Tier1 (slot0) done')
        for slot in range(1, a.k_max):
            if budget_hit(ctx):
                exit_code = 3
                break
            tier(ctx, items, models, slot, done, state)
            ctx.log('Tier slot%d done (skipped by early-stop=%d)' % (slot, state['skipped']))
        if budget_hit(ctx):
            exit_code = 3

    # ---- 組み立て・採点・分析 ----
    recs = load_raw(ctx.raw_path)
    best = collapse(recs)
    grouped = {}
    for k, r in best.items():
        if r.get('error') is None and r.get('task_id'):
            grouped.setdefault((r['model_requested'], r['task_id']), []).append(r)
    paths = assemble(ctx, items, grouped)
    if not a.skip_phase2:
        scores = run_phase2(ctx, paths)
        try:
            import analyze_cf_bench as AG
            AG.run(out_dir=ctx.out_dir, ctx_tag='cf', models=models)
        except Exception as e:
            ctx.log('WARN: analyze failed:', type(e).__name__, e)

    st = ctx.client.stats
    meta = {
        'config_hash': ctx.cfg_hash, 'resolved_config': resolved,
        'started_day_utc': time.strftime('%Y-%m-%d', time.gmtime()),
        'capabilities': caps, 'stats': dict(st),
        'early_stop_skipped': state['skipped'],
        'exit_code': exit_code,
        'input_files': {f: M.sha256_of(ROOT / f) for f in
                        ('items_full161.jsonl', 'tests_hidden_full161.jsonl',
                         'dataset_manifest.json', 'items_full161.flags.json',
                         'phase1.py', 'phase2.py', 'pubverify.js')},
        'output_files': {p.name: M.sha256_of(p) for p in ctx.out_dir.glob('phase1_raw_*.jsonl')},
        'versions': {'python': platform.python_version(), 'platform': platform.platform(),
                     'node': _node_version()},
        'security': {'secrets_in_meta': False,
                     'note': '本スイートは実認証情報を一切保持しない（プロキシ経由のみ）'},
    }
    (ctx.out_dir / 'run.meta.json').write_text(
        json.dumps(M.sanitize_nan(meta), ensure_ascii=False, indent=1, allow_nan=False),
        encoding='utf-8')
    ctx.log('DONE exit=%d http=%d cache_hit=%d N=%.1f'
            % (exit_code, st['requests'], st['cache_hit'], st['neurons_total']))
    return exit_code


def _node_version():
    try:
        p = subprocess.run(['node', '--version'], capture_output=True, text=True, timeout=30)
        return (p.stdout or '').strip()
    except Exception as e:
        return 'unavailable: %s' % e


if __name__ == '__main__':
    sys.exit(main())
