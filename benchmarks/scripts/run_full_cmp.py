"""run_full_cmp.py — 3 実験統一集計・統計検定の SSOT ビルダー（**推論 0 コール / 読取専用**）。

出力: master_summary.json
"""
from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
CFLIVE = BENCH / 'cf_bench' / 'runs' / 'cf_live'
RUNS = BENCH / 'colab_runs'
HCMP = BENCH / 'cpullm_colab_harness_cmp_20261229'
DIAG = BENCH / 'diag_mt1024_20261229'

RNG_SEED = 20261230
BOOT = 4000


# --------------------------------------------------------------------- utils
def rj(p):
    return [json.loads(l) for l in Path(p).open(encoding='utf-8') if l.strip()]


def wilson(k, n, z=1.959963985):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def holm(pairs):
    items = sorted(pairs, key=lambda kv: kv[1])
    m = len(items)
    run, out = 0.0, {}
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def select_b(cands):
    pools = {}
    for c in cands:
        key = (c.get('public_values_key') or
               'NOIO:' + str(c.get('public_error_type') or 'ok'))
        pools.setdefault(key, []).append(c)
    ranked = sorted(pools.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    if not ranked:
        return None
    passing = [(k, v) for k, v in ranked
               if v[0].get('public_verdict') == 'pass' and v[0].get('public_n_tot', 0) > 0]
    return (passing[0][1] if passing else ranked[0][1])[0]


def paired_stats(a, b, tids):
    """a/b: {task_id: bool}. 両側 exact McNemar + 差分 + Newcombe 95% CI."""
    bb = cc = n1 = n2 = 0
    for t in tids:
        x, y = bool(a.get(t)), bool(b.get(t))
        n1 += x
        n2 += y
        if x and not y:
            bb += 1
        elif y and not x:
            cc += 1
    n = len(tids)
    diff = (n2 - n1) / n if n else 0.0
    # Newcombe (1998) method 10 paired difference CI
    p1, p2 = n1 / n, n2 / n
    l1, u1 = wilson(n1, n)
    l2, u2 = wilson(n2, n)
    lo = diff - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    hi = diff + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return {'n': n, 'a_pass': n1, 'b_pass': n2, 'a_rate': round(p1, 4), 'b_rate': round(p2, 4),
            'b_only': bb, 'c_only': cc, 'diff_pp': round(100 * diff, 2),
            'ci_lo_pp': round(100 * max(-1.0, lo), 2), 'ci_hi_pp': round(100 * min(1.0, hi), 2),
            'mcnemar_p_two_sided': mcnemar_exact(bb, cc)}


def bootstrap_diff_ci(a_list, b_list, seed=RNG_SEED, nboot=BOOT):
    """ペア差（b - a）のブートストラップ 95% CI（パーセンタイル）。"""
    if not a_list:
        return [None, None]
    d = np.array(b_list, dtype=float) - np.array(a_list, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(nboot, len(d)))
    means = d[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 3),
            round(float(np.percentile(means, 97.5)), 3)]


# ------------------------------------------------------------------- loading
def load_base():
    items = {d['task_id']: d for d in rj(BENCH / 'items_full161.jsonl')}
    flags = json.loads((BENCH / 'items_full161.flags.json').read_text(encoding='utf-8'))
    g = flags['groups']
    allids = list(items)
    subs = {
        'n161': allids,
        'n156': [t for t in allids if t not in set(g['pub_io_bug'])],
        'n151': [t for t in allids if t not in (set(g['pub_io_bug']) | set(g['ext_dep_or_spec']))],
        'n148': [t for t in allids if t not in (set(g['pub_io_bug']) | set(g['ext_dep_or_spec'])
                                                | set(g['no_pub_io']))],
    }
    hz = {t for t, d in items.items() if (d.get('n_public_io') or 0) == 0}
    subs['n160'] = [t for t in subs['n161'] if t not in {'HumanEval_51_remove_vowels'}]
    subs['n147'] = [t for t in subs['n148'] if t not in {'HumanEval_51_remove_vowels'}]
    subs['n157'] = [t for t in subs['n161'] if t not in
                    {'HumanEval_79_decimal_to_binary', 'HumanEval_91_is_bored',
                     'HumanEval_101_words_string', 'HumanEval_153_Strongest_Extension'}]
    flagged = sorted(set(g['pub_io_bug']) | set(g['ext_dep_or_spec']) | set(g['no_pub_io']))
    return items, flags, subs, flagged


def mt_rows():
    """mt1024: 3 モデルの phase1 行と hidden マップ。"""
    cfg = {
        '1.5B': ('full161_mt1024_qwen1.5b_20261228.jsonl',
                 'phase2_scores_full161_mt1024_qwen1.5b_20261228.jsonl'),
        '3B': ('full161_mt1024_20261228.jsonl',
               'phase2_scores_full161_mt1024_20261228.jsonl'),
        '7B': ('full161_mt1024_qwen7b_20261228.jsonl',
               'phase2_scores_full161_mt1024_qwen7b_20261228.jsonl'),
    }
    out = {}
    for lab, (a, b) in cfg.items():
        rows = {r['task_id']: r for r in rj(RUNS / a)}
        hid = {d['task_id']: {k: bool(v.get('pass')) for k, v in (d.get('scores') or {}).items()}
               for d in rj(RUNS / b)}
        out[lab] = {'rows': rows, 'hidden': hid}
    return out


def cf_rows():
    cfg = {'gemma': ('phase1_raw_cf_google_gemma-4-26b-a4b-it.jsonl',
                     'phase2_scores_cf_google_gemma-4-26b-a4b-it.jsonl'),
           'gpt-oss': ('phase1_raw_cf_openai_gpt-oss-20b.jsonl',
                       'phase2_scores_cf_openai_gpt-oss-20b.jsonl')}
    out = {}
    for lab, (a, b) in cfg.items():
        rows = {r['task_id']: r for r in rj(CFLIVE / a)}
        hid = {d['task_id']: {k: bool(v.get('pass')) for k, v in (d.get('scores') or {}).items()}
               for d in rj(CFLIVE / b)}
        out[lab] = {'rows': rows, 'hidden': hid}
    return out


# ------------------------------------------------------------------ 条件構築
def build_conditions(base_items, mt, cf):
    """{cond_name: {task_id: bool}} と補助情報。"""
    cond, meta = {}, {}

    for lab in ('1.5B', '3B', '7B'):
        rows = mt[lab]['rows']
        hid = mt[lab]['hidden']
        A, B5, B8, O8 = {}, {}, {}, {}
        for t, r in rows.items():
            sl = sorted(r['slots'], key=lambda s: int(s['slot']))
            A[t] = bool(hid[t].get('0'))
            ch5 = select_b([c for c in sl if int(c['slot']) < 5])
            ch8 = select_b([c for c in sl if int(c['slot']) < 8])
            B5[t] = bool(ch5 and hid[t].get(str(ch5['slot'])))
            B8[t] = bool(ch8 and hid[t].get(str(ch8['slot'])))
            O8[t] = any(hid[t].get(str(c['slot'])) for c in sl)
        cond['mt%s_A' % lab] = A
        cond['mt%s_B1@5' % lab] = B5
        cond['mt%s_B1@8' % lab] = B8
        cond['mt%s_O@8' % lab] = O8
        meta['mt%s' % lab] = {'n_slots': 8, 'temperature_slot0': 0.0,
                              'temp_other_slots': sorted({c.get('temperature') for r in rows.values()
                                                          for c in r['slots'] if int(c['slot']) > 0})}

    for lab in ('gemma', 'gpt-oss'):
        rows = cf[lab]['rows']
        hid = cf[lab]['hidden']
        S, H, O = {}, {}, {}
        for t, r in rows.items():
            sl = sorted(r['slots'], key=lambda s: int(s['slot']))
            S[t] = bool(hid[t].get('0'))
            ch = select_b(sl)
            H[t] = bool(ch and hid[t].get(str(ch['slot'])))
            O[t] = any(hid[t].get(str(c['slot'])) for c in sl)
        cond['cf_%s_single' % lab] = S
        cond['cf_%s_harness' % lab] = H
        cond['cf_%s_oracle' % lab] = O
        meta['cf_%s' % lab] = {'km_max': 5, 'temperature_slot0': 0.0}

    sa = {d['task_id']: d for d in rj(HCMP / 'scores_aider.jsonl')}
    so = {d['task_id']: d for d in rj(HCMP / 'scores_opencode.jsonl')}
    cond['aider'] = {t: bool(d['scores']['0']['pass']) for t, d in sa.items()}
    cond['opencode'] = {t: bool(d['scores']['0']['pass']) for t, d in so.items()}
    meta['aider'] = {'temperature': None, 'seed': None, 'edit_format': 'whole'}
    meta['opencode'] = {'temperature': None, 'seed': None, 'edit_format': 'agent-edit(tool call)'}
    return cond, meta


COND_LABEL = {
    'mt1.5B_A': 'mt1024 1.5B A(slot0)', 'mt1.5B_B1@5': 'mt1024 1.5B B1@5',
    'mt1.5B_B1@8': 'mt1024 1.5B B1@8', 'mt1.5B_O@8': 'mt1024 1.5B Oracle@8',
    'mt3B_A': 'mt1024 3B A(slot0)', 'mt3B_B1@5': 'mt1024 3B B1@5',
    'mt3B_B1@8': 'mt1024 3B B1@8', 'mt3B_O@8': 'mt1024 3B Oracle@8',
    'mt7B_A': 'mt1024 7B A(slot0)', 'mt7B_B1@5': 'mt1024 7B B1@5',
    'mt7B_B1@8': 'mt1024 7B B1@8', 'mt7B_O@8': 'mt1024 7B Oracle@8',
    'cf_gemma_single': 'cf_live gemma single', 'cf_gemma_harness': 'cf_live gemma harness(k5)',
    'cf_gemma_oracle': 'cf_live gemma Oracle@<=5',
    'cf_gpt-oss_single': 'cf_live gpt-oss single', 'cf_gpt-oss_harness': 'cf_live gpt-oss harness(k5)',
    'cf_gpt-oss_oracle': 'cf_live gpt-oss Oracle@<=5',
    'aider': 'Aider 0.86.2 (3B)', 'opencode': 'OpenCode 1.19.6 (3B)',
}
PRIMARY = ['mt1.5B_A', 'mt1.5B_B1@5', 'mt1.5B_B1@8', 'mt1.5B_O@8',
           'mt3B_A', 'mt3B_B1@5', 'mt3B_B1@8', 'mt3B_O@8',
           'mt7B_A', 'mt7B_B1@5', 'mt7B_B1@8', 'mt7B_O@8',
           'cf_gemma_single', 'cf_gemma_harness', 'cf_gemma_oracle',
           'cf_gpt-oss_single', 'cf_gpt-oss_harness', 'cf_gpt-oss_oracle',
           'aider', 'opencode']


def accuracy_table(cond, subs, meta):
    out = {}
    for name in PRIMARY:
        per = {}
        for sname, tids in subs.items():
            k = sum(1 for t in tids if cond[name].get(t))
            n = len(tids)
            lo, hi = wilson(k, n)
            per[sname] = {'k': k, 'n': n, 'rate': round(k / n, 4),
                          'wilson_lo': round(100 * lo, 2), 'wilson_hi': round(100 * hi, 2),
                          'pct': round(100 * k / n, 1)}
        out[name] = {'label': COND_LABEL.get(name, name), 'subsets': per}
    return out


FAMILIES = {
    'F1_same_model_harness_gap': [
        ('mt3B_A', 'aider'), ('mt3B_B1@5', 'aider'), ('mt3B_B1@8', 'aider'),
        ('mt3B_A', 'opencode'), ('aider', 'opencode')],
    'F2_harness_uplift_within_model': [
        ('mt1.5B_A', 'mt1.5B_B1@5'), ('mt1.5B_A', 'mt1.5B_B1@8'), ('mt1.5B_B1@5', 'mt1.5B_B1@8'),
        ('mt3B_A', 'mt3B_B1@5'), ('mt3B_A', 'mt3B_B1@8'), ('mt3B_B1@5', 'mt3B_B1@8'),
        ('mt7B_A', 'mt7B_B1@5'), ('mt7B_A', 'mt7B_B1@8'), ('mt7B_B1@5', 'mt7B_B1@8'),
        ('cf_gemma_single', 'cf_gemma_harness'), ('cf_gpt-oss_single', 'cf_gpt-oss_harness')],
    'F3_scale_and_api': [
        ('mt3B_B1@8', 'mt7B_A'), ('mt1.5B_B1@8', 'mt3B_A'),
        ('cf_gemma_harness', 'mt1.5B_B1@8'), ('cf_gemma_harness', 'mt3B_B1@8'),
        ('cf_gemma_harness', 'mt7B_B1@8'),
        ('cf_gpt-oss_harness', 'mt1.5B_B1@8'), ('cf_gpt-oss_harness', 'mt3B_B1@8'),
        ('cf_gpt-oss_harness', 'mt7B_B1@8'),
        ('cf_gemma_single', 'mt7B_A'), ('cf_gpt-oss_single', 'mt7B_A'),
        ('cf_gemma_single', 'cf_gpt-oss_single'),
        ('cf_gemma_harness', 'cf_gpt-oss_harness'),
        ('cf_gemma_harness', 'aider'), ('cf_gpt-oss_harness', 'aider')],
}


def run_families(cond, subs):
    out = {}
    for fam, pairs in FAMILIES.items():
        fam_res = {'M': len(pairs), 'subsets': {}}
        for sname in ('n148', 'n161'):
            tids = subs[sname]
            res = {}
            for a, b in pairs:
                key = '%s vs %s' % (a, b)
                res[key] = paired_stats(cond[a], cond[b], tids)
            adj = holm([(k, v['mcnemar_p_two_sided']) for k, v in res.items()])
            for k in res:
                res[k]['holm_p'] = float(adj[k])
                res[k]['p_raw'] = float(res[k]['mcnemar_p_two_sided'])
            fam_res['subsets'][sname] = res
        out[fam] = fam_res
    return out


def oracle_unions(cond, subs):
    out = {}
    groups = {
        'mt_3B_union_7B_B1@8': ['mt3B_B1@8', 'mt7B_B1@8'],
        'mt_all_three_B1@8': ['mt1.5B_B1@8', 'mt3B_B1@8', 'mt7B_B1@8'],
        'cf_both_harness': ['cf_gemma_harness', 'cf_gpt-oss_harness'],
        'all_5_models_harness': ['mt1.5B_B1@8', 'mt3B_B1@8', 'mt7B_B1@8',
                                 'cf_gemma_harness', 'cf_gpt-oss_harness'],
        'all_5_plus_aider': ['mt1.5B_B1@8', 'mt3B_B1@8', 'mt7B_B1@8',
                             'cf_gemma_harness', 'cf_gpt-oss_harness', 'aider'],
    }
    for gname, members in groups.items():
        rec = {}
        for sname in ('n161', 'n148'):
            tids = subs[sname]
            hit = [t for t in tids if any(cond[m].get(t) for m in members)]
            miss = [t for t in tids if t not in hit]
            rec[sname] = {'k': len(hit), 'n': len(tids), 'rate': round(len(hit) / len(tids), 4),
                          'all_fail_tasks': miss}
        out[gname] = {'members': members, **rec}
    return out


def tok_lat(cond, mt, cf, subs):
    """条件ごとのトークン・レイテンシ（n=161 実測、k ごとの累積）。"""
    out = {}
    tids = subs['n161']

    for lab in ('1.5B', '3B', '7B'):
        rows, hid = mt[lab]['rows'], mt[lab]['hidden']
        for kmax, key in ((1, 'A'), (5, 'B1@5'), (8, 'B1@8')):
            tot_in = tot_out = 0
            lat = []
            for t in tids:
                r = rows[t]
                sl = sorted(r['slots'], key=lambda s: int(s['slot']))[:kmax]
                for c in sl:
                    tot_in += int(c.get('prompt_tokens') or 0)
                    tot_out += int(c.get('completion_tokens') or 0)
                lat.append(sum(float(c.get('elapsed_s') or 0) for c in sl))
            out['mt%s_%s' % (lab, key)] = {'prompt_tokens': tot_in, 'completion_tokens': tot_out,
                                           'total_tokens': tot_in + tot_out,
                                           'latency_sum_s': round(sum(lat), 1),
                                           'latency_per_task_s': round(sum(lat) / len(tids), 3),
                                           'slots_per_task': kmax}

    # cf_live
    rows = rj(CFLIVE / 'slots_raw.jsonl')
    by_model = {}
    for r in rows:
        by_model.setdefault(r['model_requested'], []).append(r)
    for lab, slug in (('gemma', '@cf/google/gemma-4-26b-a4b-it'),
                      ('gpt-oss', '@cf/openai/gpt-oss-20b')):
        rs = by_model[slug]
        for key, sel in (('single', lambda r: int(r['slot']) == 0),
                         ('harness', lambda r: True)):
            sub = [r for r in rs if sel(r)]
            tin = sum(int(r.get('prompt_tokens') or 0) for r in sub)
            tout = sum(int(r.get('completion_tokens') or 0) for r in sub)
            lat = {}
            for r in sub:
                lat.setdefault(r['task_id'], 0.0)
                lat[r['task_id']] += float(r.get('elapsed_s') or 0)
            out['cf_%s_%s' % (lab, key)] = {
                'prompt_tokens': tin, 'completion_tokens': tout, 'total_tokens': tin + tout,
                'n_calls': len(sub),
                'latency_sum_s': round(sum(lat.values()), 1),
                'latency_per_task_s': round(sum(lat.values()) / 161, 3),
                'neurons': round(sum(float(r.get('est_neurons') or 0) for r in sub), 2)}

    tc = json.loads((HCMP / 'tokens_corrected.json').read_text(encoding='utf-8'))
    ap = tc['aider']['per_task']
    aid_rows = {r['task_id']: r for r in rj(HCMP / 'aider_qwen3b_full161_20261229.jsonl')}
    out['aider'] = {
        'prompt_tokens': tc['aider']['sent_sum'], 'completion_tokens': tc['aider']['received_sum'],
        'total_tokens': tc['aider']['total_sum'], 'n_calls': 161,
        'latency_sum_s': round(sum(float(r.get('api_elapsed_s') or 0) for r in aid_rows.values()), 1),
        'latency_per_task_s': round(sum(float(r.get('api_elapsed_s') or 0)
                                        for r in aid_rows.values()) / 161, 3),
        'wall_sum_s': round(sum(float(r.get('wall_sec_item') or 0)
                                for r in aid_rows.values()), 1),
        'wall_per_task_s': round(sum(float(r.get('wall_sec_item') or 0)
                                     for r in aid_rows.values()) / 161, 3),
        'token_source': 'tokens_corrected.aider (sent/received)'}
    oc = {r['task_id']: r for r in rj(HCMP / 'opencode_qwen3b_full161_20261229.jsonl')}
    lstep = tc['opencode']['per_task']
    out['opencode'] = {
        'prompt_tokens': None, 'completion_tokens': None, 'total_tokens': None,
        'last_step_total_sum': sum(v['last_step_total'] for v in lstep.values()),
        'last_step_total_median': statistics.median([v['last_step_total'] for v in lstep.values()]),
        'last_step_total_n': len(lstep),
        'n_calls': 322,
        'latency_sum_s': round(sum(float(r.get('api_elapsed_s') or 0) for r in oc.values()), 1),
        'latency_per_task_s': round(sum(float(r.get('api_elapsed_s') or 0)
                                        for r in oc.values()) / 161, 3),
        'wall_sum_s': round(sum(float(r.get('wall_sec_item') or 0) for r in oc.values()), 1),
        'wall_per_task_s': round(sum(float(r.get('wall_sec_item') or 0)
                                     for r in oc.values()) / 161, 3),
        'token_source': 'tokens_corrected.opencode.last_step (下限値のみ; 全ステップ合計は欠測)'}

    # 効率指標（正答数で割る）
    for k, v in out.items():
        cname = {'mt1.5B_A': 'mt1.5B_A', 'mt1.5B_B1@5': 'mt1.5B_B1@5',
                 'mt1.5B_B1@8': 'mt1.5B_B1@8', 'mt3B_A': 'mt3B_A',
                 'mt3B_B1@5': 'mt3B_B1@5', 'mt3B_B1@8': 'mt3B_B1@8',
                 'mt7B_A': 'mt7B_A', 'mt7B_B1@5': 'mt7B_B1@5', 'mt7B_B1@8': 'mt7B_B1@8',
                 'cf_gemma_single': 'cf_gemma_single', 'cf_gemma_harness': 'cf_gemma_harness',
                 'cf_gpt-oss_single': 'cf_gpt-oss_single', 'cf_gpt-oss_harness': 'cf_gpt-oss_harness',
                 'aider': 'aider', 'opencode': 'opencode'}.get(k)
        if cname is None:
            continue
        correct = sum(1 for t in tids if cond[cname].get(t))
        tot = v.get('total_tokens')
        v['correct_n161'] = correct
        if tot:
            v['tokens_per_correct'] = round(tot / correct, 1) if correct else None
            v['correct_per_10k_tokens'] = round(10000 * correct / tot, 2)
    return out


def _logcomb(n, k):
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _hyper(a, b, c, d):
    n = a + b + c + d
    return math.exp(_logcomb(a + b, a) + _logcomb(c + d, c) - _logcomb(n, a + c))


def fisher_two_sided(tp, fp, fn, tn):
    p_obs = _hyper(tp, fp, fn, tn)
    tot = 0.0
    n = tp + fp + fn + tn
    for a in range(0, n + 1):
        b = tp + fp - a
        c = tp + fn - a
        d = n - a - b - c
        if b < 0 or c < 0 or d < 0:
            continue
        p = _hyper(a, b, c, d)
        if p <= p_obs * 1.0000001:
            tot += p
    return min(1.0, tot)


def _diag_cells(pub, hid):
    tp = fp = fn = tn = 0
    for t, p in pub.items():
        h = bool(hid.get(t))
        if p and h:
            tp += 1
        elif p and not h:
            fp += 1
        elif (not p) and h:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def _diag_summary(tp, fp, fn, tn):
    ppv = tp / (tp + fp) if tp + fp else None
    npv = tn / (tn + fn) if tn + fn else None
    sens = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    orr = (tp * tn) / (fp * fn) if fp * fn else None
    return {'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
            'PPV': None if ppv is None else round(ppv, 4),
            'NPV': None if npv is None else round(npv, 4),
            'Sensitivity': None if sens is None else round(sens, 4),
            'Specificity': None if spec is None else round(spec, 4),
            'OR': None if orr is None else round(orr, 3),
            'fisher_p_two_sided': float(fisher_two_sided(tp, fp, fn, tn)),
            'FP_rate': None if ppv is None else round(1 - ppv, 4)}


def filter_diag(mt, cf):
    """slot 0 の公開 IO フィルタ診断能（全条件で同じ定義）。"""
    out = {}
    for lab in ('1.5B', '3B', '7B'):
        rows, hid = mt[lab]['rows'], mt[lab]['hidden']
        pub = {}
        for t, r in rows.items():
            s0 = sorted(r['slots'], key=lambda s: int(s['slot']))[0]
            pub[t] = (s0.get('public_verdict') == 'pass' and s0.get('public_n_tot', 0) > 0)
        hid0 = {t: bool(hid[t].get('0')) for t in rows}
        out['mt%s_slot0' % lab] = _diag_summary(*_diag_cells(pub, hid0))
    for lab in ('gemma', 'gpt-oss'):
        rows, hid = cf[lab]['rows'], cf[lab]['hidden']
        pub = {}
        for t, r in rows.items():
            s0 = sorted(r['slots'], key=lambda s: int(s['slot']))[0]
            pub[t] = (s0.get('public_verdict') == 'pass' and s0.get('public_n_tot', 0) > 0)
        hid0 = {t: bool(hid[t].get('0')) for t in rows}
        out['cf_%s_slot0' % lab] = _diag_summary(*_diag_cells(pub, hid0))
    for h, f, sf in (('aider', 'aider_qwen3b_full161_20261229.jsonl', 'scores_aider.jsonl'),
                     ('opencode', 'opencode_qwen3b_full161_20261229.jsonl', 'scores_opencode.jsonl')):
        rows = {r['task_id']: r for r in rj(HCMP / f)}
        sa = {d['task_id']: d for d in rj(HCMP / sf)}
        pub = {t: bool(r.get('pub_pass')) for t, r in rows.items() if r.get('pub_n_tot')}
        hid0 = {t: bool(sa[t]['scores']['0']['pass']) for t in rows}
        out['%s_slot0' % h] = _diag_summary(*_diag_cells(pub, hid0))
    return out


def early_stop(mt):
    """早期停止の削減（cf_live は実測、mt1024 は公開 IO によるシミュレーション）。"""
    out = {}
    rows = rj(CFLIVE / 'slots_raw.jsonl')
    out['cf_live'] = {'full_grid_calls': 161 * 5 * 2, 'actual_calls': len(rows),
                      'saved': 161 * 5 * 2 - len(rows),
                      'saved_ratio': round(1 - len(rows) / (161 * 5 * 2), 4)}
    for lab in ('1.5B', '3B', '7B'):
        rws = mt[lab]['rows']
        calls = 0
        wall_full = wall_stop = 0.0
        for t, r in rws.items():
            sl = sorted(r['slots'], key=lambda s: int(s['slot']))
            wall_full += sum(float(c.get('elapsed_s') or 0) for c in sl)
            used = 0
            for c in sl:
                used += 1
                wall_stop += float(c.get('elapsed_s') or 0)
                if c.get('public_verdict') == 'pass' and c.get('public_n_tot', 0) > 0:
                    break
            calls += used
        full = 161 * 8
        out['mt%s' % lab] = {'full_grid_calls': full, 'sim_calls_with_early_stop': calls,
                             'saved': full - calls,
                             'saved_ratio': round(1 - calls / full, 4),
                             'wall_full_s': round(wall_full, 1),
                             'wall_stop_s': round(wall_stop, 1),
                             'wall_saved_ratio': round(1 - wall_stop / wall_full, 4) if wall_full else None}
    return out


def latency_pairs(cond, mt, cf, subs):
    """Family 4: タスク単位のペア化レイテンシ（Wilcoxon 符号順位 + 符号検定）。"""
    from scipy import stats

    def wsr(a, b):
        d = [y - x for x, y in zip(a, b)]
        nz = [x for x in d if x != 0]
        wins = sum(1 for x in d if x > 0)
        losses = sum(1 for x in d if x < 0)
        p_sign = stats.binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0
        try:
            w = stats.wilcoxon(a, b, alternative='two-sided', zero_method='wilcox')
            wp = float(w.pvalue)
        except Exception:
            wp = None
        return {'median_a': round(statistics.median(a), 3), 'median_b': round(statistics.median(b), 3),
                'sign_wins_b_slower': wins, 'sign_losses_b_slower': losses,
                'sign_p_two_sided': float(p_sign),
                'wilcoxon_p_two_sided': None if wp is None else float(wp),
                'boot_ci95_mean_diff': bootstrap_diff_ci(a, b)}

    tids = subs['n161']
    out = {}
    rows3 = mt['3B']['rows']
    aid = {r['task_id']: r for r in rj(HCMP / 'aider_qwen3b_full161_20261229.jsonl')}
    mt3_slot0 = [float(rows3[t]['slots'][0].get('elapsed_s') or 0) for t in tids]
    mt3_all8 = [sum(float(c.get('elapsed_s') or 0) for c in rows3[t]['slots']) for t in tids]
    aid_api = [float(aid[t].get('api_elapsed_s') or 0) for t in tids]
    aid_wall = [float(aid[t].get('wall_sec_item') or 0) for t in tids]
    out['mt3B_A_pure_vs_aider_api'] = wsr(mt3_slot0, aid_api)
    out['mt3B_A_wall_vs_aider_wall'] = wsr(mt3_slot0, aid_wall)
    rows7 = mt['7B']['rows']
    mt7_slot0 = [float(rows7[t]['slots'][0].get('elapsed_s') or 0) for t in tids]
    out['mt3B_B1at8_allslots_vs_7B_A'] = wsr(mt3_all8, mt7_slot0)
    cfrows = rj(CFLIVE / 'slots_raw.jsonl')
    g = {r['task_id']: float(r.get('elapsed_s') or 0) for r in cfrows
         if r['model_requested'] == '@cf/google/gemma-4-26b-a4b-it' and int(r['slot']) == 0}
    o = {r['task_id']: float(r.get('elapsed_s') or 0) for r in cfrows
         if r['model_requested'] == '@cf/openai/gpt-oss-20b' and int(r['slot']) == 0}
    out['cf_gemma_slot0_vs_gptoss_slot0'] = wsr([g[t] for t in tids], [o[t] for t in tids])
    return out


def task_level_tables(cond, mt, cf, subs, items):
    """不一致タスク一覧 + diff_tier 別正答率。"""
    out = {}
    tids = subs['n161']
    aid = {r['task_id']: r for r in rj(HCMP / 'aider_qwen3b_full161_20261229.jsonl')}
    mismatch = []
    for t in tids:
        a = cond['mt3B_A'].get(t, False)
        b = cond['aider'].get(t, False)
        if a != b:
            mismatch.append({
                'task_id': t, 'tier': items[t].get('diff_tier'),
                'mt3B_A': a, 'aider': b,
                'aider_error': aid[t].get('error_type'),
                'mt3B_B1@8': cond['mt3B_B1@8'].get(t),
                'mt7B_A': cond['mt7B_A'].get(t),
                'cf_gemma_single': cond['cf_gemma_single'].get(t),
                'cf_gpt-oss_single': cond['cf_gpt-oss_single'].get(t),
                'mt1.5B_A': cond['mt1.5B_A'].get(t)})
    out['mismatch_mt3B_A_vs_aider'] = mismatch

    tiers = sorted({items[t].get('diff_tier') for t in tids})
    tier_tab = {}
    for name in ('mt1.5B_A', 'mt1.5B_B1@8', 'mt3B_A', 'mt3B_B1@8', 'mt7B_A', 'mt7B_B1@8',
                 'cf_gemma_single', 'cf_gemma_harness', 'cf_gpt-oss_single', 'cf_gpt-oss_harness',
                 'aider', 'opencode'):
        row = {}
        for tier in tiers:
            sub = [t for t in tids if items[t].get('diff_tier') == tier]
            k = sum(1 for t in sub if cond[name].get(t))
            row[tier] = {'k': k, 'n': len(sub), 'rate': round(k / len(sub), 4) if sub else None}
        tier_tab[name] = row
    out['by_diff_tier_n161'] = tier_tab

    # プレースホルダ 4 問 + HE39
    watch = ['HumanEval_79_decimal_to_binary', 'HumanEval_91_is_bored',
             'HumanEval_101_words_string', 'HumanEval_153_Strongest_Extension',
             'HumanEval_39_prime_fib', 'HumanEval_116_sort_array', 'HumanEval_148_bf',
             'HumanEval_51_remove_vowels', 'HumanEval_95_check_dict_case']
    wt = {}
    for t in watch:
        wt[t] = {name: bool(cond[name].get(t)) for name in
                 ('mt1.5B_A', 'mt1.5B_B1@8', 'mt3B_A', 'mt3B_B1@8', 'mt7B_A', 'mt7B_B1@8',
                  'cf_gemma_single', 'cf_gemma_harness', 'cf_gpt-oss_single', 'cf_gpt-oss_harness',
                  'aider', 'opencode')}
        wt[t]['aider_error'] = aid[t].get('error_type')
    out['watch_tasks'] = wt
    return out


def main():
    t0 = time.time()
    items, flags, subs, flagged = load_base()
    mt = mt_rows()
    cf = cf_rows()
    cond, meta = build_conditions(items, mt, cf)
    acc = accuracy_table(cond, subs, meta)
    fam = run_families(cond, subs)
    orc = oracle_unions(cond, subs)
    tl = tok_lat(cond, mt, cf, subs)
    fd = filter_diag(mt, cf)
    es = early_stop(mt)
    lat = latency_pairs(cond, mt, cf, subs)
    tsk = task_level_tables(cond, mt, cf, subs, items)

    doc = {
        'meta': {'generated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                 'script': 'run_full_cmp.py', 'api_calls': 0,
                 'subsets': {k: len(v) for k, v in subs.items()},
                 'flagged_13': flagged,
                 'definitions': {
                     'mt1024_A': 'slot 0 hidden pass',
                     'mt1024_B1@5': 'select_b over slots 0..4 -> hidden pass',
                     'mt1024_B1@8': 'select_b over slots 0..7 -> hidden pass',
                     'mt1024_O@8': 'any slot hidden pass (oracle over 8)',
                     'cf_single': 'slot 0 hidden pass',
                     'cf_harness': 'select_b over all recorded slots (early-stop, k<=5)',
                     'cf_oracle': 'any recorded slot hidden pass',
                     'aider/opencode': 'hidden pass of delivered code (scores_*.jsonl slot 0)',
                     'temperature': 'mt1024/cf slot0 = 0.0; aider/opencode = null (llama-server default 0.8)',
                     'gemma_harness_n161': 'select_b 正本 = 145 (代替 slot0 フォールバック = 146, 差は HumanEval_116_sort_array)',
                     'opencode_tokens': 'tokens_corrected.json 最終ステップ total のみ（下限）。全ステップ合計は欠測 N/A',
                     'aider_tokens': 'tokens_corrected.json sent + received = 169340（llama-server ログ由来の旧値 179633 は不使用）'},
                 'notes': ['n_hidden==0 のタスクは HumanEval_51_remove_vowels の 1 件（全 7 条件で同一）。',
                           'OpenCode の唯一の隠し通過は同タスクの空関数素通り。']},
        'condition_meta': meta,
        'accuracy': acc,
        'families': fam,
        'oracle_unions': orc,
        'tokens_latency': tl,
        'filter_diag_slot0': fd,
        'early_stop': es,
        'latency_pairs': lat,
        'task_level': tsk,
        'subsets_members': {k: v for k, v in subs.items() if k in ('n148', 'n157', 'n160', 'n147')},
    }
    (HERE / 'master_summary.json').write_text(
        json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    print('wrote master_summary.json', round(time.time() - t0, 1), 's')

    # 画面サマリ
    for name in PRIMARY:
        s148 = acc[name]['subsets']['n148']
        s161 = acc[name]['subsets']['n161']
        print('%-26s n148 %3d/%d (%.1f%%)  n161 %3d/%d (%.1f%%)'
              % (name, s148['k'], s148['n'], s148['pct'], s161['k'], s161['n'], s161['pct']))


if __name__ == '__main__':
    main()
