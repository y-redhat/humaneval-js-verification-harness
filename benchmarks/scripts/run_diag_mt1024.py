"""run_diag_mt1024.py — mt1024 Phase 0 ログのみを使う GPU ゼロ・オフライン診断 (単一エントリポイント).

    python run_diag_mt1024.py            # すべて実行 (.json / .csv / .png / REPORT 生成は別スクリプト)

出力 (このフォルダ内のみ):
    diag_summary.json            ... 全数値（基準値・K カーブ・McNemar・衛生・E4a）
    k_curve_all_models.csv       ... K=1..8 x 3model x 3subset x ON/OFF のフラット表
    discrimination_failures_3b.json ... 8 問解剖 + 7B 2 問 + 1.5B サマリ（diag_failures が生成）
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from diag_core import (EXPECTED_N161, FROZEN_SHA, HERE, MODELS, ORDER, ROOT, RUNS,
                       dist, hidden_pass, io_first, load_flags, load_model,
                       mcnemar_exact, select_b, sha256_file, subsets)

KMAX = 8
SLOTS = 8


# --------------------------------------------------------------- 1. 基準値アサート
def assert_baselines(D):
    print('=' * 78)
    print('[1] 基準値アサート (n=161, H0_PHASE0_MT1024.md)')
    print('=' * 78)
    ok_all = True
    got = {}
    for m in ORDER:
        rows, scores = D[m]['rows'], D[m]['scores']
        A = sum(1 for r in rows if hidden_pass(scores[r['task_id']], 0))
        b5 = sum(1 for r in rows if hidden_pass(scores[r['task_id']],
                                                select_b(r['slots'][:5])['slot']))
        b8 = sum(1 for r in rows if hidden_pass(scores[r['task_id']],
                                                select_b(r['slots'][:8])['slot']))
        o8 = sum(1 for r in rows if any(hidden_pass(scores[r['task_id']], s)
                                        for s in range(8)))
        got[m] = {'A': A, 'B1@5': b5, 'B1@8': b8, 'Oracle@8': o8, 'n': len(rows)}
        exp = EXPECTED_N161[m]
        for k in ('A', 'B1@5', 'B1@8', 'Oracle@8'):
            if got[m][k] != exp[k][0]:
                ok_all = False
                print(f'  !! MISMATCH {m} {k}: got {got[m][k]} expected {exp[k][0]}')
        print(f'  {m:5s} n={len(rows)} A={A}/161={A/161:.4f} B1@5={b5} B1@8={b8} '
              f'Oracle@8={o8}  -> {"OK" if ok_all else "CHECK"}')
    print(f'  基準値一致: {"ALL OK" if ok_all else "MISMATCH あり"}')
    return got, ok_all


# --------------------------------------------------------------- 2. K=1..8 カーブ
def k_curve(rows, scores, banned):
    """subset ごと / k ごと / early-stop ON・OFF の集計。"""
    out = {}
    for sname, bad in banned.items():
        rr = [r for r in rows if r['task_id'] not in bad]
        n = len(rr)
        rows_k = {}
        for k in range(1, KMAX + 1):
            off_t, on_t, off_ct, on_ct = [], [], [], []
            off_pt, on_pt = [], []
            b1_c = io_c = orc = 0
            agree = 0
            fp_num = fp_den = 0
            sel_miss = 0          # 選択が外した（B1 は FAIL だが oracle@k は PASS）
            pubfail_hiddenpass = 0  # 選択スロットが公開 FAIL だが隠しは PASS（偽陰性）
            gens_used_on = []
            tps_vals = []
            for r in rr:
                sc = scores[r['task_id']]
                sl = r['slots'][:k]
                ch = select_b(sl)
                fsl = io_first(sl)
                b1ok = hidden_pass(sc, ch['slot'])
                iook = hidden_pass(sc, fsl['slot']) if fsl else False
                ok_oracle = any(hidden_pass(sc, s) for s in range(k))
                b1_c += b1ok
                io_c += iook
                orc += ok_oracle
                if fsl is not None and fsl['slot'] == ch['slot']:
                    agree += 1
                sel_pass = ch.get('public_verdict') == 'pass'
                if sel_pass:
                    fp_den += 1
                    if not b1ok:
                        fp_num += 1
                elif b1ok:
                    pubfail_hiddenpass += 1
                if ok_oracle and not b1ok:
                    sel_miss += 1
                # --- 時間 / トークン (early-stop OFF: k 本すべて生成) ---
                off_t.append(sum(s['elapsed_s'] for s in sl))
                off_ct.append(sum(s['completion_tokens'] for s in sl))
                off_pt.append(sum(s['prompt_tokens'] for s in sl))
                tps_vals.extend(s['tps'] for s in sl if s.get('tps'))
                # --- early-stop ON: 最初の公開 IO 全通過スロットで停止 ---
                stop_i = k - 1
                for i, s in enumerate(sl):
                    if s.get('public_verdict') == 'pass' and s.get('public_n_tot', 0) > 0:
                        stop_i = i
                        break
                used = sl[:stop_i + 1]
                gens_used_on.append(len(used))
                on_t.append(sum(s['elapsed_s'] for s in used))
                on_ct.append(sum(s['completion_tokens'] for s in used))
                on_pt.append(sum(s['prompt_tokens'] for s in used))
            rows_k[str(k)] = {
                'n': n,
                'B1_pass_n': b1_c, 'B1_pass_rate': round(b1_c / n, 4),
                'io_first_pass_n': io_c, 'io_first_pass_rate': round(io_c / n, 4),
                'B1_eq_io_first_n': agree,
                'Oracle_pass_n': orc, 'Oracle_pass_rate': round(orc / n, 4),
                'selection_gain_vs_oracle': orc - b1_c,
                'FP_num': fp_num, 'FP_den': fp_den,
                'FP_rate': round(fp_num / fp_den, 4) if fp_den else None,
                'selection_miss_n': sel_miss,          # FN(選別漏れ): B1 FAIL & oracle PASS
                'pub_fail_hidden_pass_n': pubfail_hiddenpass,
                'sel_eff_B1_over_Oracle': round(b1_c / orc, 4) if orc else None,
                'OFF_time_s': dist(off_t), 'ON_time_s': dist(on_t),
                'OFF_completion_tokens': dist(off_ct), 'ON_completion_tokens': dist(on_ct),
                'OFF_prompt_tokens': dist(off_pt), 'ON_prompt_tokens': dist(on_pt),
                'ON_avg_gens': round(sum(gens_used_on) / n, 3),
                'OFF_avg_gens': float(k),
                'tps': dist(tps_vals),
            }
        out[sname] = rows_k
    return out


# --------------------------------------------------------------- 3. ペア比較
def paired_compare(rows_a, sc_a, rows_b, sc_b, slot_fn_a, slot_fn_b, label_a, label_b):
    """不一致ペア (b, c) と両側 exact McNemar p。"""
    ma = {r['task_id']: r for r in rows_a}
    mb = {r['task_id']: r for r in rows_b}
    tids = sorted(set(ma) & set(mb))
    b = c = n1 = n2 = 0
    for t in tids:
        sa = slot_fn_a(ma[t])
        sb = slot_fn_b(mb[t])
        oa = hidden_pass(sc_a[t], sa) if sa is not None else False
        ob = hidden_pass(sc_b[t], sb) if sb is not None else False
        n1 += oa
        n2 += ob
        if oa and not ob:
            b += 1
        elif ob and not oa:
            c += 1
    n = len(tids)
    return {
        'n': n, 'label_a': label_a, 'label_b': label_b,
        'a_pass_n': n1, 'a_rate': round(n1 / n, 4),
        'b_pass_n': n2, 'b_rate': round(n2 / n, 4),
        'discordant_a_only': b, 'discordant_b_only': c,
        'mcnemar_p_two_sided': round(mcnemar_exact(b, c), 6),
    }


# --------------------------------------------------------------- 4. 衛生確認
def hygiene(D):
    out = {}
    for m in ORDER:
        rows = D[m]['rows']
        acc = {'slots_total': 0, 'finish_reason_length': 0, 'finish_reason_stop': 0,
               'repeat_loop_detected': 0, 'n_ctx_budget_clipped': 0,
               'stop_reason': {}, 'lp_source': {},
               'lp_invalid_slots': 0, 'lp_invalid_tokens': 0,
               'n_lp_ne_completion': 0, 'n_lp_eq_completion': 0,
               'nonfinite_lp_slots': 0, 'lp_text_mismatch': 0,
               'truncated': 0, 'continued_rounds_gt0': 0,
               'nondeterministic': 0, 'thought_removed': 0}
        for r in rows:
            for s in r['slots']:
                acc['slots_total'] += 1
                fr = s.get('finish_reason')
                acc['finish_reason_length'] += (fr == 'length')
                acc['finish_reason_stop'] += (fr == 'stop')
                acc['repeat_loop_detected'] += bool(s.get('repeat_loop_detected'))
                acc['n_ctx_budget_clipped'] += bool(s.get('n_ctx_budget_clipped'))
                acc['truncated'] += bool(s.get('truncated'))
                sr = str(s.get('stop_reason'))
                acc['stop_reason'][sr] = acc['stop_reason'].get(sr, 0) + 1
                ls = str(s.get('lp_source'))
                acc['lp_source'][ls] = acc['lp_source'].get(ls, 0) + 1
                li = int(s.get('lp_invalid_count') or 0)
                acc['lp_invalid_slots'] += (li > 0)
                acc['lp_invalid_tokens'] += li
                nl, ct = s.get('n_lp_tokens'), s.get('completion_tokens')
                if nl == ct:
                    acc['n_lp_eq_completion'] += 1
                else:
                    acc['n_lp_ne_completion'] += 1
                acc['continued_rounds_gt0'] += int(s.get('continued_rounds') or 0) > 0
                acc['nondeterministic'] += bool(s.get('nondeterministic'))
                acc['thought_removed'] += bool(s.get('thought_removed'))
                for f in ('first_lp', 'mean_lp', 'min_lp'):
                    v = s.get(f)
                    if v is None or not isinstance(v, (int, float)) or v != v:
                        if f == 'first_lp':
                            acc['nonfinite_lp_slots'] += 1
        # wall_sec_item vs elapsed_s sum (pubverify 等の非生成時間を切り分け)
        wt, gens, overhead = [], [], []
        for r in rows:
            g = sum(s['elapsed_s'] for s in r['slots'])
            gens.append(g)
            wt.append(r.get('wall_sec_item') or 0.0)
            overhead.append((r.get('wall_sec_item') or 0.0) - g)
        acc['wall_sec_item'] = dist(wt)
        acc['gen_elapsed_sum_8slots'] = dist(gens)
        acc['non_generation_overhead_s'] = dist(overhead)
        out[m] = acc
    return out


# --------------------------------------------------------------- 5. E4a 再生
def e4a(rows3, sc3, rows7, sc7, banned):
    """3B の公開 IO 未通過（or 棄権）時のみ 7B に委譲する E4a をオフライン再集計。"""
    m3 = {r['task_id']: r for r in rows3}
    m7 = {r['task_id']: r for r in rows7}
    out = {}
    for sname, bad in banned.items():
        tids = sorted(t for t in set(m3) & set(m7) if t not in bad)
        n = len(tids)
        # 3B B1@8
        t3_ok, t3_time, t3_ctok = {}, {}, {}
        for t in tids:
            r = m3[t]
            ch = select_b(r['slots'][:8])
            t3_ok[t] = hidden_pass(sc3[t], ch['slot'])
            t3_time[t] = sum(s['elapsed_s'] for s in r['slots'])
            t3_ctok[t] = sum(s['completion_tokens'] for s in r['slots'])
        # 7B A (slot 0)
        t7_ok = {t: hidden_pass(sc7[t], 0) for t in tids}
        t7_time = {t: m7[t]['slots'][0]['elapsed_s'] for t in tids}
        t7_ptok = {t: m7[t]['slots'][0]['prompt_tokens'] for t in tids}
        t7_ctok = {t: m7[t]['slots'][0]['completion_tokens'] for t in tids}
        # 3B が「公開 IO 全通過の候補なし」= 委譲トリガー
        trig = set()
        for t in tids:
            ch = select_b(m3[t]['slots'][:8])
            if not (ch.get('public_verdict') == 'pass' and ch.get('public_n_tot', 0) > 0):
                trig.add(t)
        acc3 = sum(t3_ok[t] for t in tids)
        acc7 = sum(t7_ok[t] for t in tids)
        acc_e4 = sum(t7_ok[t] if t in trig else t3_ok[t] for t in tids)
        rate = len(trig) / n
        time_e4 = sum(t3_time[t] + (t7_time[t] if t in trig else 0.0) for t in tids)
        # ランダム同率委譲の期待正答（解析的期待値）
        exp_correct = sum(rate * t7_ok[t] + (1 - rate) * t3_ok[t] for t in tids)
        time_rand = sum(t3_time[t] + rate * t7_time[t] for t in tids)
        out[sname] = {
            'n': n,
            'delegate_trigger_n': len(trig), 'delegate_rate': round(rate, 4),
            'all3B_B1at8_pass_n': acc3, 'all3B_rate': round(acc3 / n, 4),
            'E4a_pass_n': acc_e4, 'E4a_rate': round(acc_e4 / n, 4),
            'E4a_delta_vs_all3B': acc_e4 - acc3,
            'random_same_rate_expected_pass': round(exp_correct, 2),
            'random_same_rate_expected_rate': round(exp_correct / n, 4),
            'all7B_A_pass_n': acc7, 'all7B_A_rate': round(acc7 / n, 4),
            'E4a_total_time_s': round(time_e4, 1),
            'E4a_time_per_item': round(time_e4 / n, 3),
            'random_time_per_item': round(time_rand / n, 3),
            'all3B_time_per_item': round(sum(t3_time.values()) / n, 3),
            'all7B_time_per_item': round(sum(t7_time.values()) / n, 3),
            'all7B_prompt_tokens_per_item': round(sum(t7_ptok.values()) / n, 1),
            'all7B_completion_tokens_per_item': round(sum(t7_ctok.values()) / n, 1),
            'all3B_completion_tokens_per_item': round(sum(t3_ctok.values()) / n, 1),
        }
    return out


# --------------------------------------------------------------- 6. 和集合 Oracle
def union_oracle(D, banned):
    out = {}
    for sname, bad in banned.items():
        tids = sorted(set(r['task_id'] for r in D['3B']['rows']) &
                      set(r['task_id'] for r in D['7B']['rows']))
        tids = [t for t in tids if t not in bad]
        n = len(tids)
        o3 = sum(1 for t in tids if any(hidden_pass(D['3B']['scores'][t], s)
                                       for s in range(8)))
        o7 = sum(1 for t in tids if any(hidden_pass(D['7B']['scores'][t], s)
                                       for s in range(8)))
        ou = sum(1 for t in tids if
                 any(hidden_pass(D['3B']['scores'][t], s) for s in range(8)) or
                 any(hidden_pass(D['7B']['scores'][t], s) for s in range(8)))
        o15 = 0
        for t in tids:
            if any(hidden_pass(D['1.5B']['scores'][t], s) for s in range(8)):
                o15 += 1
        out[sname] = {
            'n': n, 'oracle8_1.5B_n': o15, 'oracle8_3B_n': o3, 'oracle8_7B_n': o7,
            'oracle8_union_3B_7B_n': ou, 'oracle8_union_3B_7B_rate': round(ou / n, 4),
            'union_gain_over_3B': ou - o3, 'union_gain_over_7B': ou - o7,
            'both_solve_3B_7B_n': sum(
                1 for t in tids
                if any(hidden_pass(D['3B']['scores'][t], s) for s in range(8))
                and any(hidden_pass(D['7B']['scores'][t], s) for s in range(8))),
        }
    return out


# --------------------------------------------------------------- CSV
def write_csv(curves, path):
    cols = ['model', 'subset', 'k', 'mode', 'n', 'pass_n', 'pass_rate', 'Oracle_pass_n',
            'Oracle_pass_rate', 'FP_num', 'FP_den', 'FP_rate', 'selection_miss_n',
            'pub_fail_hidden_pass_n', 'avg_gens', 'time_mean_s', 'time_median_s',
            'time_p90_s', 'time_total_s', 'completion_tokens_mean',
            'prompt_tokens_mean', 'tps_mean']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for m in ORDER:
            for sname, rk in curves[m].items():
                for k in range(1, KMAX + 1):
                    d = rk[str(k)]
                    for mode in ('OFF', 'ON'):
                        pass_n = d['B1_pass_n'] if mode == 'OFF' else d['io_first_pass_n']
                        w.writerow([m, sname, k, f'early_stop_{mode}', d['n'], pass_n,
                                    round(pass_n / d['n'], 4),
                                    d['Oracle_pass_n'], d['Oracle_pass_rate'],
                                    d['FP_num'], d['FP_den'], d['FP_rate'],
                                    d['selection_miss_n'], d['pub_fail_hidden_pass_n'],
                                    d['OFF_avg_gens'] if mode == 'OFF' else d['ON_avg_gens'],
                                    d[f'{mode}_time_s']['mean'], d[f'{mode}_time_s']['median'],
                                    d[f'{mode}_time_s']['p90'], d[f'{mode}_time_s']['total'],
                                    d[f'{mode}_completion_tokens']['mean'],
                                    d[f'{mode}_prompt_tokens']['mean'], d['tps']['mean']])


def main():
    flags = load_flags()
    banned = subsets(flags)
    D = {}
    shas = {}
    for m in ORDER:
        rows, scores, meta = load_model(m)
        D[m] = {'rows': rows, 'scores': scores, 'meta': meta, 'n': len(rows)}
        shas[m] = {
            'jsonl': MODELS[m]['jsonl'], 'jsonl_sha256': sha256_file(RUNS / MODELS[m]['jsonl']),
            'scores_sha256': sha256_file(RUNS / MODELS[m]['scores']),
            'meta_sha256': sha256_file(RUNS / MODELS[m]['meta']),
            'config_hash': meta['config_hash'], 'tag': meta['tag'],
            'started': meta.get('started'),
            'observability': meta.get('observability'),
        }
        print(f'loaded {m}: {len(rows)} items, config_hash={meta["config_hash"]}')

    frozen = {}
    for fn, pre in FROZEN_SHA.items():
        h = sha256_file(ROOT / fn)
        frozen[fn] = {'sha256': h, 'prefix_expected': pre, 'match': h.startswith(pre)}
        print(f'  {fn}: {h[:16]} match={h.startswith(pre)}')
    scripts = {fn: sha256_file(ROOT / fn) for fn in
               ('phase1.py', 'phase2.py', 'pubverify.js', 'analyze_ablation.py')}

    got, ok_all = assert_baselines(D)

    print('\n[2] K=1..8 カーブ計算 ...')
    curves = {m: k_curve(D[m]['rows'], D[m]['scores'], banned) for m in ORDER}

    print('[3] ペア比較 (McNemar) ...')
    selK = lambda k: (lambda r: select_b(r['slots'][:k])['slot'])
    paired = {}
    for sname, bad in banned.items():
        r3 = [r for r in D['3B']['rows'] if r['task_id'] not in bad]
        r7 = [r for r in D['7B']['rows'] if r['task_id'] not in bad]
        s3 = D['3B']['scores']
        s7 = D['7B']['scores']
        for k in (1, 3, 5, 8):
            key = f'{sname}|3B_B1@{k}_vs_7B_A(slot0)'
            paired[key] = paired_compare(r3, s3, r7, s7, selK(k), lambda r: 0,
                                         f'3B B1@{k}', '7B A slot0')
        paired[f'{sname}|3B_B1@8_vs_7B_B1@8'] = paired_compare(
            r3, s3, r7, s7, selK(8), selK(8), '3B B1@8', '7B B1@8')
        paired[f'{sname}|3B_B1@8_vs_3B_A'] = paired_compare(
            r3, s3, r3, s3, selK(8), lambda r: 0, '3B B1@8', '3B A')

    print('[4] 衛生確認 ...')
    hyg = hygiene(D)
    print('[5] E4a 再生 ...')
    e4 = e4a(D['3B']['rows'], D['3B']['scores'], D['7B']['rows'], D['7B']['scores'], banned)
    uo = union_oracle(D, banned)
    for kk, vv in uo.items():
        print(f"  union {kk}: 3B={vv['oracle8_3B_n']} 7B={vv['oracle8_7B_n']} "
              f"union={vv['oracle8_union_3B_7B_n']}")

    # 3B x K vs 7B A の直接比較（時間比・トークン比・損益分岐 K）
    print('[6] 3B x K vs 7B x1 損益分岐 ...')
    crossover = {}
    t7A = {}
    for sname, bad in banned.items():
        r7 = [r for r in D['7B']['rows'] if r['task_id'] not in bad]
        n7 = len(r7)
        t7A[sname] = {
            'time_mean_s': round(sum(r['slots'][0]['elapsed_s'] for r in r7) / n7, 4),
            'completion_tokens_mean': round(sum(r['slots'][0]['completion_tokens'] for r in r7) / n7, 2),
            'prompt_tokens_mean': round(sum(r['slots'][0]['prompt_tokens'] for r in r7) / n7, 2),
            'pass_n': sum(1 for r in r7 if hidden_pass(D['7B']['scores'][r['task_id']], 0)),
            'n': n7,
        }
        rows = []
        for k in range(1, KMAX + 1):
            for mode in ('OFF', 'ON'):
                tt = curves['3B'][sname][str(k)][f'{mode}_time_s']['mean']
                tc = curves['3B'][sname][str(k)][f'{mode}_completion_tokens']['mean']
                rows.append({
                    'k': k, 'mode': mode,
                    'time_ratio_3B_over_7B_A': round(tt / t7A[sname]['time_mean_s'], 3),
                    'token_ratio_3B_over_7B_A': round(tc / t7A[sname]['completion_tokens_mean'], 3),
                    'pass_gap_3B_minus_7B_A': curves['3B'][sname][str(k)][
                        'B1_pass_n' if mode == 'OFF' else 'io_first_pass_n'] - t7A[sname]['pass_n'],
                })
        crossover[sname] = {'7B_A_baseline': t7A[sname], 'rows': rows}

    summary = {
        'meta': {
            'generated_by': 'diag_mt1024_20261229/run_diag_mt1024.py',
            'scope': 'Phase 0 mt1024 回収ログのみ / GPU ゼロ / 読取専用',
            'n_slots': SLOTS, 'kmax': KMAX,
            'elapsed_s_definition': (
                'phase1.py:388-392 `elapsed_total += time.time()-t0` は urllib の '
                'chat リクエスト往復時間のみ。pubverify(node VM) は含まれない。'),
            'timings_stored_in_jsonl': False,
            'frozen_sha': frozen, 'scripts_sha': scripts,
            'flags_ladder': flags['ladder'],
            'flags_groups_sizes': {k: len(v) for k, v in flags['groups'].items()},
        },
        'baselines_n161': got, 'baselines_match': ok_all,
        'input_files': shas,
        'k_curve': curves,
        'paired': paired,
        'hygiene': hyg,
        'e4a': e4,
        'union_oracle': uo,
        'crossover_3B_vs_7B_A': crossover,
    }
    with open(HERE / 'diag_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    write_csv(curves, HERE / 'k_curve_all_models.csv')
    print('wrote diag_summary.json / k_curve_all_models.csv')

    # 失敗解剖
    try:
        import diag_failures
        diag_failures.run(D, banned, curves)
    except Exception as e:  # 失敗解剖は独立に走らせたい
        print('diag_failures failed:', type(e).__name__, e)
        raise

    print('\nDONE.')


if __name__ == '__main__':
    main()
