"""analyze_cf_bench.py — Cloudflare 2×2 実験のオフライン分析・レポート生成。

  python analyze_cf_bench.py --run-dir runs/<id>

API は一切呼ばない。事前固定の主検定 4 本（exact McNemar 両側 + Holm 補正 M=4）を
最優先で出す。救済前後は必ず分離集計する。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import phase1 as P  # noqa: E402

N148 = ['HumanEval_47_median', 'HumanEval_116_sort_array', 'HumanEval_133_sum_squares',
        'HumanEval_142_sum_squares', 'HumanEval_81_numerical_letter_grade',
        'HumanEval_103_rounded_avg', 'HumanEval_128_prod_signs', 'HumanEval_148_bf',
        'HumanEval_149_sorted_list_sum', 'HumanEval_162_string_to_md5',
        'HumanEval_41_car_race_collision', 'HumanEval_83_starts_one_ends',
        'HumanEval_160_do_algebra']


def jload(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def read_jsonl(p):
    out = []
    with open(p, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def holm(pvals):
    """Holm-Bonferroni。戻り値 {name: adjusted_p}"""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adj, run = len(items), {}, 0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        adj[k] = round(run, 6)
    return adj


def select_b(cands):
    pools = {}
    for c in cands:
        key = (c.get('public_values_key') if c.get('public_values_key')
               else 'NOIO:' + str(c.get('public_error_type') or 'ok'))
        pools.setdefault(key, []).append(c)
    ranked = sorted(pools.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    if not ranked:
        return None
    passing = [(k, v) for k, v in ranked
               if v[0].get('public_verdict') == 'pass' and v[0].get('public_n_tot', 0) > 0]
    return (passing[0][1] if passing else ranked[0][1])[0]


def hidden_of(scores_path):
    out = {}
    for d in read_jsonl(scores_path):
        out[d['task_id']] = {k: bool(v.get('pass')) for k, v in (d.get('scores') or {}).items()}
    return out


def conditions(row, hidden):
    """(single_pass, harness_pass, oracle) を 1 行から。"""
    tid = row['task_id']
    sl = sorted(row.get('slots') or [], key=lambda s: int(s.get('slot', 0)))
    single = bool(hidden.get(tid, {}).get('0'))
    cands = sl
    ch = select_b(cands)
    harness = bool(hidden.get(tid, {}).get(str(ch['slot']))) if ch else False
    oracle = any(hidden.get(tid, {}).get(str(s.get('slot'))) for s in sl)
    return single, harness, oracle


def paired(a, b, tids):
    """a/b は {tid: bool}。b, c, p を返す。"""
    bb = cc = n1 = n2 = 0
    for t in tids:
        x, y = bool(a.get(t)), bool(b.get(t))
        n1 += x; n2 += y
        if x and not y:
            bb += 1
        elif y and not x:
            cc += 1
    return {'n': len(tids), 'a_pass': n1, 'b_pass': n2,
            'discordant_a_only': bb, 'discordant_b_only': cc,
            'mcnemar_p_two_sided': round(mcnemar_exact(bb, cc), 6)}


def discover_mt1024():
    runs = ROOT / 'colab_runs'
    found = {}
    if not runs.exists():
        return found
    for raw in sorted(runs.glob('full161_mt1024*.jsonl')):
        if raw.name.startswith('smoke'):
            continue
        sc = runs / ('phase2_scores_' + raw.stem + '.jsonl')
        if not sc.exists():
            continue
        low = raw.name.lower()
        lab = '1.5B' if ('1.5b' in low or 'qwen1.5b' in low) else ('7B' if '7b' in low else '3B')
        found[lab] = (raw, sc)
    return found


def mt_sets():
    out = {}
    for lab, (raw, sc) in discover_mt1024().items():
        h = hidden_of(sc)
        hit = {}
        for r in read_jsonl(raw):
            cands = sorted(r.get('slots') or [], key=lambda s: int(s.get('slot', 0)))
            ch = select_b(cands)
            hit[r['task_id']] = bool(h.get(r['task_id'], {}).get(str(ch['slot']))) if ch else False
        out[lab] = {'hidden': h, 'b1': hit,
                    'oracle': {t: any(h.get(t, {}).get(str(i)) for i in range(8))
                               for t in h}}
    return out


def run(out_dir, ctx_tag='cf', models=None):
    out_dir = Path(out_dir)
    flags = jload(ROOT / 'items_full161.flags.json')
    banned = {'n161': set(), 'n156': set(flags['groups']['pub_io_bug']),
              'n151': set(flags['groups']['pub_io_bug']) | set(flags['groups']['ext_dep_or_spec']),
              'n148': set(flags['groups']['pub_io_bug']) | set(flags['groups']['ext_dep_or_spec'])
                       | set(flags['groups']['no_pub_io'])}
    raws = {p.stem: p for p in sorted(out_dir.glob('phase1_raw_*.jsonl'))}
    scs = {p.stem: p for p in sorted(out_dir.glob('phase2_scores_*.jsonl'))}
    slots = read_jsonl(out_dir / 'slots_raw.jsonl') if (out_dir / 'slots_raw.jsonl').exists() else []

    per_model = {}
    for key, rp in raws.items():
        slug = key.replace('phase1_raw_%s_' % ctx_tag, '')
        sp = None
        for sk, spath in scs.items():
            if sk.endswith(slug):
                sp = spath
        if sp is None:
            continue
        rows = read_jsonl(rp)
        hid = hidden_of(sp)
        model = rows[0].get('model') if rows else slug
        single, harness, oracle = {}, {}, {}
        for r in rows:
            s, h, o = conditions(r, hid)
            single[r['task_id']] = s
            harness[r['task_id']] = h
            oracle[r['task_id']] = o
        per_model[model] = {'slug': slug, 'rows': len(rows), 'single': single,
                            'harness': harness, 'oracle': oracle, 'hidden': hid,
                            'k_curve': k_curve_of(rows, hid)}

    names = list(per_model.keys())
    m1 = names[0] if names else 'gemma'
    m2 = names[1] if len(names) > 1 else 'gpt-oss'
    tids148 = [t for t in per_model.get(m1, {}).get('single', {}) if t not in banned['n148']]

    # ---- 事前固定の主検定 4 本 + Holm(M=4) ----
    tests = {}
    if m1 in per_model and m2 in per_model:
        a, b = per_model[m1], per_model[m2]
        tests['H1_%s_single_vs_harness' % m1] = paired(a['single'], a['harness'], tids148)
        tests['H2_%s_single_vs_harness' % m2] = paired(b['single'], b['harness'], tids148)
        tests['H3_%s_single_vs_%s_single' % (m1, m2)] = paired(a['single'], b['single'], tids148)
        tests['H4_%s_harness_vs_%s_single' % (m2, m1)] = paired(b['harness'], a['single'], tids148)
    adj = holm({k: v['mcnemar_p_two_sided'] for k, v in tests.items()}) if tests else {}
    for k, v in tests.items():
        v['holm_adjusted_p'] = adj.get(k)

    # ---- ラダー感度 ----
    ladder = {}
    for sub, bad in banned.items():
        tids = [t for t in per_model.get(m1, {}).get('single', {}) if t not in bad]
        ladder[sub] = {'n': len(tids),
                       'single': {m: sum(per_model[m]['single'].get(t, False) for t in tids) for m in names},
                       'harness': {m: sum(per_model[m]['harness'].get(t, False) for t in tids) for m in names},
                       'oracle': {m: sum(per_model[m]['oracle'].get(t, False) for t in tids) for m in names}}

    # ---- 救済前後分離 ----
    salvage = {'rows': len(slots), 'salvage_rows': 0, 'by_mode': {}, 'first_pass': 0,
               'saved_by_salvage': 0, 'truncated': 0, 'empty_code': 0}
    for r in slots:
        if int(r.get('salvage_attempt_index') or 0) > 0:
            salvage['salvage_rows'] += 1
            md = r.get('salvage_mode') or 'unknown'
            salvage['by_mode'].setdefault(md, {'n': 0, 'pub_pass': 0})
            salvage['by_mode'][md]['n'] += 1
            salvage['by_mode'][md]['pub_pass'] += bool(r.get('pub_pass'))
            if r.get('pub_pass'):
                salvage['saved_by_salvage'] += 1
        else:
            salvage['first_pass'] += bool(r.get('pub_pass'))
        salvage['truncated'] += (r.get('finish_reason') == 'length')
        salvage['empty_code'] += not (r.get('code_extracted') or '').strip()

    # ---- 早期停止の節約率 ----
    skipped = 0
    for m in names:
        for t, passed in per_model[m]['harness'].items():
            if passed:
                skipped += 1
    k_max_seen = 1
    for r in slots:
        try:
            k_max_seen = max(k_max_seen, int(r.get('slot', 0)) + 1)
        except Exception:
            pass
    n_items = len(per_model.get(m1, {}).get('single', {}))
    possible = n_items * len(names) * k_max_seen
    actual = sum(1 for r in slots if r.get('kind') == 'slot')
    _pairs_pp = set()
    for _r in slots:
        if _r.get('pub_pass'):
            _pairs_pp.add((_r.get('model_requested'), _r.get('task_id')))
    early = {'pairs_public_pass': len(_pairs_pp),
             'pairs_harness_hidden_pass': skipped,
             'k_max_observed': k_max_seen,
             'calls_possible_without_early_stop': possible,
             'calls_actually_made': actual,
             'slot_calls_saved': max(0, possible - actual),
             'saved_ratio': round(1 - actual / possible, 4) if possible else None,
             'note': '公開 IO 全通過した (model,task) では残りスロットを省略'}

    # ---- mt1024 比較 ----
    mt = mt_sets()
    mt_cmp = {}
    for lab, mm in mt.items():
        tids = [t for t in per_model.get(m1, {}).get('single', {}) if t in mm['b1']]
        for m in names:
            mt_cmp['%s|%s' % (m, lab)] = paired(per_model[m]['harness'], mm['b1'], tids)

    fpfn = {}
    for m in names:
        pm = per_model[m]
        cell = {'pub_pass_hidden_pass': 0, 'pub_pass_hidden_fail': 0,
                'pub_fail_hidden_pass': 0, 'pub_fail_hidden_fail': 0}
        for r in [x for x in slots if x.get('model_requested') == m
                  and str(x.get('slot')) == '0' and x.get('kind') == 'slot']:
            hid = pm['hidden'].get(r['task_id'], {})
            p = bool(r.get('pub_pass'))
            h = bool(hid.get('0'))
            cell['pub_%s_hidden_%s' % ('pass' if p else 'fail',
                                       'pass' if h else 'fail')] += 1
        den = cell['pub_pass_hidden_pass'] + cell['pub_pass_hidden_fail']
        fpfn[m] = {'cells': cell, 'FP_num': cell['pub_pass_hidden_fail'],
                   'FP_den': den,
                   'FP_rate': round(cell['pub_pass_hidden_fail'] / den, 4) if den else None}
    summary = {
        'fp_fn_slot0': fpfn,
        'k_curve': {m: per_model[m]['k_curve'] for m in names},
        'hygiene': hygiene_of(slots, list(scs.values())),
        'models': names, 'flags_sha256': P._sha256_of(ROOT / 'items_full161.flags.json'),
        'flags_ladder': flags.get('ladder'),
        'n_rows_per_model': {m: per_model[m]['rows'] for m in names},
        'hypotheses_n148': tests, 'ladder': ladder, 'salvage': salvage,
        'early_stop': early, 'mt1024': mt_cmp, 'n_slot_rows': len(slots),
    }
    (out_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    write_flat(out_dir / 'slots_flat.csv', slots)
    write_report(out_dir / 'REPORT_CF.md', summary)
    print('analyze: wrote slots_flat.csv / summary.json / REPORT_CF.md ->', out_dir)
    return summary


def k_curve_of(rows, hid, kmax=5):
    """B1@k の正答数（k=1..kmax）。"""
    out = {}
    for k in range(1, kmax + 1):
        hit = 0
        for r in rows:
            sl = [c for c in sorted(r.get('slots') or [],
                                    key=lambda s: int(s.get('slot', 0)))
                  if int(c.get('slot', 0)) < k]
            ch = select_b(sl)
            if ch and hid.get(r['task_id'], {}).get(str(ch['slot'])):
                hit += 1
        out['k%d' % k] = hit
    return out


def hygiene_of(slots, scores_paths):
    hy = {'n_rows': len(slots), 'cache_hits': 0, 'cache_miss': 0, 'neurons': 0.0,
          'finish_reason': {}, 'chunk_fr_mismatch': 0, 'empty_code': 0,
          'thought_unclosed': 0, 'reasoning_tokens_sum': 0, 'chars_per_token_mean': None}
    cpt = []
    for r in slots:
        hy['cache_hits'] += (r.get('cache_status') == 'HIT')
        hy['cache_miss'] += (r.get('cache_status') in ('MISS', 'BYPASS'))
        hy['neurons'] += float(r.get('est_neurons') or 0)
        fr = str(r.get('finish_reason'))
        hy['finish_reason'][fr] = hy['finish_reason'].get(fr, 0) + 1
        cf = r.get('chunk_finish_reasons') or []
        if cf and r.get('finish_reason') != cf[-1]:
            hy['chunk_fr_mismatch'] += 1
        if not (r.get('code_extracted') or '').strip():
            hy['empty_code'] += 1
        hy['thought_unclosed'] += bool(r.get('thought_unclosed'))
        hy['reasoning_tokens_sum'] += int(r.get('reasoning_tokens') or 0)
        if r.get('chars_per_token') is not None:
            cpt.append(r['chars_per_token'])
    hy['neurons_slots_sum'] = round(hy['neurons'], 1)
    hy['neurons'] = round(hy['neurons'], 1)
    hy['run_mode_counts'] = {}
    for r in slots:
        hy['run_mode_counts'][r.get('run_mode')] = hy['run_mode_counts'].get(r.get('run_mode'), 0) + 1
    hy['seed_echo_true'] = sum(1 for r in slots if r.get('seed_echo'))
    hy['reasoning_tokens_returned'] = sum(
        1 for r in slots if r.get('reasoning_tokens') is not None)
    hy['raw_reasoning_nonempty'] = sum(1 for r in slots if (r.get('raw_reasoning') or '').strip())
    led = HERE / 'proxy_usage_ledger.json'
    if led.exists():
        try:
            L = jload(led)
            hy['ledger'] = {'utc_day': L.get('utc_day'),
                            'total_neurons': L.get('total_neurons'),
                            'test_neurons': L.get('test_neurons'),
                            'main_neurons': L.get('main_neurons'),
                            'real_calls': L.get('real_calls'),
                            'cache_hits': L.get('cache_hits')}
        except Exception:
            pass
    hy['chars_per_token_mean'] = round(sum(cpt) / len(cpt), 3) if cpt else None
    ed = {}
    for sp in scores_paths:
        for d in read_jsonl(sp):
            for _k, v in (d.get('scores') or {}).items():
                cls = 'PASS' if v.get('pass') else (v.get('class') or 'Other')
                ed[cls] = ed.get(cls, 0) + 1
    hy['error_class_dist'] = ed
    return hy


def write_flat(path, slots):
    cols = ['task_id', 'model_requested', 'slot', 'kind', 'is_anchor', 'temperature',
            'salvage_attempt_index', 'salvage_mode', 'http_status', 'cache_status',
            'pub_pass', 'pub_no_expects', 'pub_n_ok', 'pub_n_tot', 'finish_reason',
            'prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'est_neurons',
            'elapsed_s', 'code_lines', 'comment_lines', 'thought_unclosed',
            'repeat_loop_detected', 'lp_source', 'mean_lp']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in slots:
            w.writerow({k: ('' if r.get(k) is None else r.get(k)) for k in cols})
    return len(slots)


def write_report(path, s):
    L = ['# REPORT_CF — Cloudflare Workers AI 2モデル × 2条件（単発 / ハーネス）', '']
    L.append('flags SHA-256: `%s` / ラダー: %s' % (s['flags_sha256'], s['flags_ladder']))
    L += ['', '## 1. 事前固定の主検定 4 本（n=148, exact McNemar 両側 + Holm M=4）', '',
          '| 検定 | n | A | B | 不一致 Aのみ/Bのみ | p | Holm 調整後 |',
          '|---|---:|---:|---:|---|---:|---:|']
    for k, v in s['hypotheses_n148'].items():
        L.append('| %s | %d | %d | %d | %d / %d | %.4f | %.4f |' % (
            k, v['n'], v['a_pass'], v['b_pass'], v['discordant_a_only'],
            v['discordant_b_only'], v['mcnemar_p_two_sided'], v['holm_adjusted_p']))
    L += ['', '## 2. ラダー感度（161 / 156 / 151 / 148）', '',
          '| subset | n | ' + ' | '.join('%s single' % m for m in s['models']) +
          ' | ' + ' | '.join('%s harness' % m for m in s['models']) + ' |',
          '|---|---:|' + '---:|' * (2 * len(s['models']))]
    for sub, v in s['ladder'].items():
        L.append('| %s | %d | %s | %s |' % (
            sub, v['n'], ' | '.join(str(v['single'][m]) for m in s['models']),
            ' | '.join(str(v['harness'][m]) for m in s['models'])))
    sv = s['salvage']
    L += ['', '## 3. 救済前後分離・切断率・空回答率', '',
          '| 指標 | 値 |', '|---|---|', '| 初回行 | %d |' % (sv['rows'] - sv['salvage_rows']),
          '| 救済行 | %d |' % sv['salvage_rows'],
          '| 救済で公開通過 | %d |' % sv['saved_by_salvage'],
          '| 初回で公開通過 | %d |' % sv['first_pass'],
          '| finish_reason=length | %d |' % sv['truncated'],
          '| 空コード | %d |' % sv['empty_code']]
    for k, v in sv['by_mode'].items():
        L.append('| 救済 %s | n=%d / pub_pass=%d |' % (k, v['n'], v['pub_pass']))
    L += ['', '## 4. 早期停止の節約', '', '```', json.dumps(s['early_stop'], ensure_ascii=False),
          '```', '', '## 5. ローカル mt1024 とのペア比較（harness vs mt B1@8）', '',
          '| 比較 | n | A | B | 不一致 | p |', '|---|---:|---:|---:|---|---:|']
    for k, v in s['mt1024'].items():
        L.append('| %s | %d | %d | %d | %d/%d | %.4f |' % (
            k, v['n'], v['a_pass'], v['b_pass'], v['discordant_a_only'],
            v['discordant_b_only'], v['mcnemar_p_two_sided']))
    L += ['', '## 5b. FP/FN 2×2（slot 0）と B1@k カーブ', '']
    for m in s['models']:
        v = s['fp_fn_slot0'][m]
        L.append('* **%s**: FP %d/%d = %s / cells=%s' % (
            m, v['FP_num'], v['FP_den'], v['FP_rate'], v['cells']))
        L.append('  * B1@k 正答: %s' % json.dumps(s['k_curve'][m], ensure_ascii=False))
    L += ['', '## 5c. 衛生監査', '', '```',
          json.dumps(s['hygiene'], ensure_ascii=False, indent=1), '```', '']
    L += ['', '## 6. 衛生・注意', '',
          '* 本集計はすべてオフライン再計算（API 0 回）。隠しテスト採点はローカル phase2.py のみ。',
          '* 複数回テスト時は、同一 `(model, task, slot)` の再実行が cache HIT になることを',
          '  確認し、cherry-picking（都合の良い結果だけ残す）を避けること。',
          '* 救済行は主報告で必ず分離（初回のみ / 救済込み）。']
    Path(path).write_text('\n'.join(L) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--tag', default='cf')
    a = ap.parse_args()
    run(out_dir=Path(a.run_dir), ctx_tag=a.tag)
    return 0


if __name__ == '__main__':
    sys.exit(main())
