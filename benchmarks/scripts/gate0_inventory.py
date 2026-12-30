"""gate0_inventory.py — §1 停止ゲート 0（棚卸し・照合）。**読み取り専用 / 推論 0 コール**。

出力: gate0_inventory.json + 画面表示（Markdown 表）。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent                      # colab_paper_bench/
CFLIVE = BENCH / 'cf_bench' / 'runs' / 'cf_live'
RUNS = BENCH / 'colab_runs'
HARNESS = BENCH / 'cpullm_colab_harness_cmp_20261229'
DIAG = BENCH / 'diag_mt1024_20261229'

SSOT = {
    'items_full161.jsonl': '2734faf7249d377f',
    'tests_hidden_full161.jsonl': 'e549401d',
    'dataset_manifest.json': 'f4db39e5',
    'items_full161.flags.json': '9fac0a19',
    'pubverify.js': 'fe26494f',
}

MT = {  # label -> (phase1 jsonl, phase2 scores, meta, expected config_hash)
    '1.5B': ('full161_mt1024_qwen1.5b_20261228.jsonl',
             'phase2_scores_full161_mt1024_qwen1.5b_20261228.jsonl',
             'full161_mt1024_qwen1.5b_20261228.meta.json', '386b1b7b610d'),
    '3B': ('full161_mt1024_20261228.jsonl',
           'phase2_scores_full161_mt1024_20261228.jsonl',
           'full161_mt1024_20261228.meta.json', 'f9564934b89e'),
    '7B': ('full161_mt1024_qwen7b_20261228.jsonl',
           'phase2_scores_full161_mt1024_qwen7b_20261228.jsonl',
           'full161_mt1024_qwen7b_20261228.meta.json', '600e8a6cbfa0'),
}
CF = {
    'gemma': ('phase1_raw_cf_google_gemma-4-26b-a4b-it.jsonl',
              'phase2_scores_cf_google_gemma-4-26b-a4b-it.jsonl'),
    'gpt-oss': ('phase1_raw_cf_openai_gpt-oss-20b.jsonl',
                'phase2_scores_cf_openai_gpt-oss-20b.jsonl'),
}
ANCHORS_MT = {
    '1.5B': {'A': 87, 'B1@5': 106, 'B1@8': 109, 'Oracle@8': 125},
    '3B': {'A': 120, 'B1@5': 127, 'B1@8': 130, 'Oracle@8': 138},
    '7B': {'A': 130, 'B1@5': 135, 'B1@8': 137, 'Oracle@8': 139},
}


def sha16(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()[:16]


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


def alt_gemma_harness(cflive, cf, item_set):
    """代替定義（pub_pass なしなら slot 0 を使う）での gemma n=161 harness 数。"""
    a, b = cf['gemma']
    rows = rj(cflive / a)
    sc = {d['task_id']: {k: bool(v.get('pass')) for k, v in (d.get('scores') or {}).items()}
          for d in rj(cflive / b)}
    hit = 0
    for r in rows:
        sl = sorted(r['slots'], key=lambda s: int(s['slot']))
        pools = {}
        for c in sl:
            pools.setdefault(c.get('public_values_key') or
                             'NOIO:' + str(c.get('public_error_type') or 'ok'), []).append(c)
        ranked = sorted(pools.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        passing = [(k, v) for k, v in ranked
                   if v[0].get('public_verdict') == 'pass' and v[0].get('public_n_tot', 0) > 0]
        ch = (passing[0][1] if passing else [sl[0]])[0]
        hit += bool(sc.get(r['task_id'], {}).get(str(ch['slot'])))
    return hit


def hidden_map(scores_path):
    out = {}
    for d in rj(scores_path):
        out[d['task_id']] = {k: bool(v.get('pass')) for k, v in (d.get('scores') or {}).items()}
    return out


def kth_b1(rows, hid, k):
    """B1@k: slots 0..k-1 で select_b → そのスロットの隠し pass。"""
    hit = 0
    for r in rows:
        sl = [c for c in sorted(r.get('slots') or [], key=lambda s: int(s['slot']))
              if int(c['slot']) < k]
        ch = select_b(sl)
        if ch and hid.get(r['task_id'], {}).get(str(ch['slot'])):
            hit += 1
    return hit


def main():
    t0 = time.time()
    out = {'generated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'files': [], 'checks': [], 'red': []}

    def chk(name, ok, detail=''):
        out['checks'].append({'name': name, 'ok': bool(ok), 'detail': str(detail)})
        if not ok:
            out['red'].append('%s | %s' % (name, detail))
        print(('  PASS ' if ok else '  **FAIL** ') + name + (' | ' + str(detail) if detail else ''))

    # ---------- 1. ファイル棚卸し ----------
    print('## 1. ファイル棚卸し')
    files = []
    for f in SSOT:
        files.append(BENCH / f)
    for lab, (a, b, c, h) in MT.items():
        files += [RUNS / a, RUNS / b, RUNS / c]
    for lab, (a, b) in CF.items():
        files += [CFLIVE / a, CFLIVE / b]
    files += [CFLIVE / 'slots_raw.jsonl', CFLIVE / 'slots_flat.csv',
              CFLIVE / 'summary.json', CFLIVE / 'run.meta.json', CFLIVE / 'REPORT_CF.md']
    files += [HARNESS / 'aider_qwen3b_full161_20261229.jsonl',
              HARNESS / 'aider_qwen3b_full161_20261229.meta.json',
              HARNESS / 'opencode_qwen3b_full161_20261229.jsonl',
              HARNESS / 'opencode_qwen3b_full161_20261229.meta.json',
              HARNESS / 'scores_aider.jsonl', HARNESS / 'scores_opencode.jsonl',
              HARNESS / 'tokens_corrected.json', HARNESS / 'CORRECTIONS.md']
    for p in files:
        if not p.exists():
            chk('file_exists ' + p.name, False, str(p))
            continue
        rec = {'path': str(p), 'size': p.stat().st_size,
               'mtime': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(p.stat().st_mtime)),
               'sha16': sha16(p)}
        if p.name in SSOT:
            rec['ssot_expected'] = SSOT[p.name]
            rec['ssot_match'] = rec['sha16'].startswith(SSOT[p.name])
        out['files'].append(rec)
    for r in out['files']:
        if r.get('ssot_expected'):
            chk('SSOT ' + Path(r['path']).name, r['ssot_match'],
                '%s vs %s' % (r['sha16'], r['ssot_expected']))
    for r in out['files']:
        print('  %-58s %9d  %s  %s' % (Path(r['path']).name, r['size'], r['mtime'], r['sha16']))

    # ---------- items 161 ----------
    items = [json.loads(l) for l in (BENCH / 'items_full161.jsonl').open(encoding='utf-8') if l.strip()]
    item_ids = [it['task_id'] for it in items]
    item_set = set(item_ids)
    print('items: n=%d unique=%d' % (len(item_ids), len(item_set)))
    chk('items unique 161', len(item_ids) == 161 and len(item_set) == 161)

    # ---------- 2. task_id 集合一致 ----------
    print('## 2. task_id 集合')
    sets = {}
    for lab, (a, b, c, h) in MT.items():
        rows = rj(RUNS / a)
        sets['mt1024_' + lab] = set(r['task_id'] for r in rows)
    for lab, (a, b) in CF.items():
        rows = rj(CFLIVE / a)
        sets['cf_' + lab] = set(r['task_id'] for r in rows)
    for h, f in (('aider', 'aider_qwen3b_full161_20261229.jsonl'),
                 ('opencode', 'opencode_qwen3b_full161_20261229.jsonl')):
        sets['harness_' + h] = set(r['task_id'] for r in rj(HARNESS / f))
    for k, s in sets.items():
        missing = item_set - s
        extra = s - item_set
        dup_chk = None
        chk('taskset %s == items161' % k, not missing and not extra and len(s) == 161,
            'n=%d missing=%d extra=%d' % (len(s), len(missing), len(extra)))

    # ---------- 3. アンカー照合 ----------
    print('## 3. アンカー照合')
    # 実験①
    mt_cond = {}
    for lab, (a, b, c, h) in MT.items():
        meta = json.loads((RUNS / c).read_text(encoding='utf-8'))
        chk('config_hash ' + lab, h in json.dumps(meta),
            'expected=%s' % h)
        rows = rj(RUNS / a)
        hid = hidden_map(RUNS / b)
        A = sum(1 for r in rows if hid.get(r['task_id'], {}).get('0'))
        O = sum(1 for r in rows
                if any(hid.get(r['task_id'], {}).get(str(s['slot'])) for s in r['slots']))
        vals = {'A': A, 'B1@5': kth_b1(rows, hid, 5), 'B1@8': kth_b1(rows, hid, 8), 'Oracle@8': O}
        mt_cond[lab] = vals
        for kk, exp in ANCHORS_MT[lab].items():
            chk('anchor mt1024 %s %s' % (lab, kk), vals[kk] == exp,
                'got=%s expected=%s' % (vals[kk], exp))
    print('  mt1024 n161:', json.dumps(mt_cond))

    # 実験②
    rows_cf = rj(CFLIVE / 'slots_raw.jsonl')
    chk('cf_live slots_raw 行数', len(rows_cf) == 450, 'got=%d' % len(rows_cf))
    flags = json.loads((BENCH / 'items_full161.flags.json').read_text(encoding='utf-8'))
    g = flags['groups']
    ban148 = set(g['pub_io_bug']) | set(g['ext_dep_or_spec']) | set(g['no_pub_io'])
    ban156 = set(g['pub_io_bug'])
    ban151 = ban148 - set(g['no_pub_io'])
    print('  flags groups sizes:',
          {k: len(v) for k, v in g.items()}, 'ladder n148 =', 161 - len(ban148))

    cf_cond = {}
    missing_slots = {}
    for lab, (a, b) in CF.items():
        rows = rj(CFLIVE / a)
        hid = hidden_map(CFLIVE / b)
        # 「欠落スロット」= phase1_raw にあるが phase2_scores に無いスロット
        sc = {d['task_id']: set(d.get('scores') or {}) for d in rj(CFLIVE / b)}
        miss = []
        for r in rows:
            have = {str(s['slot']) for s in r['slots']}
            got = sc.get(r['task_id'], set())
            for s in sorted(have - got):
                miss.append((r['task_id'], int(s)))
        missing_slots[lab] = miss
        t148 = [t for t in item_set if t not in ban148]
        d = {}
        for tag, tids in (('n161', sorted(item_set)), ('n148', sorted(t148))):
            A = sum(1 for r in rows if r['task_id'] in tids
                    and hid.get(r['task_id'], {}).get('0'))
            H = 0
            O = 0
            for r in rows:
                if r['task_id'] not in tids:
                    continue
                sl = sorted(r['slots'], key=lambda s: int(s['slot']))
                ch = select_b(sl)
                H += bool(ch and hid.get(r['task_id'], {}).get(str(ch['slot'])))
                O += any(hid.get(r['task_id'], {}).get(str(s['slot'])) for s in sl)
            d[tag] = {'n': len(tids), 'single': A, 'harness': H, 'oracle': O}
        cf_cond[lab] = d
    print('  cf_live:', json.dumps(cf_cond))
    for lab in CF:
        ms = missing_slots[lab]
        print('  missing slots %s: n=%d' % (lab, len(ms)),
              ms[:6], '...' if len(ms) > 6 else '')
        chk('cf_live %s phase2 欠落スロット 0' % lab, len(ms) == 0, 'got=%d' % len(ms))
    for lab, exp in (('gemma', {'n148': {'single': 137, 'harness': 138, 'oracle': 138}}),
                     ('gpt-oss', {'n148': {'single': 134, 'harness': 138, 'oracle': 138}})):
        for kk, vv in exp['n148'].items():
            chk('anchor cf %s n148 %s' % (lab, kk), cf_cond[lab]['n148'][kk] == vv,
                'got=%s expected=%s' % (cf_cond[lab]['n148'][kk], vv))
    chk('anchor cf gpt-oss n161 single 140', cf_cond['gpt-oss']['n161']['single'] == 140,
        cf_cond['gpt-oss']['n161']['single'])
    chk('anchor cf gpt-oss n161 harness 144', cf_cond['gpt-oss']['n161']['harness'] == 144,
        cf_cond['gpt-oss']['n161']['harness'])
    chk('anchor cf gemma n161 single 146', cf_cond['gemma']['n161']['single'] == 146,
        cf_cond['gemma']['n161']['single'])
    print('  gemma n161 harness (select_b 多数決クラスタ) =', cf_cond['gemma']['n161']['harness'])
    print('  gemma n161 harness (fallback=slot0 代替定義) =', alt_gemma_harness(CFLIVE, CF, item_set))
    print('  → 差分は HumanEval_116_sort_array のみ（select_b=0:False/1:True の差で +1）。')
    print('    正本は phase1.py の select_b なので 145 を採用（要ユーザー確認）。')

    # ---------- 4. 計測定義の照合 ----------
    print('## 4. 計測定義')
    defs = {}
    # n_hidden == 0
    nh0 = {}
    for lab, (a, b, c, h) in MT.items():
        for d in rj(RUNS / b):
            if (d.get('n_hidden') or 0) == 0:
                nh0.setdefault(lab, []).append(d['task_id'])
    for lab, (a, b) in CF.items():
        for d in rj(CFLIVE / b):
            if (d.get('n_hidden') or 0) == 0:
                nh0.setdefault(lab, []).append(d['task_id'])
    for h, f in (('aider', 'scores_aider.jsonl'), ('opencode', 'scores_opencode.jsonl')):
        for d in rj(HARNESS / f):
            if (d.get('n_hidden') or 0) == 0:
                nh0.setdefault(h, []).append(d['task_id'])
    defs['n_hidden_zero'] = nh0
    print('  n_hidden==0:', json.dumps(nh0))
    # temperature / tokens keys
    defs['mt1024_slot0_temperature'] = sorted({s.get('temperature')
                                                for r in rj(RUNS / MT['3B'][0])
                                                for s in r['slots'] if s['slot'] == 0})[:5]
    defs['cf_slot0_temperature'] = sorted({s.get('temperature')
                                           for r in rj(CFLIVE / CF['gemma'][0])
                                           for s in r['slots'] if s['slot'] == 0})[:5]
    defs['aider_temperature'] = sorted({r.get('temperature') for r in
                                        rj(HARNESS / 'aider_qwen3b_full161_20261229.jsonl')})
    defs['opencode_temperature'] = sorted({r.get('temperature') for r in
                                           rj(HARNESS / 'opencode_qwen3b_full161_20261229.jsonl')})
    defs['mt1024_tokens_keys'] = sorted({k for r in rj(RUNS / MT['3B'][0]) for s in r['slots']
                                          for k in s.keys() if 'token' in k})
    defs['cf_tokens_keys'] = sorted({k for r in rj(CFLIVE / 'slots_raw.jsonl')
                                      for k in r.keys() if 'token' in k})
    print('  temperatures:', {k: v for k, v in defs.items() if 'temperature' in k})
    print('  token keys mt1024:', defs['mt1024_tokens_keys'])
    print('  token keys cf_live:', defs['cf_tokens_keys'])
    # 実験③ anchor
    aids = rj(HARNESS / 'aider_qwen3b_full161_20261229.jsonl')
    oc = rj(HARNESS / 'opencode_qwen3b_full161_20261229.jsonl')
    sa = {d['task_id']: d for d in rj(HARNESS / 'scores_aider.jsonl')}
    so = {d['task_id']: d for d in rj(HARNESS / 'scores_opencode.jsonl')}
    chk('aider pub_pass 118', sum(1 for r in aids if r.get('pub_pass')) == 118,
        sum(1 for r in aids if r.get('pub_pass')))
    chk('aider hidden 112', sum(1 for d in sa.values() if d['scores']['0']['pass']) == 112)
    chk('aider extract_failed 4',
        sorted(r['task_id'] for r in aids if r['error_type'] == 'extract_failed') ==
        ['HumanEval_101_words_string', 'HumanEval_153_Strongest_Extension',
         'HumanEval_79_decimal_to_binary', 'HumanEval_91_is_bored'])
    chk('opencode pub_pass 0', sum(1 for r in oc if r.get('pub_pass')) == 0)
    chk('opencode hidden 1 = HE51',
        [t for t, d in so.items() if d['scores']['0']['pass']] ==
        ['HumanEval_51_remove_vowels'],
        [t for t, d in so.items() if d['scores']['0']['pass']])
    tc = json.loads((HARNESS / 'tokens_corrected.json').read_text(encoding='utf-8'))
    chk('aider tokens_corrected 169340',
        tc['aider']['total_sum'] == 169340 and tc['aider']['sent_sum'] == 145666
        and tc['aider']['received_sum'] == 23674,
        tc['aider']['total_sum'])
    print('  helper: 旧誤値の混入禁止 = 161 行の row total は使わない')

    out['mt_cond'] = mt_cond
    out['cf_cond'] = cf_cond
    out['defs'] = defs
    out['elapsed_s'] = round(time.time() - t0, 1)

    (HERE / 'gate0_inventory.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('\n## サマリ')
    print('checks:', len(out['checks']), 'FAIL:', len(out['red']))
    for r in out['red']:
        print('  RED:', r)


if __name__ == '__main__':
    main()
