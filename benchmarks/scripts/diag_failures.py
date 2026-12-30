"""diag_failures.py — 選別失敗（Oracle@8 − B1@8）の全件解剖.

隠しテスト (tests_hidden_full161.jsonl) は **このレポート内での問題特定のみ** に使い、
外部プロンプト・設定・他ディレクトリへは一切出力しない。
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

from diag_core import HERE, ORDER, ROOT, hidden_pass, select_b

ASSERT_RE = re.compile(r'assert\.\w+\(\s*candidate.*?;', re.S)


def load_items_hidden():
    items = {}
    with open(ROOT / 'items_full161.jsonl', encoding='utf-8') as f:
        for l in f:
            if l.strip():
                d = json.loads(l)
                items[d['task_id']] = d
    hid = {}
    with open(ROOT / 'tests_hidden_full161.jsonl', encoding='utf-8') as f:
        for l in f:
            if l.strip():
                d = json.loads(l)
                hid[d['task_id']] = d['tests']
    return items, hid


def slot_row(s, sc):
    return {
        'slot': s['slot'], 'is_anchor': s.get('is_anchor'),
        'temperature': s.get('temperature'),
        'public_verdict': s.get('public_verdict'),
        'public_n_ok': s.get('public_n_ok'), 'public_n_tot': s.get('public_n_tot'),
        'public_error_type': s.get('public_error_type'),
        'public_error': (s.get('public_error') or '')[:200],
        'public_values_key': s.get('public_values_key'),
        'hidden_pass': sc[str(s['slot'])]['pass'],
        'hidden_class': sc[str(s['slot'])]['class'],
        'finish_reason': s.get('finish_reason'),
        'stop_reason': s.get('stop_reason'),
        'code_len': len(s.get('code') or ''),
        'raw_len': len(s.get('raw') or ''),
        'mean_lp': s.get('mean_lp'), 'code_mean_lp': s.get('code_mean_lp'),
        'min_lp': s.get('min_lp'),
        'completion_tokens': s.get('completion_tokens'),
        'elapsed_s': s.get('elapsed_s'),
        'repeat_loop_detected': s.get('repeat_loop_detected'),
        'n_ctx_budget_clipped': s.get('n_ctx_budget_clipped'),
    }


def diff_text(a, b, la, lb):
    return '\n'.join(difflib.unified_diff(
        (a or '').splitlines(), (b or '').splitlines(),
        fromfile=la, tofile=lb, lineterm='', n=2))


def analyse(model, rows, scores, items, hid, curve_8, n148_banned):
    """Oracle@8 − B1@8 の選別失敗を全件レコード化。"""
    recs = []
    for r in rows:
        tid = r['task_id']
        sc = scores[tid]
        S = sc['scores']
        ch = select_b(r['slots'][:8])
        oracle_slots = [s for s in range(8) if S[str(s)]['pass']]
        if S[str(ch['slot'])]['pass'] or not oracle_slots:
            continue
        it = items[tid]
        rec = {
            'model': model, 'task_id': tid, 'fn_name': r['fn_name'],
            'task_flags': r.get('task_flags') or [],
            'in_n148': tid not in n148_banned,
            'diff_tier': r.get('diff_tier'),
            'n_public_io': r.get('n_public_io'),
            'public_io_calls': it.get('public_io_calls'),
            'public_io_expects': it.get('public_io_expects'),
            'b1_selected_slot': ch['slot'],
            'b1_selected_public_verdict': ch.get('public_verdict'),
            'b1_selected_hidden_class': S[str(ch['slot'])]['class'],
            'oracle_pass_slots': oracle_slots,
            'slots': [slot_row(s, S) for s in r['slots']],
            'selected_code': ch.get('code') or '',
            'oracle_code': (r['slots'][oracle_slots[0]]['code'] or ''),
            'oracle_code_slots': {
                str(s): (r['slots'][s]['code'] or '') for s in oracle_slots},
            'hidden_assert_lines': ASSERT_RE.findall(hid.get(tid, '') or ''),
            'hidden_n_asserts': len(ASSERT_RE.findall(hid.get(tid, '') or '')),
            'diff_selected_vs_oracle': diff_text(
                ch.get('code') or '', r['slots'][oracle_slots[0]]['code'] or '',
                f'selected_slot{ch["slot"]}', f'oracle_slot{oracle_slots[0]}'),
        }
        recs.append(rec)
    return recs


def run(D, banned, curves):
    print('\n[7] 選別失敗の解剖 ...')
    items, hid = load_items_hidden()
    out = {}
    for m in ORDER:
        recs = analyse(m, D[m]['rows'], D[m]['scores'], items, hid,
                       curves[m]['n161']['8'], banned['n148'])
        out[m] = recs
        print(f'  {m}: {len(recs)} 問  '
              f'(n148 内 {sum(1 for r in recs if r["in_n148"])} 問)')
    # E2a の見込み: 公開 IO 通過スロットのうち隠し PASS が過半数か？
    for m in ORDER:
        for r in out[m]:
            pp = [s for s in r['slots'] if s['public_verdict'] == 'pass']
            hp = [s for s in pp if s['hidden_pass']]
            r['pubpass_n'] = len(pp)
            r['pubpass_hidden_pass_n'] = len(hp)
            r['pubpass_hidden_pass_ratio'] = (
                round(len(hp) / len(pp), 4) if pp else None)
            r['e2a_majority_cluster_would_be_right'] = (
                (len(hp) > len(pp) / 2) if pp else None)
            lps = [(s['mean_lp'], s['slot'], s['hidden_pass']) for s in pp
                   if s['mean_lp'] is not None]
            if lps:
                best = max(lps)
                r['mean_lp_argmax_slot'] = best[1]
                r['mean_lp_argmax_is_hidden_pass'] = best[2]
            else:
                r['mean_lp_argmax_slot'] = None
                r['mean_lp_argmax_is_hidden_pass'] = None

    # モデル全体で「別の選別器なら何問改善するか」
    alt = {}
    for m in ORDER:
        rows, scores = D[m]['rows'], D[m]['scores']
        stat = {'argmax_mean_lp': 0, 'shortest_code': 0, 'longest_code': 0,
                'slot0_fixed': 0, 'b1': 0, 'oracle': 0, 'n': len(rows)}
        for r in rows:
            S = scores[r['task_id']]['scores']
            sl = r['slots']
            pp = [s for s in sl if s.get('public_verdict') == 'pass']
            pool = pp if pp else sl
            stat['b1'] += hidden_pass(scores[r['task_id']], select_b(sl)['slot'])
            stat['slot0_fixed'] += bool(S['0']['pass'])
            stat['oracle'] += any(S[str(i)]['pass'] for i in range(8))
            lp = [s for s in pool if s.get('mean_lp') is not None]
            if lp:
                stat['argmax_mean_lp'] += bool(S[str(max(
                    lp, key=lambda s: s['mean_lp'])['slot'])]['pass'])
            stat['shortest_code'] += bool(S[str(min(
                pool, key=lambda s: len(s.get('code') or ''))['slot'])]['pass'])
            stat['longest_code'] += bool(S[str(max(
                pool, key=lambda s: len(s.get('code') or ''))['slot'])]['pass'])
        alt[m] = stat
    print('  alt selectors:', json.dumps(alt, ensure_ascii=False))

    # 7B 2 問 + 1.5B 16 問は要約のみ、3B 8 問はフル
    payload = {
        'alt_selectors_n161': alt,
        'note': ('選別失敗 = Oracle@8 は PASS だが B1@8 が選んだスロットは FAIL。'
                 '隠しテスト断片は問題特定のため本ファイル内のみに記載。'),
        '3B': out['3B'],
        '7B': out['7B'],
        '1.5B_summary': [
            {'task_id': r['task_id'], 'task_flags': r['task_flags'],
             'pubpass_n': r['pubpass_n'],
             'pubpass_hidden_pass_n': r['pubpass_hidden_pass_n'],
             'b1_selected_slot': r['b1_selected_slot'],
             'b1_selected_public_verdict': r['b1_selected_public_verdict'],
             'b1_selected_hidden_class': r['b1_selected_hidden_class'],
             'oracle_pass_slots': r['oracle_pass_slots'],
             'n_public_io': r['n_public_io'], 'in_n148': r['in_n148'],
             'n_hidden_asserts': r['hidden_n_asserts']}
            for r in out['1.5B']
        ],
    }
    with open(HERE / 'discrimination_failures_3b.json', 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print('  wrote discrimination_failures_3b.json')
    return payload
