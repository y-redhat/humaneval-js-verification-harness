"""make_figs.py — 図の生成 (英語ラベルのみ: フォント欠落による文字化けを回避).

    python make_figs.py     # diag_summary.json を読み fig1 / fig2 を出す
"""
from __future__ import annotations

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = json.load(open(HERE / 'diag_summary.json', encoding='utf-8'))
C = S['k_curve']
COL = {'1.5B': '#d95f02', '3B': '#1b9e77', '7B': '#7570b3'}
KS = list(range(1, 9))
SUB = 'n148'          # 主報告 subset
SUB_REF = 'n161'      # 感度


def series(model, key, sub=SUB, mode='OFF'):
    return [C[model][sub][str(k)][key] for k in KS]


def potime(model, sub=SUB, mode='OFF'):
    return [C[model][sub][str(k)][f'{mode}_time_s']['mean'] for k in KS]


def passrate(model, sub=SUB, mode='OFF'):
    key = 'B1_pass_rate' if mode == 'OFF' else 'io_first_pass_rate'
    return [C[model][sub][str(k)][key] for k in KS]


def fig1():
    fig, ax = plt.subplots(1, 3, figsize=(17.5, 5.4))

    # ---------------- Panel A: wall time vs accuracy ----------------
    a = ax[0]
    for m in ['1.5B', '3B', '7B']:
        for mode, ls, alpha in (('OFF', '-', 1.0), ('ON', '--', 0.65)):
            x = potime(m, SUB, mode)
            y = passrate(m, SUB, mode)
            a.plot(x, y, ls, color=COL[m], alpha=alpha, marker='o', ms=4,
                   label=f'{m} early-stop {mode}')
        for k, x, y in zip(KS, potime(m, SUB, 'OFF'), passrate(m, SUB, 'OFF')):
            if k in (1, 5, 8):
                a.annotate(f'k={k}', (x, y), textcoords='offset points',
                           xytext=(4, -10), fontsize=7, color=COL[m])
    # 7B A (slot 0) 参照線
    b7 = S['crossover_3B_vs_7B_A'][SUB]['7B_A_baseline']
    a.axvline(b7['time_mean_s'], color='k', lw=1, ls=':')
    a.axhline(b7['pass_n'] / b7['n'], color='k', lw=1, ls=':')
    a.text(b7['time_mean_s'], 0.62, f"  7B A slot0\n  {b7['time_mean_s']:.2f}s\n  {b7['pass_n']}/{b7['n']}",
           fontsize=8, va='bottom')
    a.set_xlabel('mean wall time per item (s)  [generation only, n=%d]' % C['3B'][SUB]['8']['n'])
    a.set_ylabel('accuracy')
    a.set_title('A. time-accuracy frontier (Qwen2.5-Coder, mt1024)')
    a.grid(alpha=.3)
    a.legend(fontsize=6.5, loc='lower right')

    # ---------------- Panel B: FP rate / selection efficiency ----------------
    b = ax[1]
    for m in ['1.5B', '3B', '7B']:
        fp = [C[m][SUB][str(k)]['FP_rate'] for k in KS]
        b.plot(KS, fp, '-o', color=COL[m], ms=4, label=f'{m} FP rate')
        eff = [C[m][SUB][str(k)]['sel_eff_B1_over_Oracle'] for k in KS]
        b.plot(KS, eff, '--s', color=COL[m], ms=3, alpha=.55,
               label=f'{m} B1@k / Oracle@k')
    b.set_xlabel('K (slots used)')
    b.set_ylabel('rate')
    b.set_title('B. false-positive rate & selection efficiency (n=%d)'
                % C['3B'][SUB]['8']['n'])
    b.set_xticks(KS)
    b.grid(alpha=.3)
    b.legend(fontsize=6.5, ncol=2)

    # ---------------- Panel C: tokens vs accuracy ----------------
    c = ax[2]
    for m in ['1.5B', '3B', '7B']:
        tok = [C[m][SUB][str(k)]['OFF_completion_tokens']['mean']
               + C[m][SUB][str(k)]['OFF_prompt_tokens']['mean'] for k in KS]
        y = passrate(m, SUB, 'OFF')
        c.plot(tok, y, '-o', color=COL[m], ms=4, label=f'{m} (prompt+completion)')
        c.plot([C[m][SUB][str(k)]['OFF_completion_tokens']['mean'] for k in KS], y,
               ':', color=COL[m], alpha=.6, label=f'{m} completion only')
    b7 = S['crossover_3B_vs_7B_A'][SUB]['7B_A_baseline']
    c.axvline(b7['prompt_tokens_mean'] + b7['completion_tokens_mean'],
              color='k', lw=1, ls=':')
    tps = {m: C[m][SUB]['8']['tps']['mean'] for m in ['1.5B', '3B', '7B']}
    c.text(0.02, 0.02, 'mean tps (tok/s): ' + ', '.join(
        f'{m}={tps[m]:.1f}' for m in ('1.5B', '3B', '7B')), transform=c.transAxes,
        fontsize=7.5)
    c.set_xlabel('mean tokens per item (early-stop OFF)')
    c.set_ylabel('accuracy')
    c.set_title('C. token cost vs accuracy (n=%d)' % C['3B'][SUB]['8']['n'])
    c.grid(alpha=.3)
    c.legend(fontsize=6.5)

    fig.suptitle('Fig1 — K=1..8 curves, Qwen2.5-Coder 1.5B/3B/7B, HumanEval-JS n148 (mt1024, T4)',
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(HERE / 'fig1_k_curve_walltime_fp.png', dpi=150)
    plt.close(fig)


def fig2():
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    b7 = S['crossover_3B_vs_7B_A'][SUB]['7B_A_baseline']
    for i, (mode, ls) in enumerate((('OFF', '-'), ('ON', '--'))):
        t3 = potime('3B', SUB, mode)
        a3 = passrate('3B', SUB, mode)
        ax[0].plot(KS, [x / b7['time_mean_s'] for x in t3], ls + 'o', ms=4,
                   label=f'3B k, early-stop {mode}')
        gap = [C['3B'][SUB][str(k)]['B1_pass_n' if mode == 'OFF' else 'io_first_pass_n']
               - b7['pass_n'] for k in KS]
        ax[1].plot(KS, gap, ls + 'o', ms=4, label=f'3B k, early-stop {mode}')
    ax[0].axhline(1.0, color='k', lw=1, ls=':', label='7B x1 (slot0)')
    ax[0].set_xlabel('K'); ax[0].set_ylabel('time(3B x K) / time(7B x 1)')
    ax[0].set_title('time ratio vs 7B x1'); ax[0].set_xticks(KS); ax[0].grid(alpha=.3)
    ax[0].legend(fontsize=7)
    ax[1].axhline(0, color='k', lw=1, ls=':')
    ax[1].set_xlabel('K'); ax[1].set_ylabel('correct_n(3B x K) - correct_n(7B x 1)')
    ax[1].set_title('accuracy gap vs 7B x1'); ax[1].set_xticks(KS); ax[1].grid(alpha=.3)
    ax[1].legend(fontsize=7)

    for m in ['1.5B', '3B', '7B']:
        ax[2].plot(KS, [C[m][SUB][str(k)]['Oracle_pass_rate'] for k in KS],
                   '-o', color=COL[m], ms=4, label=f'{m} Oracle@k')
        ax[2].plot(KS, [C[m][SUB][str(k)]['B1_pass_rate'] for k in KS],
                   '--s', color=COL[m], ms=3, alpha=.6, label=f'{m} B1@k')
    ax[2].set_xlabel('K'); ax[2].set_ylabel('rate'); ax[2].set_xticks(KS)
    ax[2].set_title('Oracle@k ceiling vs B1@k (n=%d)' % C['3B'][SUB]['8']['n'])
    ax[2].grid(alpha=.3); ax[2].legend(fontsize=6.5, ncol=2)
    fig.suptitle('Fig2 — 3B x K vs 7B x 1: time ratio, accuracy gap, and Oracle ceiling',
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(HERE / 'fig2_3b_vs_7b_paired.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    fig1()
    fig2()
    print('wrote fig1_k_curve_walltime_fp.png / fig2_3b_vs_7b_paired.png')
