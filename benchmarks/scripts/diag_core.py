"""diag_core.py — 読み取り専用ローダ + 指標定義 (mt1024 Phase 0 オフライン診断).

すべて `colab_runs/` の既存 JSONL を **読むだけ**。書き込みは一切しない。
B1 選択ロジックは phase1.py:619-631 `select_b()` をそのまま移植 (挙動を変えない)。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                       # v5/main_v2_output/colab_paper_bench
RUNS = ROOT / 'colab_runs'

# ---- モデル -> 実ファイル（実名は ls で確認済み） ----------------------------
MODELS = {
    '1.5B': {
        'tag': 'qwen1.5b',
        'jsonl': 'full161_mt1024_qwen1.5b_20261228.jsonl',
        'meta': 'full161_mt1024_qwen1.5b_20261228.meta.json',
        'scores': 'phase2_scores_full161_mt1024_qwen1.5b_20261228.jsonl',
        'gguf_hint': 'qwen2.5-coder-1.5b-instruct-q4_k_m.gguf',
    },
    '3B': {
        'tag': 'qwen3b',
        'jsonl': 'full161_mt1024_20261228.jsonl',
        'meta': 'full161_mt1024_20261228.meta.json',
        'scores': 'phase2_scores_full161_mt1024_20261228.jsonl',
        'gguf_hint': 'qwen2.5-coder-3b-instruct-q4_k_m.gguf',
    },
    '7B': {
        'tag': 'qwen7b',
        'jsonl': 'full161_mt1024_qwen7b_20261228.jsonl',
        'meta': 'full161_mt1024_qwen7b_20261228.meta.json',
        'scores': 'phase2_scores_full161_mt1024_qwen7b_20261228.jsonl',
        'gguf_hint': 'qwen2.5-coder-7b-instruct-q4_k_m.gguf',
    },
}
ORDER = ['1.5B', '3B', '7B']

# ---- H0 基準値（H0_PHASE0_MT1024.md / 引き継ぎ表）: n=161 ---------------
EXPECTED_N161 = {
    '1.5B': {'A': (87, 161), 'B1@5': (106, 161), 'B1@8': (109, 161), 'Oracle@8': (125, 161)},
    '3B': {'A': (120, 161), 'B1@5': (127, 161), 'B1@8': (130, 161), 'Oracle@8': (138, 161)},
    '7B': {'A': (130, 161), 'B1@5': (135, 161), 'B1@8': (137, 161), 'Oracle@8': (139, 161)},
}

FROZEN_SHA = {
    'items_full161.jsonl': '2734faf7249d377f',
    'tests_hidden_full161.jsonl': 'e549401d',
    'dataset_manifest.json': 'f4db39e5',
    'items_full161.flags.json': '9fac0a19',
}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_flags():
    with open(ROOT / 'items_full161.flags.json', encoding='utf-8') as f:
        fl = json.load(f)
    return fl


def subsets(flags):
    """ラダー: all=161 -> minus_pub_io_bug=156 -> minus_ext_dep=151 -> minus_no_pub_io=148."""
    g = flags['groups']
    banned = {
        'n161': set(),
        'n156': set(g['pub_io_bug']),
        'n151': set(g['pub_io_bug']) | set(g['ext_dep_or_spec']),
        'n148': set(g['pub_io_bug']) | set(g['ext_dep_or_spec']) | set(g['no_pub_io']),
    }
    return banned


def load_model(name):
    m = MODELS[name]
    rows = []
    with open(RUNS / m['jsonl'], encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    scores = {}
    with open(RUNS / m['scores'], encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            scores[d['task_id']] = d
    with open(RUNS / m['meta'], encoding='utf-8') as f:
        meta = json.load(f)
    return rows, scores, meta


# ---- phase1.py:619 `select_b` の忠実な移植 -------------------------------
def select_b(cands):
    """公開 IO 全通過クラスタ優先 -> 多数決クラスタ優先 -> クラスタ内先頭スロット。

    phase1.py:619-631 と同一。cands は slot 昇順で渡すこと。
    """
    pools = {}
    for c in cands:
        key = (c['public_values_key'] if c['public_values_key']
               else 'NOIO:' + (c['public_error_type'] or 'ok'))
        pools.setdefault(key, []).append(c)
    ranked = sorted(pools.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    if not ranked:
        return None
    passing = [(k, v) for k, v in ranked
               if v[0].get('public_verdict') == 'pass' and v[0].get('public_n_tot', 0) > 0]
    return (passing[0][1] if passing else ranked[0][1])[0]


def io_first(slots):
    """スロット 0..k-1 のうち最初に公開 IO 全通過したスロット（early-stop ON の停止点）。"""
    for s in slots:
        if s.get('public_verdict') == 'pass' and s.get('public_n_tot', 0) > 0:
            return s
    return None


def hidden_pass(scores_row, slot):
    return bool(scores_row['scores'][str(slot)]['pass'])


# ---- 統計ユーティリティ（scipy 非依存） -----------------------------------
def mcnemar_exact(b, c):
    """両側 exact McNemar p（不一致ペア b, c のみで計算）。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1))
    p = min(1.0, 2.0 * tail / (2 ** n))
    return p


def pct(x):
    return round(100.0 * x, 4)


def quantile(xs, q):
    if not xs:
        return float('nan')
    ys = sorted(xs)
    if len(ys) == 1:
        return ys[0]
    pos = q * (len(ys) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ys) - 1)
    frac = pos - lo
    return ys[lo] * (1 - frac) + ys[hi] * frac


def dist(xs):
    """平均・中央値・p90・合計・件数."""
    if not xs:
        return {'n': 0}
    return {
        'n': len(xs),
        'mean': round(sum(xs) / len(xs), 4),
        'median': round(quantile(xs, 0.5), 4),
        'p90': round(quantile(xs, 0.9), 4),
        'max': round(max(xs), 4),
        'total': round(sum(xs), 2),
    }
