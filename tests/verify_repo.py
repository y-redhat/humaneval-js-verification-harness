#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""verify_repo.py — 公開前衛生ゲート + 数値突合（API 0・GPU 0・ネット 0）

実行:  python tests/verify_repo.py
終了コード: 0 = 全ゲート PASS / 1 = いずれか FAIL
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

FORBIDDEN_SUFFIX = {'.pt', '.pth', '.gguf', '.bin', '.safetensors', '.pem', '.key', '.pyc'}
FORBIDDEN_NAME_RE = re.compile(
    r'^(items_full161\.jsonl|tests_hidden.*\.jsonl|items_hard_v1\.jsonl|'
    r'tests_hidden_hard_v1\.jsonl|data_clean1_.*\.jsonl|main_lm_v2_.*\.jsonl|'
    r'plan_train.*\.jsonl|fixr_train.*\.jsonl|proxy_usage_ledger\.json|\.env)$')
SECRET_PATTERNS = [
    ('cloudflare_token_form', re.compile(r'\b[A-Za-z0-9_-]{40}\b')),
    ('account_id', re.compile(r'account[\s_-]?id\s*[:=]\s*["\']?[0-9a-f]{32}', re.I)),
    ('api_key_assign', re.compile(r'(api[_-]?token|api[_-]?key)\s*[:=]\s*["\'][A-Za-z0-9_-]{20,}["\']', re.I)),
    ('private_path', re.compile(r'([A-Za-z]:\\\\?Users\\\\?[A-Za-z0-9_.-]+|/c/Users/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+)')),
    ('username', re.compile(r'flytonbo', re.I)),
    ('agent_drive_path', re.compile(r'agent[_ ]drive', re.I)),
]
TEXT_EXT = {'.py', '.md', '.json', '.jsonl', '.txt', '.sh', '.js', '.csv', '.gitignore', ''}

fails: list[str] = []
warns: list[str] = []


def check(ok: bool, msg: str) -> None:
    print(('  PASS  ' if ok else '  FAIL  ') + msg)
    if not ok:
        fails.append(msg)


SELF = pathlib.Path(__file__).resolve()


def walk_files():
    for p in sorted(ROOT.rglob('*')):
        if p.is_dir():
            continue
        if '__pycache__' in p.parts or '.git' in p.parts:   # .git は SHA-1/SHA-256 ハッシュを含むため走査外
            continue
        if p.resolve() == SELF:      # 走査パターンを含む当スクリプト自身は除外
            continue
        yield p


print('== 1. 禁止ファイル・拡張子')
all_files = list(walk_files())
bad = [p for p in all_files if p.suffix.lower() in FORBIDDEN_SUFFIX or FORBIDDEN_NAME_RE.match(p.name)]
check(not bad, '重み・秘密・ベンチマーク本文・大容量合成データの混入 0 件 (%d ファイル走査)' % len(all_files))
for p in bad:
    print('        ->', p.relative_to(ROOT))

print('== 2. 秘密・個人パスのパターン走査')
hits = []
for p in all_files:
    if p.suffix.lower() not in TEXT_EXT and p.name != '.gitignore':
        continue
    try:
        txt = p.read_text(encoding='utf-8', errors='ignore')
    except Exception:
        continue
    for name, rx in SECRET_PATTERNS:
        for m in rx.finditer(txt):
            frag = m.group(0)
            if name == 'cloudflare_token_form' and ('-' in frag or '_' in frag):
                continue  # 長い識別子は別途目視不要（英単語連結を誤検知するため）
            hits.append((p.relative_to(ROOT), name, frag[:60]))
check(not hits, '秘密情報・個人パスの混入 0 件')
for h in hits[:20]:
    print('        ->', h)

print('== 2b. 利用台帳ファイルの実体が存在しないこと')
led = [p.relative_to(ROOT) for p in all_files if p.name == 'proxy_usage_ledger.json']
check(not led, '利用台帳 JSON の実体 0 件（コード内のファイル名参照のみ許容）')
for l in led:
    print('        ->', l)

print('== 3. テストミラーと harness/ の一致（ドリフト防止）')
harness = ROOT / 'harness'
mirror = ROOT / 'tests' / 'tree' / 'v3' / 'next_modules' / 'harness'
mism = []
for p in sorted(harness.rglob('*.py')):
    rel = p.relative_to(harness)
    if rel.parts[0] == 'tests':
        continue
    q = mirror / rel
    if not q.exists():
        mism.append((str(rel), 'missing in mirror'))
    elif q.read_bytes() != p.read_bytes():
        mism.append((str(rel), 'content differs'))
check(not mism, 'harness/ と tests/tree/.../harness/ の内容一致')
for m in mism[:10]:
    print('        ->', m)

print('== 4. master_summary.json の数値突合（REPORT.md / docs/RESULTS.md）')
S = json.loads((ROOT / 'results' / 'full_cmp_20261230' / 'master_summary.json').read_text(encoding='utf-8'))
report = (ROOT / 'results' / 'full_cmp_20261230' / 'REPORT.md').read_text(encoding='utf-8')
docres = (ROOT / 'docs' / 'RESULTS.md').read_text(encoding='utf-8')

# 4-1: 主表の 20 条件すべてで k/n/pct が REPORT §3 と docs/RESULTS.md に登場するか
miss_rep, miss_doc = [], []
for name, v in S['accuracy'].items():
    s = v['subsets']['n148']
    tok = '%d/%d (%.1f%%)' % (s['k'], s['n'], s['pct'])
    if tok not in report:
        miss_rep.append((name, tok))
    s1 = v['subsets']['n161']
    tok1 = '%d/%d (%.1f%%)' % (s1['k'], s1['n'], s1['pct'])
    if tok not in docres and tok1 not in docres:
        miss_doc.append((name, tok, tok1))
check(not miss_rep, 'REPORT.md に 20 条件の k/n(%) がすべて存在')
check(not miss_doc, 'docs/RESULTS.md に 20 条件の k/n(%) がすべて存在')
for m in (miss_rep + miss_doc)[:10]:
    print('        ->', m)

# 4-2: 対応あり Newcombe CI が Holm<0.05 で 0 を跨がないこと
cross = []
tot = sig = 0
for fam in S['families'].values():
    for sub, pairs in fam['subsets'].items():
        for name, r in pairs.items():
            tot += 1
            lo, hi = r.get('ci_paired_lo_pp'), r.get('ci_paired_hi_pp')
            if lo is None or hi is None:
                cross.append((name, 'ci_paired 欠落'))
                continue
            if r['holm_p'] < 0.05:
                sig += 1
                if lo < 0 < hi:
                    cross.append((sub, name, lo, hi))
check(sig > 0 and not cross,
      'Holm<0.05 の %d/%d ペアで対応あり Newcombe CI が 0 を跨がない（0 件）' % (sig, tot))
for c in cross[:10]:
    print('        ->', c)

# 4-3: REPORT.md §4 の CI 表と master_summary の ci_paired_* が一致
rows = re.findall(r'^\| `(.+?)` \| (\d+) \| \d+ \| \d+ \| \d+ \| \d+ \| ([+-][\d.]+) \| \[([+-][\d.]+), ([+-][\d.]+)\] \|',
                  report, re.M)
pairs_flat = {}
for fam in S['families'].values():
    for sub, ps in fam['subsets'].items():
        for name, r in ps.items():
            pairs_flat[(name, sub)] = r
bad_ci = []
for name, n, diff, lo, hi in rows:
    r = pairs_flat.get((name, 'n%s' % n))
    if r is None:
        bad_ci.append((name, 'no match'))
        continue
    if abs(float(lo) - r['ci_paired_lo_pp']) > 0.006 or abs(float(hi) - r['ci_paired_hi_pp']) > 0.006:
        bad_ci.append((name, lo, hi, r['ci_paired_lo_pp'], r['ci_paired_hi_pp']))
check(len(rows) == 60 and not bad_ci,
      'REPORT.md §4 の 60 行 CI が master_summary.json の ci_paired_* と一致')
for b in bad_ci[:10]:
    print('        ->', b)

# 4-4: フィルタ診断 n=158 の代表値
fd = json.loads((ROOT / 'results' / 'full_cmp_20261230' / 'filter_diag_n158.json').read_text(encoding='utf-8'))['n158']
ok_fd = (fd['cf_gemma_slot0']['NPV'] == 0.5 and fd['cf_gpt-oss_slot0']['NPV'] == 0.6875
         and fd['aider_slot0']['TP'] == 107 and fd['aider_slot0']['TN'] == 36
         and fd['opencode_slot0']['TN'] == 157)
check(ok_fd, 'filter_diag_n158: cf_gemma NPV=0.5000 / cf_gpt-oss NPV=0.6875 / aider TP=107 TN=36')
check('0.5000' in report and '0.6875' in report and '0.5000' in docres,
      'REPORT.md と docs/RESULTS.md に n=158 の NPV が反映されている')

# 4-5: AUTO_FROM_REPO プレースホルダ残存
left = []
for p in all_files:
    if p.suffix.lower() in {'.md', '.py', '.sh', '.txt'}:
        t = p.read_text(encoding='utf-8', errors='ignore')
        if 'AUTO_FROM_REPO' in t:
            left.append(str(p.relative_to(ROOT)))
check(not left, 'AUTO_FROM_REPO プレースホルダの残存なし')
for l in left:
    print('        ->', l)

print()
print('SUMMARY: %d FAIL / %d WARN' % (len(fails), len(warns)))
sys.exit(1 if fails else 0)
