"""HumanEval-JS 全 161 問を「公開情報」と「隠しテスト」に完全分離して凍結する。

出力（隔離ディレクトリのみ）:
  items_full161.jsonl        : task_id, fn_name, signature, prompt, spec,
                               public_io_calls, public_io_expects, has_public_io, n_public_io, diff_tier
  tests_hidden_full161.jsonl : task_id, tests（採点専用・Phase 2 のみが読む）
  dataset_manifest.json      : SHA-256 / 件数 / 抽出失敗件数 / stop_tokens / prompt テンプレート
"""
import json, re, hashlib, statistics, argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'

PROMPT_TEMPLATE = ('Complete the JavaScript function below. Output only the full function '
                   'definition, no explanation.\n\n```js\n{raw}\n```\n')

# ------------------------------------------------------- 問題フラグ（Section 2）
# items_full161.jsonl は**凍結データ**（SHA-256 管理）なので一切書き換えない。
# フラグは読込時付与、または本モジュールのサイドカー出力で渡す。
# n=161 → 157（pub_io_bug 4） → 152（ext_dep_or_spec 5） → 149（no_pub_io 3）
TASK_FLAG_GROUPS = {
    'no_pub_io': ['HumanEval_41_car_race_collision', 'HumanEval_83_starts_one_ends',
                  'HumanEval_160_do_algebra'],
    'pub_io_bug': ['HumanEval_47_median', 'HumanEval_116_sort_array',
                   'HumanEval_133_sum_squares', 'HumanEval_142_sum_squares',
                   'HumanEval_81_numerical_letter_grade'],   # 2026-12-28: io call 'grade_equation' != fn_name
    'ext_dep_or_spec': ['HumanEval_103_rounded_avg', 'HumanEval_128_prod_signs',
                        'HumanEval_148_bf', 'HumanEval_149_sorted_list_sum',
                        'HumanEval_162_string_to_md5'],
}
FLAGS_SIDECAR = 'items_full161.flags.json'


def build_flags(items):
    """フラグ辞書を作る。``no_pub_io`` はデータから導出し、宣言リストと照合する。"""
    declared = set(TASK_FLAG_GROUPS['no_pub_io'])
    derived = {it['task_id'] for it in items if not it.get('n_public_io')}
    mismatch = sorted(declared ^ derived)     # 対称差：不一致があれば警告対象
    flags = {}
    for grp, tids in TASK_FLAG_GROUPS.items():
        for t in tids:
            flags.setdefault(t, []).append(grp)
    for t in derived:
        if 'no_pub_io' not in flags.get(t, []):
            flags.setdefault(t, []).append('no_pub_io')
    ladder = {'all': len(items)}
    ladder['minus_pub_io_bug'] = ladder['all'] - len(TASK_FLAG_GROUPS['pub_io_bug'])
    ladder['minus_ext_dep_or_spec'] = (ladder['minus_pub_io_bug']
                                       - len(TASK_FLAG_GROUPS['ext_dep_or_spec']))
    ladder['minus_no_pub_io'] = ladder['minus_ext_dep_or_spec'] - len(derived)
    return flags, mismatch, ladder


def emit_flags_sidecar(out_path=None, items_path=None):
    """サイドカーだけを書き出す（items / tests / manifest は一切触らない）。"""
    ip = Path(items_path) if items_path else (HERE / 'items_full161.jsonl')
    items = [json.loads(l) for l in open(ip, encoding='utf-8') if l.strip()]
    flags, mismatch, ladder = build_flags(items)
    doc = {'source': ip.name, 'source_sha256': sha256_file(ip), 'n_items': len(items),
           'groups': TASK_FLAG_GROUPS, 'ladder': ladder, 'flags': flags,
           'no_pub_io_mismatch': mismatch,
           'note': ('sidecar only; items_full161.jsonl is NOT modified '
                    '(frozen, SHA-256 managed)')}
    op = Path(out_path) if out_path else (HERE / FLAGS_SIDECAR)
    op.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({'wrote': str(op), 'n_items': len(items), 'ladder': ladder,
                      'n_flagged': len(flags), 'no_pub_io_mismatch': mismatch},
                     ensure_ascii=False, indent=1))
    return op


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def parse_prompt(prompt):
    """prompt コメントから (説明文, public_io_calls, public_io_expects, 抽出失敗数) を取り出す。"""
    desc, pending, calls, expects, parse_fail = [], None, [], [], 0
    for ln in prompt.splitlines():
        s = ln.strip()
        if not s.startswith('//'):
            continue
        body = s[2:].strip()
        if body.startswith('>>>'):
            if pending is not None:          # 結果行が来る前に次の >>> が来た = 抽出失敗
                parse_fail += 1
            pending = body[3:].strip()
        else:
            if pending is not None:
                calls.append(pending); expects.append(body); pending = None
            else:
                desc.append(body)
    if pending is not None:                  # 最後の >>> に結果行が無い
        parse_fail += 1
    return ' '.join(x for x in desc if x).strip(), calls, expects, parse_fail


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--flags-only', action='store_true',
                    help='items_full161.jsonl を読むだけ。サイドカー flags を書き出し、'
                         'items / tests_hidden / dataset_manifest は一切書き換えない')
    ap.add_argument('--out', default=None, help=f'サイドカー出力先（既定 {FLAGS_SIDECAR}）')
    a = ap.parse_args(argv)
    if a.flags_only:
        # 既存データは上書きしない（Section 2: 物理削除・直接編集の禁止）
        emit_flags_sidecar(a.out)
        return

    import pyarrow.parquet as pq
    rows = pq.read_table(DATA / 'humaneval-js-test.parquet').to_pylist()
    py = {r['task_id']: r['canonical_solution']
          for r in pq.read_table(DATA / 'openai_humaneval.parquet').to_pylist()}
    locs = {}
    for r in rows:
        m = re.match(r'HumanEval_(\d+)_', r['name'])
        idx = int(m.group(1)) if m else -1
        sol = py.get(f'HumanEval/{idx}', '')
        locs[r['name']] = len([l for l in sol.splitlines() if l.strip()])
    vals = sorted(locs.values())
    q1 = vals[len(vals) // 3]; q2 = vals[2 * len(vals) // 3]
    tier = lambda n: 'easy' if locs[n] <= q1 else ('medium' if locs[n] <= q2 else 'hard')

    items, hidden = [], []
    n_fail_total, n_no_io = 0, 0
    for r in rows:
        prompt = r['prompt'] or ''
        spec, calls, expects, pf = parse_prompt(prompt)
        n_fail_total += pf
        if not calls:
            n_no_io += 1
        m = re.search(r'function\s+(\w+)\s*\(', prompt)
        fn = m.group(1) if m else None
        msig = re.search(r'(async\s+)?function\s+\w+\s*\([^)]*\)', prompt)
        items.append({
            'task_id': r['name'], 'fn_name': fn, 'signature': msig.group(0) if msig else '',
            'prompt': prompt, 'spec': spec,
            'public_io_calls': calls, 'public_io_expects': expects,
            'has_public_io': bool(calls), 'n_public_io': len(calls),
            'diff_loc': locs[r['name']], 'diff_tier': tier(r['name']),
            'stop_tokens': r.get('stop_tokens'),
            'prompt_terminology': r.get('prompt_terminology'),
            'language': r.get('language'),
        })
        hidden.append({'task_id': r['name'], 'tests': r['tests']})

    ip = HERE / 'items_full161.jsonl'; hp = HERE / 'tests_hidden_full161.jsonl'
    with open(ip, 'w', encoding='utf-8') as f:
        for it in items: f.write(json.dumps(it, ensure_ascii=False) + '\n')
    with open(hp, 'w', encoding='utf-8') as f:
        for h in hidden: f.write(json.dumps(h, ensure_ascii=False) + '\n')

    tiers = {}
    for it in items: tiers[it['diff_tier']] = tiers.get(it['diff_tier'], 0) + 1
    io_dist = {}
    for it in items: io_dist[it['n_public_io']] = io_dist.get(it['n_public_io'], 0) + 1
    man = {
        'n_items': len(items), 'n_hidden': len(hidden),
        'diff_tier_counts': tiers, 'n_public_io_dist': io_dist,
        'n_items_without_public_io': n_no_io,
        'n_public_io_parse_failures': n_fail_total,
        'prompt_template': PROMPT_TEMPLATE,
        'items_sha256': sha256_file(ip), 'tests_hidden_sha256': sha256_file(hp),
        'source_parquet_sha256': sha256_file(DATA / 'humaneval-js-test.parquet'),
        'python_ref_sha256': sha256_file(DATA / 'openai_humaneval.parquet'),
        'loc_split': {'q1': q1, 'q2': q2},
        'stop_tokens_unique': sorted({json.dumps(it['stop_tokens'], ensure_ascii=False)
                                      for it in items})[:20],
    }
    (HERE / 'dataset_manifest.json').write_text(json.dumps(man, ensure_ascii=False, indent=1),
                                                encoding='utf-8')
    print(json.dumps({k: man[k] for k in ('n_items', 'diff_tier_counts', 'n_public_io_dist',
                                           'n_items_without_public_io',
                                           'n_public_io_parse_failures',
                                           'items_sha256', 'tests_hidden_sha256',
                                           'source_parquet_sha256')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
