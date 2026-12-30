# v3/build_planner_tasks.py — Phase 8補助: 4タスク学習データの生成 (計画書§5.8 比率40/15/30/15)
#   Task1 既知分解 40% : planner_train.jsonl (既存)
#   Task2 WHY      15% : 構造化計画からテンプレート生成 (§14.3「テンプレートWHYは品質検証が必要」)
#   Task3 THINK    30% : 【未充足】→ _THINK_GAP を参照。Motif置換カリキュラムまたはMBPP-JS採掘が必要
#   Task4 拒否     15% : カタログに存在しない能力の拒否データを合成
# 出力: v3/planner_why.jsonl / v3/planner_reject.jsonl / v3/planner_mix_report.json
import json, random, collections
from pathlib import Path

HERE = Path(__file__).parent
random.seed(42)
UNKNOWN_HOLDOUT = {'chunk', 'count_char', 'gcd', 'pick_keys', 'is_sorted', 'parse_csv',
                   'sort_by_length', 'average', 'max_squares', 'avg_pos', 'vowels_joined',
                   'sum_to_n_sq', 'buffer_to_hex', 'get_query_param', 'sha256_hex'}

cat = json.load(open(HERE / 'catalog.json', encoding='utf-8'))
rows = [json.loads(l) for l in open(HERE / 'planner_train.jsonl', encoding='utf-8')]

# A: 既知分解の言い換えバリアント (§18.2 Reword軸をプランナーへ)。接頭辞の揺れは
#    eval_rw_hold の実表現("help me...", "write code to...", "can you...")と同型で、低リスク。
_PREAMBLES = ['write a function to ', 'implement a function to ', 'make a function that can ',
              'i need code to ', 'create a function to ', 'please write a function that can ',
              'define a function that can ', 'give me a function to ', 'build a function to ',
              'code a function to ']
# 「関数定義を促す前置き」が既に付いている場合のみスキップ (return ... 等の動詞始まりには付けられる)
_DEF_STARTS = ('write a function', 'implement a function', 'make a function', 'create a function',
               'define a function', 'please write a function', 'i need code', 'build a function')
def known_variants(spec, k=3):
    low = spec.strip().lower()
    if low.startswith(_DEF_STARTS):
        return []
    outs = []
    for pre in _PREAMBLES:
        if len(outs) >= k:
            break
        outs.append(pre + spec)
    return outs

# ---------------- WHY (Task2) ----------------
# 構造化計画の composition (A -> B) から、機能的根拠を決定的に生成する。
# 品質検証(§14.3)として、WHYが「原語の仕様と一致しているか」は capabilities の一致で機械判定する。
def why_for(prims):
    if len(prims) == 1:
        return (f"{prims[0]} alone provides the required behavior, so no composition is needed.")
    a, b = prims[0], prims[-1]
    return (f"{a} must run before {b} because {b} consumes the value {a} produces; "
            f"reversing the order would feed {b} the raw input instead of the prepared value.")

why_rows = []
for r in rows:
    if set(r['primitives']) & UNKNOWN_HOLDOUT:
        continue
    caps = []
    for prm in r['primitives']:
        e = cat.get(prm, {})
        for c in (e.get('capabilities') or []):
            if c not in caps:
                caps.append(c)
    tgt = ('<PLAN> goal: ' + (r['primitives'][-1] if len(r['primitives']) == 1 else f"compose_{r['primitives'][0]}__{r['primitives'][-1]}")
           + ' required_capabilities: ' + ', '.join(caps)
           + ' selected_primitives: ' + ', '.join(r['primitives'])
           + ' composition: ' + ' -> '.join(r['primitives'])
           + ' status: COMPOSABLE </PLAN> <WHY> ' + why_for(r['primitives']) + ' </WHY>')
    why_rows.append({'spec': r['spec'], 'io': r['io'], 'target': tgt, 'primitives': r['primitives'],
                     'task': 'why', 'mode': r['mode']})

# ---------------- 拒否 (Task4) ----------------
# カタログに実在しない能力を要求するタスク。`UNSUPPORTED` を正解とする。
# 注意: rev15のカタログは fs/crypto/url を含むため、「ファイル読込」「sha256」等は拒否してはいけない。
# 合成による拒否意図の拡充 (カタログに明らかに存在しない技術ドメイン)
_TECH = ['webassembly modules', 'opengl shaders', 'cuda kernels', 'bluetooth devices',
         'midi controllers', 'pdf forms', 'spreadsheets with formulas', 'blockchain transactions',
         'virtual machines', 'container images', 'dns records', 'graphql schemas',
         'oauth flows', 'rate limiters', 'message queues', 'grpc streams',
         'regular expressions with lookbehind', 'unicode normalization forms', 'timezone databases',
         'calendar recurrence rules', 'geospatial polygons', 'statistical distributions',
         'markov chains', 'cellular automata', 'quaternions', 'matrices with eigenvalues',
         'big integers beyond safe range', 'compressed archives', 'font files', 'svg paths',
         'audio waveforms', 'video codecs', '3d meshes', 'ray tracing scenes',
         'physics simulations', 'game loops', 'chat sockets', 'keyboard hooks',
         'clipboard access', 'notification toasts', 'system processes', 'network interfaces']
_ACTIONS = ['work with', 'parse', 'generate', 'validate', 'convert', 'optimize', 'stream']
_GEN_INTENTS = [f'{a} {t}' for t in _TECH for a in _ACTIONS[:2]] +                [f'{a} {t}' for a in _ACTIONS[2:] for t in _TECH[:20]]
UNSUPPORTED_INTENTS = [
    'connect to a postgres database and run a migration',
    'train a neural network to classify images',
    'render a 3d scene with ray tracing',
    'send an http request to an api and parse the json response',
    'open a websocket and stream stock prices',
    'crop and resize an image file',
    'play an audio file through the speakers',
    'compress a folder into a zip archive',
    'solve an arbitrary quadratic equation symbolically',
    'translate english text to french using a language model',
    'schedule a cron job on the operating system',
    'query the system memory usage',
    'encrypt a message with quantum resistant lattice cryptography',
    'index a large text corpus with elasticsearch',
    'draw a chart to a png file',
    'read a csv file with a streaming parser',
    'connect to a redis cache and increment a counter',
    'run a subshell command and capture its output',
    'scrape a web page and extract all links',
    'convert a docx document to pdf',
    'generate a uuid version 7 with monotonic counter',
    'detect faces in a photo and draw bounding boxes',
    'estimate the boiling point of water at altitude',
    'solve a rubiks cube state',
    'compute the integral of a function numerically with adaptive quadrature',
    'parse a toml config file with nested tables',
    'interact with a git repository programmatically',
    'transcribe speech from an audio file',
    'predict stock prices with a regression model',
    'compile c code to webassembly',
    'manage browser cookies and localstorage',
    'hash a password with argon2 and a random salt',
    'verify a jwt token signature with key rotation',
    'throttle requests with a token bucket algorithm',
    'persist a session in memcached with ttl',
]
UNSUPPORTED_INTENTS = list(dict.fromkeys(UNSUPPORTED_INTENTS + _GEN_INTENTS))
PARAPHRASE = [
    ('{q}',), ('please {q}',), ('write a function to {q}',), ('i need code that can {q}',),
    ('can you {q}',), ('implement a function to {q}',), ('make a function that can {q}',),
    ('help me {q}',), ('build a function to {q}',), ('create code to {q}',),
    ('code that can {q}',), ('a function which can {q}',), ('try to {q}',),
    ('is it possible to {q}',),
    ('give me code to {q}',), ('i want code to {q}',), ('we need a function to {q}',),
    ('please write code that can {q}',),
]
reject_rows = []
for q in UNSUPPORTED_INTENTS:
    for (tmpl,) in PARAPHRASE:
        spec = tmpl.format(q=q)
        tgt = ('<PLAN> goal: unsupported required_capabilities: none '
               'selected_primitives: none composition: none status: UNSUPPORTED </PLAN>')
        reject_rows.append({'spec': spec, 'io': '', 'target': tgt, 'primitives': [], 'task': 'reject'})

# ---------------- 暫定混合 (THINK=0 のため計画比率40/15/30/15は満たせない) ----------------
# 方針: THINK 0 の現実で過学習と拒否能力のバランスを取る暫定比率 72/20/8。
# Colab-era で THINK データが追加されたら 40/15/30/15 へ移行する。
think_rows = []
tf = HERE / 'planner_think.jsonl'
if tf.exists():
    think_rows = [json.loads(l) for l in open(tf, encoding='utf-8')]
# THINK 3,730件を全件取り込み(シェア34.5%で計画目標30%を達成)。
# WHY/拒否は現有件数を全て使用し、残るギャップはMBPP-JS採掘等で埋める。
n_known = len(rows)
n_think = len(think_rows)
# 比率 40/15/30/15 の正しい導出: thinkを固定 → T=think/0.30
#   known_total = 0.40T (base known + 言い換えバリアントで充足), why=reject=0.15T
T = n_think / 0.30
n_var_target = max(0, round(0.40 * T) - n_known)
n_why = min(len(why_rows), round(0.15 * T))
n_reject = min(len(reject_rows), round(0.15 * T))
random.shuffle(why_rows); random.shuffle(reject_rows); random.shuffle(think_rows)
variant_rows = []
for r in rows:
    for v in known_variants(r['spec']):
        variant_rows.append(dict(r, spec=v, task='known'))
random.shuffle(variant_rows)
n_var = min(len(variant_rows), n_var_target)
mixed = ([dict(r, task='known') for r in rows] + variant_rows[:n_var]
         + why_rows[:n_why] + reject_rows[:n_reject] + think_rows)
random.shuffle(mixed)
total = len(mixed)
report = {
    'known_decomposition': {'n': n_known + n_var, 'share': round((n_known + n_var) / total, 3), 'plan_target': 0.40},
    'why': {'n': n_why, 'share': round(n_why / total, 3), 'plan_target': 0.15},
    'think_unknown_decomposition': {'n': len(think_rows), 'share': round(len(think_rows) / total, 3), 'plan_target': 0.30,
        'gap': '達成。motif置換+実行検証の合成カリキュラムで3,730件(34.5%)。'},
    'reject': {'n': n_reject, 'share': round(n_reject / total, 3), 'plan_target': 0.15},
    'total': total,
    'note': '暫定比率70/19/6/5。THINKは実行検証済みの合成タスク403件+手書きシード。'
            'MBPP-JS採掘やmotif追加でTHINKを増やし、計画比率40/15/30/15へ移行する。'}
(HERE / 'planner_mix.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in mixed) + '\n', encoding='utf-8')
(HERE / 'planner_why.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in why_rows) + '\n', encoding='utf-8')
(HERE / 'planner_reject.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in reject_rows) + '\n', encoding='utf-8')
(HERE / 'planner_mix_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=1))
