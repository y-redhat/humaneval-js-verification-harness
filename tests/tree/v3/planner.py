# v3/planner.py — Phase 8: 推論プランナー (Encoder-Decoder, 計画書V3.2 §5/§15)
#   入力: TASK(SPEC) + CATALOG(Retrievalで上位Kの原語)
#   出力: <PLAN> goal / required_capabilities / selected_primitives / composition / status </PLAN>
#   Stage3とは独立。tok.model を共有 (§5.2)。
# 使い方:
#   python v3/planner.py --train --size 5M [--epochs 12]
#   python v3/planner.py --eval v3/planner_5M.pt
import json, math, re, sys, time, random, hashlib, os
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
import sentencepiece as spm

HERE = Path(__file__).parent
from config import ART, TOK, STAGE3_CKPT, STAGE4_CKPT, GENERATION
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

# ---------------- 能力(capability)語彙: 原語仕様から決定的に付与 ----------------
CAP_RULES = [
    ('file_io', ('file', 'read_text', 'write', 'file_exists', 'file_size', 'directory', 'line')),
    ('path_ops', ('path', 'dirname', 'basename', 'extname', 'join_path', 'absolute', 'relative', 'parse')),
    ('url_ops', ('url', 'hostname', 'query param', 'protocol', 'href', 'pathname')),
    ('crypto_hash', ('hash', 'md5', 'sha256', 'sha512', 'hmac', 'digest', 'base64', 'hex', 'buffer')),
    ('arithmetic', ('sum of', 'add', 'subtract', 'multiply', 'divide', 'modulo', 'power', 'square', 'average',
                    'mean', 'product', 'factorial', 'fibonacci', 'max', 'min', 'abs', 'round', 'clamp', 'sign')),
    ('filtering', ('filter', 'keep only', 'even', 'positive', 'negative', 'unique')),
    ('mapping', ('map', 'each element', 'double', 'square every', 'transform')),
    ('aggregation', ('sum', 'reduce', 'total', 'aggregate', 'max', 'min', 'product')),
    ('counting', ('count', 'how many', 'number of', 'length', 'size')),
    ('string_ops', ('string', 'character', 'uppercase', 'lowercase', 'case', 'vowel', 'digit', 'word', 'palindrome')),
    ('splitting', ('split', 'separate', 'divide into parts', 'csv')),
    ('joining', ('join', 'concatenate', 'combine strings', 'merge')),
    ('comparison', ('compare', 'greater', 'less', 'sorted', 'ascending', 'descending', 'order')),
    ('sorting', ('sort', 'order by', 'ascending', 'descending')),
    ('iteration', ('loop', 'iterate', 'repeat', 'each', 'every')),
    ('range_slicing', ('slice', 'subarray', 'range', 'first n', 'last n', 'chunk', 'every other')),
    ('collection', ('collect', 'array', 'list', 'gather')),
    ('key_enumeration', ('key', 'keys of', 'object')),
    ('object_ops', ('object', 'property', 'invert', 'omit', 'clone', 'merge objects')),
    ('normalization', ('trim', 'normalize', 'clamp', 'canonical')),
    ('searching', ('find', 'index', 'search', 'contains', 'lookup', 'first')),
    ('pattern_matching', ('palindrome', 'anagram', 'prime', 'leap', 'fizzbuzz')),
]


_CAP_DICT = None
# 既定の明示辞書（169原語→能力タグ）。--cap-dict を付け忘れても旧 CAP_RULES に戻らないようにする。
DEFAULT_CAP_DICT = HERE / 'data_clean1' / 'primitive_capabilities.json'
_CAP_DICT_OFF = {'0', 'off', 'false', 'none', 'no'}


def load_cap_dict(path=None):
    """原語→能力タグの明示辞書を有効化する。
    優先順位: 引数 path > 環境変数 PLANNER_CAP_DICT > 既定 DEFAULT_CAP_DICT。
    PLANNER_CAP_DICT=off/0 で無効化し、旧キーワード規則 CAP_RULES に戻せる。
    明示指定なのにファイルが無い場合は例外、既定辞書が無い場合は警告して旧規則にフォールバック。"""
    global _CAP_DICT
    env = os.environ.get('PLANNER_CAP_DICT')
    explicit = True
    if path:
        src = path
    elif env:
        if env.strip().lower() in _CAP_DICT_OFF:
            _CAP_DICT = None
            return None
        src = env
    else:
        src = str(DEFAULT_CAP_DICT)
        explicit = False
    if not Path(src).exists():
        if explicit:
            raise FileNotFoundError(f'cap dict not found: {src}')
        print(f'[planner] WARNING: default cap dict not found ({src}); '
              f'falling back to legacy CAP_RULES', file=sys.stderr)
        _CAP_DICT = None
        return None
    with open(src, encoding='utf-8') as f:
        d = json.load(f)
    _CAP_DICT = {k: v for k, v in d.items() if not k.startswith('_')}
    return _CAP_DICT


def capabilities_of(entry):
    pid = entry.get('id')
    if _CAP_DICT is not None:
        if pid not in _CAP_DICT:
            raise KeyError(f'capabilities_of: {pid} not in capabilities dict')
        return list(_CAP_DICT[pid])[:2] or ['transformation']
    text = (entry.get('description', '') + ' ' + (pid or '')).lower()
    caps = [c for c, kws in CAP_RULES if any(k in text for k in kws)]
    return caps[:2] or ['transformation']


# import 時に既定辞書を有効化する（--cap-dict 未指定でも旧 CAP_RULES の誤付与を復活させない）
load_cap_dict()


# ---------------- tokenizer ----------------
SP = spm.SentencePieceProcessor(model_file=str(ART / 'tok.model'))
PAD, BOS, EOS = 0, 1, 2
MAX_IN, MAX_OUT = 480, 320


def enc(t, n=MAX_IN):
    ids = SP.encode(t)[:n]
    return ids + [EOS]


def dec_tokens(t, n=MAX_OUT):
    ids = SP.encode(t)[:n]
    return [BOS] + ids + [EOS]


def build_target(row, catalog):
    prims = row['primitives']
    caps = []
    for p in prims:
        for c in capabilities_of(catalog.get(p, {'id': p})):
            if c not in caps:
                caps.append(c)
    if _CAP_DICT is not None:
        caps = sorted(set(caps))[:3]
    goal = prims[-1] if len(prims) == 1 else f'compose_{prims[0]}__{prims[-1]}'
    return ('<PLAN> goal: ' + goal + ' required_capabilities: ' + ', '.join(caps) +
            ' selected_primitives: ' + ', '.join(prims) +
            ' composition: ' + ' -> '.join(prims) +
            ' status: COMPOSABLE </PLAN>')


def parse_composition(text):
    """<PLAN>の composition フィールドから式(案B)またはチェーン(a -> b)を取り出す"""
    m = re.search(r'composition:\s*(.*?)\s*status:', text, re.S)
    if not m:
        return None
    comp = m.group(1).strip()
    return comp or None


def parse_status(text):
    """<PLAN>のstatusから明示的拒否を検出する (§12.5 能動的UNSUPPORTED)"""
    m = re.search(r'status:\s*(\w+)', text)
    return m.group(1).upper() if m else None


def parse_target(text):
    m = re.search(r'selected_primitives:\s*(.*?)\s*(composition:|</PLAN>)', text, re.S)
    if not m:
        return []
    prims = [p.strip() for p in m.group(1).split(',') if p.strip()]
    # 拒否出力 (Task4): none / UNSUPPORTED は空計画として扱う
    if not prims or prims[0].lower() in ('none', 'unsupported', 'too_complex'):
        return []
    return prims


# ---------------- モデル ----------------
class MHA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dh = h, d // h
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))

    def forward(self, x, kv=None, mask=None):
        """mask: bool, broadcastable to (B, h, T, S)。True=参照可"""
        B, T, _ = x.shape
        src = kv if kv is not None else x
        S = src.shape[1]
        q = self.q(x).view(B, T, self.h, self.dh).transpose(1, 2)
        k = self.k(src).view(B, S, self.h, self.dh).transpose(1, 2)
        v = self.v(src).view(B, S, self.h, self.dh).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        if mask is not None:
            att = att.masked_fill(~mask.bool(), torch.finfo(att.dtype).min)
        return self.o((F.softmax(att, -1) @ v).transpose(1, 2).reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, d, h, ff, cross=False, dropout=0.0):
        super().__init__()
        self.n1, self.n2, self.n3 = (nn.LayerNorm(d) for _ in range(3))
        self.self_att = MHA(d, h)
        self.cross = MHA(d, h) if cross else None
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem=None, mask=None, mem_mask=None):
        x = x + self.drop(self.self_att(self.n1(x), mask=mask))
        if self.cross is not None and mem is not None:
            x = x + self.drop(self.cross(self.n2(x), kv=mem, mask=mem_mask))
        return x + self.drop(self.ff(self.n3(x)))


class Planner(nn.Module):
    def __init__(self, vocab, d=256, enc_l=3, dec_l=3, h=4, ff=1024, ctx=256, dropout=0.0):
        super().__init__()
        self.vocab, self.d, self.ctx = vocab, d, ctx
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.emb_drop = nn.Dropout(dropout)
        self.enc = nn.ModuleList([Block(d, h, ff, dropout=dropout) for _ in range(enc_l)])
        self.dec = nn.ModuleList([Block(d, h, ff, cross=True, dropout=dropout) for _ in range(dec_l)])
        self.ln_e, self.ln_d = nn.LayerNorm(d), nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab, bias=False)
        self.out.weight = self.emb.weight

    def encode(self, src, src_mask=None):
        T = src.shape[1]
        x = self.emb_drop(self.emb(src) + self.pos(torch.arange(T, device=src.device)[None]))
        pm = src_mask[:, None, None, :] if src_mask is not None else None
        for b in self.enc:
            x = b(x, mask=pm)
        return self.ln_e(x)

    def decode(self, tgt, mem, tgt_mask=None, src_mask=None):
        T = tgt.shape[1]
        x = self.emb_drop(self.emb(tgt) + self.pos(torch.arange(T, device=tgt.device)[None]))
        pm = causal(T).to(tgt.device).view(1, 1, T, T)
        if tgt_mask is not None:
            pm = pm & tgt_mask[:, None, None, :].bool()
        mm = src_mask[:, None, None, :] if src_mask is not None else None
        for b in self.dec:
            x = b(x, mem=mem, mask=pm, mem_mask=mm)
        return self.out(self.ln_d(x))


def causal(T):
    return torch.tril(torch.ones(T, T, dtype=torch.bool))


def pad_batch(seqs, pad=0):
    m = max(len(s) for s in seqs)
    out = torch.full((len(seqs), m), pad, dtype=torch.long)
    mask = torch.zeros(len(seqs), m, dtype=torch.bool)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = True
    return out, mask


# ---------------- データ ----------------
_DEF_POOL = None
def _def_pool():
    global _DEF_POOL
    if _DEF_POOL is None:
        f = HERE / 'definitions_variants.json'
        _DEF_POOL = json.load(open(f, encoding='utf-8')) if f.exists() else {}
    return _DEF_POOL


def definitions_block(catalog, top_ids, seed=None):
    """DEFINITIONS ブロック。seedがあれば原語ごとに定義言い替えバリアントを決定的に選ぶ (質の次元①)"""
    pool = _def_pool()
    defs = []
    for pid in top_ids:
        vs = pool.get(pid)
        if vs and seed is not None:
            h = int(hashlib.md5((str(seed) + '|' + pid).encode()).hexdigest(), 16)
            defs.append(vs[h % len(vs)])
        elif vs:
            defs.append(vs[0])                      # seedなし=V0 (engine推論形式)
        else:
            e = catalog.get(pid, {})
            sig = 'x'.join(str(t) for t in e.get('input_types', [])) + '->' + str(e.get('output_type'))
            defs.append(f"{pid}({sig}): {e.get('description', '')[:80]}")
    return ' DEFINITIONS: ' + ' ; '.join(defs)


def retrieval_list(spec, ids, E, texts, k=10):
    from retrieval import lexical_scores
    s = lexical_scores(spec, ids, texts)
    order = s.argsort()[::-1][:k]
    return [ids[i] for i in order]


def make_rows(path, catalog, ids=None, texts=None, k=10, gold_in_catalog=True, definitions=False):
    rows = [json.loads(l) for l in open(path, encoding='utf-8')]
    out = []
    for r in rows:
        cat_list = retrieval_list(r['spec'], ids, None, texts, k) if ids else []
        src = 'TASK: ' + r['spec'] + ' CATALOG: ' + ', '.join(cat_list)
        if definitions and ids:
            src += definitions_block(catalog, cat_list, seed=r['spec'])
        tgt = r['target'] if 'target' in r else build_target(r, catalog)   # WHY/拒否行はtargetを持つ
        out.append({'src': src, 'tgt': tgt, 'primitives': r['primitives'], 'spec': r['spec'],
                    'mode': r.get('mode', 'FAST' if len(r['primitives']) == 1 else 'PLAN'),
                    'task': r.get('task', 'known'),
                    'composition_expr': r.get('composition_expr')})
    return out


def collate(rows):
    srcs = [enc(r['src']) for r in rows]
    tgts = [dec_tokens(r['tgt']) for r in rows]
    s, sm = pad_batch(srcs)
    t_in = pad_batch([t[:-1] for t in tgts])
    t_out = pad_batch([t[1:] for t in tgts])
    return s, sm, t_in[0], t_in[1], t_out[0], torch.tensor([[x == EOS for x in t] for t in
                                                            [t[1:] + [EOS] * (t_out[1].shape[1] - len(t) + 1) for t in tgts]])


def build_index_cache(bundle_dir):
    """バンドル(catalog.json のみ)から字句検索用のインデックスを作る。埋め込みは不要。
    §18.5の実測でStage3埋め込みより字句一致が優れていたため (v3/FINDINGS.md §7)。"""
    bundle_dir = Path(bundle_dir)
    cat = json.load(open(bundle_dir / 'catalog.json', encoding='utf-8'))
    from retrieval import index_text
    ids = list(cat.keys())
    texts = [index_text(cat[i]) for i in ids]
    return ids, None, texts


def load_splits(catalog, ids, texts, definitions=False):
    # 4タスク混合(known/WHY/THINK/拒否)があれば優先 (§5.8 比率)
    mix = HERE / 'planner_mix.jsonl'
    src = mix if mix.exists() else (HERE / 'planner_train.jsonl')
    all_rows = make_rows(src, catalog, ids, texts, definitions=definitions)
    tr, va = [], []
    for r in all_rows:
        # 暗記検出を2軸で行う: spec軸(仕様→計画の暗記) + 式軸(THINK式の暗記)。
        # 式軸は同一式の別言い換えが train/val に分かれることを防ぎつつ、
        # 「式を覚えたが spec が新規」のケースも val 側に置いて検出できるようにする。
        expr = r.get('composition_expr') or ''
        if expr:
            # 式を持つ行(THINK)は式軸のみで分割: 同一式の別言い換えが両側に分かれるのを防ぐ
            h = int(hashlib.md5(expr.encode()).hexdigest(), 16) % 10
        else:
            # 式を持たない行(known/WHY/拒否)はspec軸で分割
            h = int(hashlib.md5(r['spec'].encode()).hexdigest(), 16) % 10
        (va if h == 0 else tr).append(r)
    e_rw = make_rows(HERE / 'planner_eval_rw.jsonl', catalog, ids, texts, definitions=definitions)
    e_comp = make_rows(HERE / 'planner_eval_comp.jsonl', catalog, ids, texts, definitions=definitions)
    e_hold = make_rows(HERE / 'planner_eval_comp_holdout.jsonl', catalog, ids, texts, definitions=definitions)
    evs = {'reword': e_rw, 'composition_holdout': e_hold}
    sf = HERE / 'planner_eval_comp_seen.jsonl'
    if sf.exists():          # train既知ペア (暗記ギャップ測定用)。comp == holdout バグ修正の代替
        evs['composition_seen'] = make_rows(sf, catalog, ids, texts, definitions=definitions)
    if e_comp and not e_hold:  # 旧バンドル互換
        evs['composition'] = e_comp
    return tr, va, evs


# ---------------- 学習 ----------------
def train(size='5M', epochs=12, bs=32, lr=1e-3, seed=42, train_rows=None, val_rows=None,
          eval_sets=None, tag=None, eval_limit=None, dropout=0.0, label_smoothing=0.0):
    torch.manual_seed(seed)
    random.seed(seed)
    if train_rows is None:
        catalog = json.load(open(HERE / 'catalog.json', encoding='utf-8'))
        from retrieval import build_index
        ids, E, texts = build_index()
        tr, va, evs = load_splits(catalog, ids, texts)
    else:
        tr, va, evs = train_rows, val_rows, eval_sets
    tag = tag or size
    # ctx は MAX_IN+MAX_OUT をカバーする必要がある (位置エンコーディング)
    sizes = {'1M': dict(d=128, enc_l=2, dec_l=2, h=4, ff=512, ctx=520),
             '5M': dict(d=256, enc_l=3, dec_l=3, h=4, ff=1024, ctx=520),
             '10M': dict(d=320, enc_l=4, dec_l=4, h=8, ff=1280, ctx=520)}
    m = Planner(SP.get_piece_size(), **sizes[size], dropout=dropout).to(DEV)
    n_par = sum(p.numel() for p in m.parameters())
    print(f'planner {size}: {n_par/1e6:.2f}M params | train {len(tr)} val {len(va)}', flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    steps = max(1, len(tr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps * epochs)
    best = 1e9
    hist = []
    for ep in range(1, epochs + 1):
        random.shuffle(tr)
        t0, tot = time.time(), 0.0
        for i in range(steps):
            batch = tr[i * bs:(i + 1) * bs]
            s, sm, tin, tinm, tout, tmask = collate(batch)
            s, sm, tin, tinm, tout = s.to(DEV), sm.to(DEV), tin.to(DEV), tinm.to(DEV), tout.to(DEV)
            mem = m.encode(s, sm)
            logits = m.decode(tin, mem, tgt_mask=tinm, src_mask=sm)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tout.reshape(-1), ignore_index=0,
                                   label_smoothing=label_smoothing)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss)
        vl = evaluate_loss(m, va)
        print(f'ep{ep} train={tot/steps:.3f} val={vl:.3f} {time.time()-t0:.0f}s', flush=True)
        hist.append({'epoch': ep, 'train': tot / steps, 'val': vl})
        if vl < best:
            best = vl
            sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
            torch.save({'state': sd, 'cfg': sizes[size], 'size': size, 'dropout': dropout,
                        'label_smoothing': label_smoothing,
                        'vocab': SP.get_piece_size()}, HERE / f'planner_{tag}.pt')
    ck = torch.load(HERE / f'planner_{tag}.pt', weights_only=False)
    m.load_state_dict(ck['state'])
    res = eval_model(m, evs, limit=eval_limit)
    out = {'size': size, 'params': n_par, 'epochs': epochs, 'history': hist, 'eval': res, 'tag': tag,
           'eval_limit': eval_limit or 'full',
           # rev: 実効設定を必ずレポートへ記録（seed渡し忘れ事故の再発防止）
           'seed': seed, 'lr': lr, 'dropout': dropout, 'label_smoothing': label_smoothing,
           'bs': bs, 'weight_decay': 0.01, 'train_rows': (len(train_rows) if train_rows is not None else None)}
    (HERE / f'planner_{tag}_report.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return out


@torch.no_grad()
def evaluate_loss(m, rows, bs=32):
    m.eval()
    tot, n = 0.0, 0
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        s, sm, tin, tinm, tout, tmask = collate(batch)
        s, sm, tin, tinm, tout = s.to(DEV), sm.to(DEV), tin.to(DEV), tinm.to(DEV), tout.to(DEV)
        mem = m.encode(s, sm)
        logits = m.decode(tin, mem, tgt_mask=tinm, src_mask=sm)
        tot += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tout.reshape(-1), ignore_index=0)) * len(batch)
        n += len(batch)
    m.train()
    return tot / max(1, n)


@torch.no_grad()
def generate_forced(m, src_text, injection_fn, max_new=MAX_OUT, first_lp_gate=None):
    """直感メカニズム (Plan A/C): selected_primitives: 位置で注入トークンを強制し、
    planner自身に思考を完結させる。first_lp_gate を指定すると、最初の強制トークンの
    自然対数確率が閾値未満なら生成を打ち切る (確率ゲート; DEEP失敗時のみ使用)。
    戻り値: (text|None, probs, aborted)"""
    src = torch.tensor([enc(src_text)]).to(DEV)
    sm = torch.ones_like(src, dtype=torch.bool)
    mem = m.encode(src, sm)
    out, probs = [], []
    injected = False
    marker = 'selected_primitives:'
    for _ in range(max_new):
        t = torch.tensor([out if out else [BOS]]).to(DEV)
        logits = m.decode(t, mem)[0, -1]
        text = SP.decode(out)
        if not injected and marker in text:
            pid = injection_fn(text)
            if pid:
                toks = SP.encode(' ' + pid)
                lsm = torch.log_softmax(logits.float(), -1)
                lp0 = float(lsm[toks[0]])
                if first_lp_gate is not None and lp0 < first_lp_gate:
                    return None, [lp0], True
                for tk in toks:
                    probs.append(float(lsm[tk]))
                    out.append(tk)
                injected = True
                continue
        nxt = int(logits.argmax())
        if nxt == EOS:
            break
        out.append(nxt)
    return SP.decode(out), probs, False


def _complete_prim_list(text, cat_ids):
    t = text.strip()
    if t == '' or t == 'none':
        return t == 'none'
    parts = [x.strip() for x in t.split(',')]
    return all((x in cat_ids) for x in parts)


def _valid_prim_prefix(field, cat_ids):
    """selected_primitives 値部分のprefix検証。
    - ID列は『完全なカタログID(, 完全ID)*』または単独noneのみ。
    - composition/status への離脱は、直前のID列が完全な場合のみ許可。
    - 不完全なIDのまま composition へ抜けるOOV経路を禁止。"""
    for kw in ('composition', 'status'):
        idx = field.find(kw)
        if idx != -1:
            return _complete_prim_list(field[:idx], cat_ids)
    t = field[1:] if field.startswith(' ') else field
    if t == '':
        return True
    import re
    mm = re.match(r'^(.*?)\s+([A-Za-z]*)$', t)
    if mm and mm.group(2):
        tail = mm.group(2)
        if any(k.startswith(tail) for k in ('composition', 'status')):
            return _complete_prim_list(mm.group(1), cat_ids)
    parts = t.split(',')
    for i, raw in enumerate(parts):
        w = raw.strip()
        if i < len(parts) - 1:
            if w not in cat_ids:
                return False
        else:
            if w == '':
                return True
            ws = w.split()
            if len(ws) == 1:
                q = ws[0]
                if q == 'none':
                    return True
                if q in cat_ids:
                    return True
                # 部分IDの直後に空白が来た場合は不完全IDとして拒否（死路ループ防止）
                if raw != raw.rstrip():
                    return False
                return any(c.startswith(q) for c in cat_ids)
            else:
                return all((q in cat_ids or q == 'none') for q in ws[:-1]) and any(ex.startswith(ws[-1]) for ex in ('composition', 'status'))
    return True


@torch.no_grad()
def generate(m, src_text, max_new=MAX_OUT, constrain_ids=None, topk_try=256):
    """constrain_ids にカタログID集合を渡すと、selected_primitives フィールドを
    そのID prefix 制約下でデコードする（OOV捏造防止）。拒否(none)経路は許可。"""
    m.eval()
    s = torch.tensor([enc(src_text)]).to(DEV)
    sm = torch.ones_like(s, dtype=torch.bool).to(DEV)
    mem = m.encode(s, sm)
    cur = [BOS]
    piece_text = None
    text = ''
    for _ in range(max_new):
        t = torch.tensor([cur]).to(DEV)
        logits = m.decode(t, mem)
        lg = logits[0, -1]
        nxt = int(lg.argmax())
        if constrain_ids is not None:
            if piece_text is None:
                piece_text = [SP.id_to_piece(i).replace('▁', ' ') for i in range(SP.get_piece_size())]
            if 'selected_primitives:' in text:
                field = text.split('selected_primitives:', 1)[1]
                if 'composition' not in field and 'status' not in field:
                    tv, ti = torch.topk(lg, min(topk_try, lg.numel()))
                    chosen = None
                    for tk in ti.tolist():
                        if _valid_prim_prefix(field + piece_text[tk], constrain_ids):
                            chosen = tk
                            break
                    if chosen is None:
                        # topk_try内に有効候補が無い場合もargmaxへ戻さず全語彙から有効候補を探す(OOV防止)
                        order = torch.argsort(lg, descending=True).tolist()
                        for tk in order:
                            if _valid_prim_prefix(field + piece_text[tk], constrain_ids):
                                chosen = tk
                                break
                    if chosen is not None:
                        nxt = chosen
        if nxt == EOS:
            break
        cur.append(nxt)
        if constrain_ids is not None:
            text += piece_text[nxt] if piece_text is not None else SP.id_to_piece(nxt).replace('▁', ' ')
    return SP.decode(cur[1:])


def eval_model(m, evs, limit=None):
    res = {}
    for name, rows in evs.items():
        exact = setok = order = n = 0
        for r in rows:
            pred = parse_target(generate(m, r['src']))
            gold = r['primitives']
            n += 1
            exact += (pred == gold)
            setok += (set(pred) == set(gold))
            order += (pred == gold or (set(pred) == set(gold)))
            if limit and n >= limit:
                break
        res[name] = {'n': n, 'exact_match': round(exact / max(1, n), 3),
                     'set_match': round(setok / max(1, n), 3),
                     'composition_accuracy': round(order / max(1, n), 3)}
    return res


def main():
    if '--cap-dict' in sys.argv:
        load_cap_dict(sys.argv[sys.argv.index('--cap-dict') + 1])
    if '--train' in sys.argv:
        size = sys.argv[sys.argv.index('--size') + 1] if '--size' in sys.argv else '5M'
        ep = int(sys.argv[sys.argv.index('--epochs') + 1]) if '--epochs' in sys.argv else 12
        train(size, ep)
    elif '--eval' in sys.argv:
        path = Path(sys.argv[sys.argv.index('--eval') + 1])
        ck = torch.load(path, weights_only=False)
        m = Planner(ck['vocab'], **ck['cfg'])
        m.load_state_dict(ck['state'])
        catalog = json.load(open(HERE / 'catalog.json', encoding='utf-8'))
        from retrieval import build_index
        ids, E, texts = build_index()
        _, _, evs = load_splits(catalog, ids, texts)
        print(json.dumps(eval_model(m, evs), ensure_ascii=False, indent=1))
    else:
        print(__doc__)


if __name__ == '__main__':
    main()
