# v3/router3.py — Phase 5: エントロピーRouter (計画書V3.2 §3)
#   Entropy Analyzer (Stage3の確率分布) + Pattern Match + Primitive Coverage + Novelty
#   + Composition Complexity + 2軸判定(高一致+低確信→フォールバック) + AUTO/手動切替 + 失敗時の昇格
# 使い方:
#   python v3/router3.py --eval [N]      # 評価セットごとのモード判定精度
#   python v3/router3.py --query "...."  # 単発判定
import json, math, re, sys, time, collections
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from config import ART, TOK, STAGE3_CKPT, STAGE4_CKPT, GENERATION

# ---- しきい値 (§3.5/§11.2。機械校正した値があればそれを優先) ----
THRESH_FILE = HERE / 'router_thresholds.json'
HIGH_ENTROPY = 1.6          # クラスタ分布の正規化エントロピー (0..1に正規化して比較)
MEDIUM_ENTROPY = 0.9
HIGH_NOVELTY = 0.80
HIGH_AGREEMENT = 0.80
LOW_CONFIDENCE = 0.55
PATTERN_THRESHOLD = 0.62     # §6.4「一致度が十分に高ければFAST候補」
MEDIUM_COMPLEXITY = 2        # 原語数2以上でPLAN
SAMPLE_N = 5                 # §3.4 PLAN時N=5
SAMPLE_T = 0.9               # §3.4 PLAN時τ=0.5〜1.3

TOK = re.compile(r'[a-z0-9]+')


def load_thresholds(path=None):
    """校正済みしきい値の読み込み (v3/calibrate_router.py が生成)"""
    global HIGH_ENTROPY, MEDIUM_ENTROPY, HIGH_NOVELTY, HIGH_AGREEMENT, LOW_CONFIDENCE, PATTERN_THRESHOLD
    f = Path(path) if path else THRESH_FILE
    if f.exists():
        d = json.load(open(f, encoding='utf-8'))
        HIGH_ENTROPY = d.get('HIGH_ENTROPY', HIGH_ENTROPY)
        MEDIUM_ENTROPY = d.get('MEDIUM_ENTROPY', MEDIUM_ENTROPY)
        HIGH_NOVELTY = d.get('HIGH_NOVELTY', HIGH_NOVELTY)
        HIGH_AGREEMENT = d.get('HIGH_AGREEMENT', HIGH_AGREEMENT)
        LOW_CONFIDENCE = d.get('LOW_CONFIDENCE', LOW_CONFIDENCE)
        PATTERN_THRESHOLD = d.get('PATTERN_THRESHOLD', PATTERN_THRESHOLD)
        return d
    return None


def toks(s):
    return set(TOK.findall(s.lower()))


# ---------------- 正規化 (候補の実行一致に準じた表層比較) ----------------
def norm_code(t):
    t = re.sub(r'<PLAN>.*?</PLAN>', '', t, flags=re.S)
    t = re.sub(r'function\s+\w+', 'function F', t)
    t = re.sub(r'\b[A-Za-z_]\w*\b', 'V', t)
    t = re.sub(r'\d+', 'N', t)
    return re.sub(r'\s+', ' ', t).strip()


class EntropyAnalyzer:
    """§3.2/§3.3: Stage3の候補分布から不確実性を測る。Stage3は凍結(重み変更なし)。"""

    def __init__(self, stage3=None, n=SAMPLE_N, tau=SAMPLE_T, max_new=140, mode='sampled'):
        self.max_new = max_new
        self.mode = mode          # 'sampled' = N候補の一致度(高精度・遅い) / 'fast' = 1パスのトークン熵(安い)
        from stage3 import load_stage3
        self.ns = stage3 or load_stage3()
        self.model, self.sp = self.ns['model'], self.ns['sp']
        self.n, self.tau = n, tau
        self.stats = {'calls': 0, 'sec': 0.0}

    def _gen(self, prompt, temperature, max_new=140, record_conf=False, record_entropy=False):
        import torch
        ns = self.ns
        pids = self.sp.encode(prompt)
        dev = next(self.model.parameters()).device
        cur = torch.tensor([pids], dtype=torch.long, device=dev)
        past = None
        out, confs, ents = [], [], []
        for _ in range(max_new):
            lg, past, _, _ = self.model(cur, past=past, use_cache=True, mode='auto')
            nxt = lg[0, -1].float()
            if record_conf:
                pr = torch.softmax(nxt, -1)
                confs.append(float(pr.max()))
                if record_entropy:
                    ents.append(float(-(pr * torch.log(pr.clamp_min(1e-9))).sum()))
            t = int(nxt.argmax()) if temperature <= 0 else int(torch.multinomial(torch.softmax(nxt / temperature, -1), 1))
            if t == ns['EOS_ID']:
                break
            out.append(t)
            cur = torch.tensor([[t]], dtype=torch.long, device=dev)
        return self.sp.decode(out).strip(), confs, ents

    def analyze(self, spec, io=''):
        """戻り値: entropy(正規化0..1), agreement_ratio, confidence_score, clusters"""
        t0 = time.time()
        prompt = f'<GEN><SPEC>{spec}</SPEC><IO>{io}</IO></GEN> '
        if self.mode == 'fast':
            # §18.5: コスト測定の結果、N=3サンプリングは7.8秒/問。fast は1パスのトークン熵で近似する。
            greedy, confs, ents = self._gen(prompt, 0.0, max_new=self.max_new, record_conf=True, record_entropy=True)
            cands = [norm_code(greedy)]
            cnt = collections.Counter([c for c in cands if c])
            total = 1
            agreement = 1.0
            Hn = (sum(ents) / len(ents) / math.log(3200) * 2) if ents else 0.0   # 語彙3200で正規化
        else:
            greedy, confs, _ = self._gen(prompt, 0.0, max_new=self.max_new, record_conf=True)
            cands = [norm_code(greedy)]
            for _ in range(self.n - 1):
                txt, _, _ = self._gen(prompt, self.tau, max_new=self.max_new)
                cands.append(norm_code(txt))
            cnt = collections.Counter([c for c in cands if c])
            total = len([c for c in cands if c]) or 1
            agreement = (cnt.most_common(1)[0][1] / total) if cnt else 0.0
            p = [c / total for c in cnt.values()] or [1.0]
            H = -sum(x * math.log(x) for x in p if x > 0)
            Hn = H / math.log(max(2, self.n))      # 0..1 正規化
        self.stats['calls'] += 1
        self.stats['sec'] += time.time() - t0
        return {'entropy_norm': round(Hn * 2, 3), 'agreement_ratio': round(agreement, 3),
                'confidence_score': round(sum(confs) / len(confs), 3) if confs else 0.0,
                'n_clusters': len(cnt), 'greedy_len': len(greedy)}


class NoveltyScorer:
    """§3.3 Novelty: 学習データ(パターン言い換え集合)との最大類似度の補数"""

    def __init__(self, patterns_path=None):
        data = json.load(open(patterns_path or HERE / 'patterns.json', encoding='utf-8'))
        self.variants = [toks(v) for p in data['patterns'] for v in p['variants']]

    def novelty(self, text):
        q = toks(text)
        if not q:
            return 1.0
        best = max((len(q & v) / max(1, len(q | v)) for v in self.variants), default=0.0)
        return round(1.0 - best, 3)


def composition_complexity(text, pattern=None):
    """§3.3: 必要な原語数・接続数。
    パターン一致時は原語列長(実測)、不一致時は接続詞の数から下限を見積もる。"""
    if pattern:
        return len(pattern)
    t = ' ' + text.lower() + ' '
    conj = 0
    for w in (' then ', ' after that', ' before ', ' first ', ' followed by ', ' and then', ' finally '):
        if w in t:
            conj += 1
    return 1 + min(3, conj)


def select_reasoning_mode(f):
    """§3.7 疑似コードの実装 (2軸判定込み)"""
    if f['is_unknown']:
        return 'DEEP', 'unknown'
    if f['execution_failed']:
        return 'DEEP', 'execution_failed'
    if f['primitive_coverage'] < 1.0:
        return 'DEEP', 'coverage<1'
    if f['entropy'] >= HIGH_ENTROPY:
        return 'DEEP', 'high_entropy'
    if f['novelty'] >= HIGH_NOVELTY:
        return 'DEEP', 'high_novelty'
    if f['agreement_ratio'] >= HIGH_AGREEMENT and f['confidence_score'] <= LOW_CONFIDENCE:
        return 'PLAN', 'high_agree+low_conf'
    if f['composition_complexity'] >= MEDIUM_COMPLEXITY:
        return 'PLAN', 'complexity'
    if f['pattern_match'] < PATTERN_THRESHOLD:
        return 'PLAN', 'weak_pattern'
    if f['entropy'] >= MEDIUM_ENTROPY:
        return 'PLAN', 'medium_entropy'
    return 'FAST', 'default'


class Router:
    def __init__(self, catalog=None, use_entropy=True, n=SAMPLE_N):
        sys.path.insert(0, str(HERE))
        from pattern_lib import PatternLibrary
        load_thresholds()
        self.cat = catalog or json.load(open(HERE / 'catalog.json', encoding='utf-8'))
        self.pat = PatternLibrary()
        self.nov = NoveltyScorer()
        self.an = EntropyAnalyzer(n=n) if use_entropy else None
        from retrieval import build_index, lexical_scores
        self.ids, self.E, self.texts = build_index()
        self._lex = lexical_scores

    def coverage(self, text):
        """§3.3 Primitive Coverage: 字句検索の最上位一致度で代用 (retrieval layer経由)"""
        s = self._lex(text, self.ids, self.texts)
        top = float(s.max()) if len(s) else 0.0
        return 1.0 if top >= 0.55 else (0.5 if top >= 0.35 else 0.0)

    def decide(self, spec, io='', manual='AUTO', execution_failed=False):
        p, score, why = self.pat.search(spec, self.cat)
        ent = self.an.analyze(spec, io) if self.an else {'entropy_norm': 0.0, 'agreement_ratio': 1.0,
                                                        'confidence_score': 1.0, 'n_clusters': 1}
        f = {'entropy': ent['entropy_norm'], 'pattern_match': round(score, 3),
             'primitive_coverage': self.coverage(spec), 'novelty': self.nov.novelty(spec),
             'composition_complexity': composition_complexity(spec, p['primitive_sequence'] if p and score >= PATTERN_THRESHOLD else None),
             'execution_failed': execution_failed,
             'is_unknown': False, 'agreement_ratio': ent['agreement_ratio'],
             'confidence_score': ent['confidence_score']}
        # unknown判定 (§3.6): パターン不一致 + 新規性高 + 原語被覆なし → Uncertain/Unknown
        f['is_unknown'] = f['pattern_match'] < 0.35 and f['novelty'] > 0.7 and f['primitive_coverage'] < 1.0
        mode, why2 = select_reasoning_mode(f)
        if manual != 'AUTO':                     # §16.2 手動指定はAUTOより優先
            mode, why2 = manual, 'manual'
        return {'mode': mode, 'reason': why2, 'features': f, 'entropy': ent,
                'pattern': p['primitive_sequence'] if p else None, 'pattern_id': p['pattern_id'] if p else None,
                'pattern_why': why}

    def escalate(self, result, manual='AUTO'):
        """§12: FAST失敗→PLAN→DEEP。手動指定時は指定を維持。"""
        order = ['FAST', 'PLAN', 'DEEP']
        if manual != 'AUTO':
            return manual
        i = order.index(result['mode'])
        return order[min(i + 1, len(order) - 1)]


# ---------------- 評価 ----------------
def spec_of(prompt):
    m = re.search(r'<SPEC>(.*?)</SPEC>', prompt)
    return m.group(1) if m else ''


def evaluate(n=60, use_entropy=True):
    rt = Router(use_entropy=use_entropy)
    sets = {}
    rw = [json.loads(l) for l in open(ART / 'eval_rw_hold.jsonl', encoding='utf-8')][:n]
    sets['reword_single(期待=FAST)'] = [('FAST', spec_of(r['prompt'])) for r in rw]
    _cf = ART / 'eval_comp.jsonl'
    if not _cf.exists():
        _cf = ART / 'eval_comp_plan.jsonl'
    comp = [json.loads(l) for l in open(_cf, encoding='utf-8')][:n]
    sets['composition(期待=PLAN)'] = [('PLAN', spec_of(r['prompt'])) for r in comp]
    unk = {}
    for l in open(ART / 'eval_unknown.jsonl', encoding='utf-8'):
        r = json.loads(l)
        if r['tid'] not in unk:
            unk[r['tid']] = spec_of(r['prompt'])
    sets['unknown(期待=DEEP)'] = [('DEEP', s) for s in list(unk.values())[:n]]
    sets['unsupported(期待=DEEP/UNSUPPORTED)'] = [('DEEP', q) for q in [
        'encrypt a message with quantum resistant lattice cryptography',
        'train a neural network to classify images',
        'connect to a postgres database and run a migration']]

    out = {'thresholds': {'HIGH_ENTROPY': HIGH_ENTROPY, 'HIGH_NOVELTY': HIGH_NOVELTY,
                          'HIGH_AGREEMENT': HIGH_AGREEMENT, 'LOW_CONFIDENCE': LOW_CONFIDENCE,
                          'PATTERN_THRESHOLD': PATTERN_THRESHOLD}, 'sets': {}}
    for name, items in sets.items():
        exp = items[0][0]
        recs, hit = [], 0
        for _, spec in items:
            d = rt.decide(spec)
            recs.append({'mode': d['mode'], 'reason': d['reason'], 'spec': spec[:80],
                         'entropy': d['entropy']['entropy_norm'], 'agreement': d['entropy']['agreement_ratio'],
                         'conf': d['entropy']['confidence_score'], 'pat': d['features']['pattern_match'],
                         'nov': d['features']['novelty'], 'cov': d['features']['primitive_coverage']})
            hit += (d['mode'] == exp)
        # 混同行列
        cm = collections.Counter(r['mode'] for r in recs)
        out['sets'][name] = {'expected': exp, 'n': len(items), 'accuracy': round(hit / len(items), 3),
                             'mode_dist': dict(cm), 'reasons': dict(collections.Counter(r['reason'] for r in recs)),
                             'examples': recs[:4]}
    out['entropy_cost'] = {'calls': rt.an.stats['calls'], 'sec': round(rt.an.stats['sec'], 1)} if rt.an else {}
    (HERE / 'router_eval.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == '__main__':
    if '--query' in sys.argv:
        q = sys.argv[sys.argv.index('--query') + 1]
        print(json.dumps(Router().decide(q), ensure_ascii=False, indent=1))
    else:
        n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 40
        evaluate(n)
