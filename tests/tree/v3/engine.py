# v3/engine.py — Phase 9: メインモデル接続 + V2 NoisyMajorityEngine 仕様の統合 (計画書V3.2 §9-§12)
#   ルート: Router → (Pattern/Case/Planner) → Plan検証 → Stage3生成 + 参照合成 → 実行一致クラスタリング
#           → 70%採択 / 同点内訳診断 → 失敗時モード昇格 → フィードバック
# Stage3 は凍結。重みは一切変更しない (§0.3)。
import json, re, subprocess, sys, time, collections, hashlib
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from config import ART, TOK, STAGE3_CKPT, STAGE4_CKPT, GENERATION
RUNNER = HERE.parent / 'diag' / 'runner.js'

# §11.2/§11.3 初期設定
ACCEPT_THRESHOLD = 0.70      # 採択閾値 70%
SAMPLE_LIMIT = 30            # 1タスクあたり総サンプル上限 (depth_limit=2相当)
DEPTH_LIMIT = 2              # 原語列の最大長に相当 (V2引き継ぎ)
N_BY_MODE = {'FAST': 1, 'PLAN': 5, 'DEEP': 5}       # §11.2
T_BY_MODE = {'FAST': 0.0, 'PLAN': 0.8, 'DEEP': 1.0}
MAX_PRIMITIVES = 5           # §5.6


def node_run(cases, timeout=600):
    if not cases:
        return []
    p = subprocess.run(['node', str(RUNNER)], input=json.dumps({'cases': cases}), capture_output=True,
                       text=True, timeout=timeout, encoding='utf-8', errors='replace')
    if p.returncode != 0:
        raise RuntimeError(p.stderr[:400])
    return json.loads(p.stdout)


def seed_everything(seed):
    """Fix RNGs so PLAN/DEEP temperature sampling is reproducible."""
    import random as _random
    _random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        import numpy as _np
        _np.random.seed(seed)
    except Exception:
        pass


def norm_ident(code):
    """実行結果に影響しない表層差(関数名・変数名)を揃える。§11.3 の文字列一致ではなくoutput_key比較の前処理"""
    return re.sub(r'\s+', ' ', re.sub(r'<EOS>$', '', code)).strip()


class NoisyMajorityEngine:
    """V2仕様の完全引き継ぎ (§11.3/§11.4): 実行一致クラスタリング + 2軸判定 + 同点内訳診断"""

    def __init__(self, threshold=ACCEPT_THRESHOLD):
        self.threshold = threshold

    def cluster(self, cands, tests, fname):
        """各候補をNodeで実行し、output_keyでクラスタ化する。"""
        cases, meta = [], []
        for i, c in enumerate(cands):
            calls = [re.sub(rf'\b{re.escape(t["call"].split("(")[0])}\b', fname, t['call']) for t in tests]
            cases.append({'id': i, 'code': c['code'], 'calls': calls, 'expects': [t['expected'] for t in tests]})
            meta.append(c)
        res = node_run(cases)
        if not tests:
            for r in res:                      # テストゼロの検証は判別不能 → 未検証扱い
                r['ok'] = False
                r['no_tests'] = True
        clusters = collections.defaultdict(list)
        for r, m in zip(res, meta):
            key = 'ERR:' + (r.get('error') or '')
            if r.get('ok'):
                key = 'OK'
            elif r.get('values'):
                key = 'V:' + hashlib.md5(json.dumps(r['values']).encode()).hexdigest()[:10]
            clusters[key].append({'res': r, **m})
        return clusters, res, meta

    def decide(self, clusters, total):
        """§11.3 採択判定 + §11.4 同点内訳診断"""
        ranked = sorted(clusters.items(), key=lambda kv: -len(kv[1]))
        if not ranked:
            return None, {'why': 'no_candidate'}
        top_key, top = ranked[0]
        support = len(top) / max(1, total)
        info = {'support': round(support, 3), 'n_clusters': len(clusters),
                'cluster_sizes': [len(v) for _, v in ranked[:3]]}
        # 検証通過クラスタを優先 (§11.4「片方だけ検証通過」)
        ok_cluster = next((kv for kv in ranked if kv[0] == 'OK'), None)
        if ok_cluster is not None:
            info['why'] = 'verified_pass'
            if support < self.threshold and len(ok_cluster[1]) < 2:
                info['why'] = 'verified_pass_but_low_support'
            return ok_cluster[1][0], info
        # 同点診断
        if len(ranked) > 1 and len(ranked[0][1]) == len(ranked[1][1]):
            info['tie'] = True
            valid = [kv for kv in ranked if kv[0] != 'OK' and kv[0].startswith('V:')]
            if len(valid) >= 2:
                info['why'] = 'tie_both_wrong'      # 両方不通過 → 再計画
            elif valid:
                info['why'] = 'tie_one_error'
            else:
                info['why'] = 'tie_all_error'
            return None, info
        if support >= self.threshold:
            info['why'] = 'majority_but_unverified'
            return None, info
        info['why'] = 'low_support'
        return None, info


class Engine:
    def __init__(self, use_planner=True, planner_path=None, entropic=True, verbose=False,
                 define_injection=False, synonyms_path=None, constrained=False, extra_ids=None):
        from router3 import Router
        from pattern_lib import PatternLibrary
        from case_lib import CaseLibrary
        from stage3 import load_stage3
        self.cat = json.load(open(HERE / 'catalog.json', encoding='utf-8'))
        self.graph = json.load(open(HERE / 'primitive_graph.json', encoding='utf-8'))
        self.plans = json.load(open(HERE / 'atom_plans.json', encoding='utf-8'))
        capf = HERE / 'capabilities.json'
        self.caps = json.load(open(capf, encoding='utf-8'))['assignment'] if capf.exists() else {}
        self.define_injection = define_injection
        self.constrained = constrained
        # class1用動的ホワイトリスト: 169 ∪ ext
        self._cat_ids = set(self.cat.keys()) | set(extra_ids or ())
        self.router = Router(catalog=self.cat, use_entropy=entropic)
        self.pat = PatternLibrary()
        if synonyms_path is None and (HERE / 'synonyms.json').exists():
            synonyms_path = HERE / 'synonyms.json'   # E2実測採用: 同義語展開を既定ONに
        self.cases = CaseLibrary(synonyms_path=synonyms_path)
        self.nm = NoisyMajorityEngine()
        self.ns = load_stage3()
        self.sp = self.ns['sp']
        self.verbose = verbose
        self.planner = None
        if use_planner:
            # Colab学習済みの採用構成を優先 (planner_grid_report.json の決定: 5M × 全件)
            if planner_path:
                p = Path(planner_path)
            else:
                # 2026-12-23 採用モデル: R2 (5M, dropout 0.1, label_smoothing 0.05,
                # planner_mix 19,913行, definitionsなし)。フル評価: reword 0.977 /
                # comp_holdout 0.817 / seen 1.000 / wiring 0.947 (FINDINGS 追記11)
                cands = ('planner_5M_nall_r2.pt', 'planner_5M_nall.pt', 'planner_5M.pt')
                p = next((HERE / c for c in cands if (HERE / c).exists()), HERE / cands[0])
            if p.exists():
                import torch
                from planner import Planner, generate as pgen, parse_target
                ck = torch.load(p, map_location='cpu', weights_only=False)
                self.planner = Planner(ck['vocab'], **ck['cfg'])
                self.planner.load_state_dict(ck['state'])
                self.planner.eval()
                import planner as _pl
                self.planner.to(_pl.DEV)   # 例: GPUマシンではcuda、CPUマシンではcpu
                self._pgen, self._parse = pgen, parse_target
        self.stats = collections.Counter()
        cache_path = HERE / 'primitive_cache.json'
        self.pcache = json.load(open(cache_path, encoding='utf-8')) if cache_path.exists() else {}
        self.cache_path = cache_path

    # ---------- 原語コードの生成と検証 (§9.4 / §10.2) ----------
    def primitive_code(self, pid):
        """メインモデル(Stage3)に原語単体を生成させ、カタログテストで検証する。
        不合格なら参照実装にフォールバックする (§8.7)。"""
        if pid not in self.cat:
            return None, 'catalog_miss'
        if pid in self.pcache:
            return self.pcache[pid]['code'], self.pcache[pid]['source']
        e = self.cat[pid]
        if e['source'] != 'core' or not e.get('test_cases') or not e.get('code'):
            return e.get('code'), 'reference_atom'
        io = ' ; '.join(f'{tc["input"][0]} => {tc["output"]}' for tc in e['test_cases'][:3])
        prompt = f'<GEN><SPEC>{e["description"]}</SPEC><IO>{io}</IO></GEN> '
        ns = self.ns
        txt = self.sp.decode(ns['generate'](ns['model'], self.sp.encode(prompt), 140)).strip()
        m = re.match(r'\s*(?:async\s+)?function\s+(\w+)', txt)
        src, code = 'reference_fallback', e['code']
        if m:
            fname = m.group(1)
            r = node_run([{'id': 0, 'code': txt,
                           'calls': [re.sub(rf'{re.escape(tc["input"][0].split("(")[0])}', fname, tc['input'][0])
                                     for tc in e['test_cases']],
                           'expects': [tc['output'] for tc in e['test_cases']]}])[0]
            if r.get('ok'):
                src, code = 'stage3', txt
        self.pcache[pid] = {'code': code, 'source': src}
        return code, src

    def save_cache(self):
        json.dump(self.pcache, open(self.cache_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    # ---------- Stage3 (凍結) ----------
    def gen(self, spec, io='', n=1, temp=0.0, max_new=160):
        ns = self.ns
        out = []
        for _ in range(n):
            ids = ns['generate'](ns['model'], self.sp.encode(f'<GEN><SPEC>{spec}</SPEC><IO>{io}</IO></GEN> '),
                                 max_new, temperature=temp)
            out.append(self.sp.decode(ids).strip())
        return out

    # ---------- プラン検証 (§8.5) ----------
    def validate_plan(self, prims):
        # 配線プラン(atom_plans)は実行検証済みのため、単項チェーンの型規則を適用しない
        for pid, plan in self.plans.items():
            if not pid.startswith('_') and plan['primitives'] == prims:
                return True, 'atom_plan(verified)'
        for p in prims:
            if p not in self.cat:
                return False, f'catalog_miss:{p}'
        for a, b in zip(prims, prims[1:]):
            ot = self.cat[a]['output_type']
            it = self.cat[b]['input_types'][0] if self.cat[b]['input_types'] else 'unknown'
            if ot in ('unknown', 'mixed') or it in ('unknown', 'mixed'):
                continue
            if ot != it and not (ot.startswith('array') and it.startswith('array')):
                return False, f'type_mismatch:{a}({ot})->{b}({it})'
        return True, 'ok'

    # ---------- コード合成 (§10.3) ----------
    def _atom_prelude(self):
        js = (HERE / 'atoms.js').read_text(encoding='utf-8')
        body = js[js.index('const ATOMS = {'):js.index('// ---------------- メタデータ')]
        return body + '\n' + '\n'.join(f'const {n} = ATOMS.{n};' for n in re.findall(r'^  (\w+):', body, re.M))

    def compose_expr(self, expr, prims, fname='solve', params=('x',)):
        """案B: プランナー出力の composition 式からコードを組む (計画書§8.7の機械的強制込み)。
        式は wiring.js の許可grammar検査を通過したものだけを採用する。"""
        import subprocess as _sp, json as _json
        if not expr:
            return None, 'empty_expr'
        p = _sp.run(['node', str(HERE / 'wiring.js'), '--batch'],
                    input=_json.dumps({'expr': expr, 'params': list(params),
                                       'extra': [pid for pid, e in self.cat.items() if e['source'] == 'core' and e.get('code')],
                                       'arity': {pid: len(e['input_types']) for pid, e in self.cat.items() if e.get('source') == 'core'}}),
                    capture_output=True, text=True, timeout=120, encoding='utf-8')
        if p.returncode != 0:
            return None, 'wiring_check_crash'
        chk = _json.loads(p.stdout.strip().split('\n')[0])
        if not chk['ok']:
            return None, 'wiring_reject:' + chk['why'][:40]
        NL = chr(10)
        defs, included_core = [], set()
        for pid in prims:
            e = self.cat.get(pid)
            if not e or e['source'] != 'core' or not e.get('code'):
                continue
            m = re.match(r'\s*(?:async\s+)?function\s+(\w+)', e['code'])
            code = e['code']
            if m and m.group(1) != pid:
                code = re.sub('(?<![.\\w$])\\b' + re.escape(m.group(1)) + '\\b', pid, code)
            included_core.add(pid)
            defs.append(code)
        js = (HERE / 'atoms.js').read_text(encoding='utf-8')
        body = js[js.index('const ATOMS = {'):js.index('// ---------------- メタデータ')]
        names = re.findall(r'^  (\w+):', body, re.M)
        aliases = [f'const {n} = ATOMS.{n};' for n in names if n not in included_core]
        code = body + NL + NL.join(aliases) + NL + NL.join(defs) + NL + \
            f'function {fname}({",".join(params)}){{ return {expr}; }}'
        return code, 'planner_expr'

    def compose(self, prims, fname='solve', goal_hint=None):
        """参照実装の合成。return (code, why)"""
        if not prims:
            return None, 'empty_plan'
        if len(prims) > MAX_PRIMITIVES:
            return None, 'TOO_COMPLEX'
        # 原子操作プラン(手書き配線)があれば最優先で使う
        for pid, plan in self.plans.items():
            if pid.startswith('_'):
                continue
            if plan['primitives'] == prims and set(prims) - {p for p, e in self.cat.items() if e['source'] == 'core'}:
                params = plan['params']
                code = self._atom_prelude() + f'\nfunction {fname}({",".join(params)}){{ return {plan["body"]}; }}'
                return code, 'atom_plan'
        if len(prims) == 1:
            code, src = self.primitive_code(prims[0])
            if code:
                name = re.match(r'\s*function\s+(\w+)', code)
                if name:
                    return re.sub(rf'\b{name.group(1)}\b', fname, code, count=1), src
            return None, 'no_code'
        # 単項チェーン f2(f1(x)) (§10.3)
        c1, s1 = self.primitive_code(prims[0])
        c2, s2 = self.primitive_code(prims[1])
        if c1 and c2:
            c1 = re.sub(r'\s*function\s+\w+', 'function f1', c1, count=1)
            c2 = re.sub(r'\s*function\s+\w+', 'function f2', c2, count=1)
            return f'function {fname}(x){{ return f2(f1(x)); }} {c1} {c2}', f'chain[{s1}+{s2}]'
        return None, 'no_chain'

    # ---------- 計画取得 (モード別) ----------
    def get_plan(self, spec, io, mode, decision):
        prims, expr, src, rejected = [], None, None, False
        planner_raw = None
        if mode == 'FAST' and decision.get('pattern'):
            prims, src = decision['pattern'], 'pattern'
        if not prims and self.planner is not None and mode in ('PLAN', 'DEEP'):
            from retrieval import build_index, lexical_scores
            from planner import parse_composition, parse_status
            ids, E, texts = build_index()
            k = 10 if mode == 'PLAN' else 40          # §4.2-5 2回目retrievalは上位40
            top = [ids[i] for i in lexical_scores(spec, ids, texts).argsort()[::-1][:k]]
            src_text = 'TASK: ' + spec + ' CATALOG: ' + ', '.join(top)
            if self.define_injection:
                # E3: 検索した原語の定義+型シグネチャを注入 (§4.2-4)
                defs = []
                for pid in top[:10]:
                    e2 = self.cat.get(pid, {})
                    sig = 'x'.join(str(t) for t in e2.get('input_types', [])) + '->' + str(e2.get('output_type'))
                    defs.append(f"{pid}({sig}): {e2.get('description', '')[:80]}")
                src_text += ' DEFINITIONS: ' + ' ; '.join(defs)
            out = self._pgen(self.planner, src_text,
                             constrain_ids=self._cat_ids if self.constrained else None)
            planner_raw = out[:400] if isinstance(out, str) else None
            prims, src = self._parse(out), 'planner'
            # 幻覚原語(カタログ外)のプランは破棄してケース検索へフォールバックする
            if prims and any(pid not in self.cat for pid in prims):
                prims, expr, src = [], None, None
            expr = parse_composition(out) if prims else None   # 案B: 式を取り出す
            rejected = (parse_status(out) == 'UNSUPPORTED' and not prims)
        if not prims:
            from planner import capabilities_of
            caps_spec = capabilities_of({'id': spec[:40], 'description': spec})
            hit = self.cases.search(spec, capabilities=caps_spec)
            if hit and hit[0]['score'] >= 0.25:
                prims, src = hit[0]['primitive_sequence'], 'case'
        # 弱いパターン(閾値未満)は拒否判定の根拠に使わない
        if not prims and decision.get('pattern'):
            prims, src = decision['pattern'], 'pattern_fallback'
        if prims and decision.get('pattern_id') is None and decision.get('pattern_why') != 'ok':
            pass  # pattern_fallbackはdecision.featuresのpattern_matchで判定済み
        return prims, expr, src, rejected, planner_raw

    # ---------- 直感メカニズム: DEEP失敗時の注入リトライ (Plan A/C 複合採用) ----------
    GATE = -25.0    # first_lp ゲート閾値 (intuition3 検証: -25でrecall 1.00・試行70%削減。split-halfで-23は救出1件喪失)

    def _inject_retry(self, spec, tests, task_name='solve'):
        """強制デコードで retrieval主・capability補助の注入を試す。
        first_lp < GATE の候補は生成を打ち切る (確率ゲート)。実行検証を通過したら採択。"""
        from planner import generate_forced, parse_composition, parse_target, capabilities_of
        from retrieval import build_index, lexical_scores
        if not tests:
            return None, {'gate': self.GATE, 'gated': 0, 'attempts': [], 'why': 'no_tests'}
        ids, E, texts = build_index()
        order = [ids[i] for i in lexical_scores(spec, ids, texts).argsort()[::-1]]
        retrieval = [p for p in order if p in self.cat][:6]
        caps_spec = set(capabilities_of({'id': spec[:40], 'description': spec}))
        capability = [p for p in order if p in self.cat and
                      (set(self.caps.get(p) or []) & caps_spec)][:6]
        cand_label = {}
        for c in retrieval:
            cand_label[c] = 'retrieval'
        for c in capability:
            cand_label[c] = 'both' if c in cand_label else 'capability'
        src_text = 'TASK: ' + spec + ' CATALOG: ' + ', '.join(order[:10])
        info = {'gate': self.GATE, 'gated': 0, 'attempts': []}
        for cand, src_name in cand_label.items():
            out, probs, aborted = generate_forced(self.planner, src_text,
                                                  lambda t, _c=cand: _c, first_lp_gate=self.GATE)
            lp0 = round(probs[0], 2) if probs else -99.0
            if aborted:
                info['gated'] += 1
                info['attempts'].append({'cand': cand, 'source': src_name, 'first_lp': lp0, 'skipped': 'gate'})
                continue
            prims = [p for p in parse_target(out) if p in self.cat]
            expr = parse_composition(out)
            if cand not in prims:
                info['attempts'].append({'cand': cand, 'source': src_name, 'first_lp': lp0, 'why': 'not_in_plan'})
                continue
            code, why = (self.compose_expr(expr, prims, fname=task_name) if expr else (None, 'no_expr'))
            if not code:
                code, why = self.compose(prims, fname=task_name)
            if not code:
                info['attempts'].append({'cand': cand, 'source': src_name, 'first_lp': lp0, 'why': 'no_code'})
                continue
            res = node_run([{'id': 0, 'code': code, 'calls': [t['call'] for t in tests],
                             'expects': [t['expected'] for t in tests]}])[0]
            ok = bool(res.get('ok'))
            info['attempts'].append({'cand': cand, 'source': src_name, 'first_lp': lp0, 'ok': ok})
            if ok:
                info['rescued_by'] = {'cand': cand, 'source': src_name, 'first_lp': lp0}
                return code, info
        return None, info

    # ---------- 1タスク解決 ----------
    def solve(self, spec, tests, task_name='solve', io='', manual='AUTO'):
        t0 = time.time()
        decision = self.router.decide(spec, io, manual=manual)
        mode = decision['mode']
        trail = [{'mode': mode, 'reason': decision['reason']}]
        attempts = []
        total_samples = 0
        fail_stage = None
        why_plan = None
        while mode in ('FAST', 'PLAN', 'DEEP') and total_samples < SAMPLE_LIMIT:
            prims, planner_expr, plan_src, planner_rejected, planner_raw = self.get_plan(spec, io, mode, decision)
            ok_plan, why_plan = self.validate_plan(prims) if prims else (False, 'no_plan')
            fail_stage = 'no_plan' if not prims else (None if ok_plan else 'validate_plan')
            n = min(N_BY_MODE[mode], SAMPLE_LIMIT - total_samples)
            codes = []
            if planner_expr and plan_src == 'planner':
                # 案B: planner出力の式を最優先候補とする (wiring DSL)
                ecode, ewhy = self.compose_expr(planner_expr, prims or [], fname=task_name)
                if ecode:
                    codes.append({'code': ecode, 'source': f'planner_expr', 'prims': prims})
            if ok_plan:
                code, why = self.compose(prims, fname=task_name)
                if code:
                    codes.append({'code': code, 'source': f'{plan_src}+{why}', 'prims': prims})
            for g in self.gen(spec, io, n=n, temp=T_BY_MODE[mode]):
                total_samples += 1
                if re.match(r'(async )?function', g):
                    codes.append({'code': g, 'source': 'stage3', 'prims': prims})
            if not codes:
                fail_stage = 'no_code'
                attempts.append({'mode': mode, 'plan': prims, 'why': why_plan,
                                 'planner_rejected': planner_rejected, 'result': 'no_candidate'})
                # §12.5: plannerが明示拒否し、ケース/パターンの代替もない場合、
                # 生成を試みずUNSUPPORTEDを返す (vacuous pass防止)
                if planner_rejected and mode == 'DEEP':
                    return {'ok': False, 'mode': 'DEEP', 'primitives': prims,
                            'plan_src': plan_src, 'planner_raw': planner_raw,
                            'fail_stage': 'planner_rejected', 'error': 'UNSUPPORTED',
                            'status': 'UNSUPPORTED', 'decision': decision, 'trail': trail,
                            'attempts': attempts, 'sec': round(time.time() - t0, 1),
                            'n_samples': total_samples}
                decision = {'pattern': decision.get('pattern')} if mode != 'DEEP' else decision
                mode = self.router.escalate({'mode': mode}, manual)
                if manual != 'AUTO':
                    break
                continue
            clusters, res, meta = self.nm.cluster(codes, tests, task_name)
            chosen, info = self.nm.decide(clusters, len(codes))
            cand_errors = [r.get('error') for r in res if r.get('error')]
            attempts.append({'mode': mode, 'plan': prims, 'plan_src': plan_src, 'why_plan': why_plan,
                             'n_cand': len(codes), **info,
                             'cand_errors': cand_errors[:3]})
            if chosen is not None:
                return {'ok': True, 'mode': mode, 'primitives': prims, 'plan_src': plan_src,
                        'code': chosen['code'], 'code_src': chosen['source'], 'decision': decision,
                        'trail': trail, 'attempts': attempts, 'sec': round(time.time() - t0, 1),
                        'n_samples': total_samples}
            fail_stage = info.get('why') or 'execute_fail'
            # 失敗 → 昇格 (§12)。プランが悪い場合はpattern/plannerを捨てる
            if mode != 'DEEP':
                trail.append({'escalate': mode, 'why': info.get('why')})
                decision = {'pattern': None} if info.get('why') != 'verified_pass_but_low_support' else decision
                mode = self.router.escalate({'mode': mode}, manual)
            else:
                # DEEP失敗: plannerプランが不正でも、実行検証済みケースが正解のことがある
                # (例: max_squares で planner が不完全プラン ['max_array'] を出したケース)
                from planner import capabilities_of as _caps_of
                _caps = _caps_of({'id': spec[:40], 'description': spec})
                _hits = self.cases.search(spec, capabilities=_caps) or []
                # top-k case候補を順に実行検証（search単体のrecall@5=12/12・recall@1=10/12の実測より）
                for _hit in _hits[:3]:
                    if _hit['score'] < 0.25:
                        continue
                    _cp = _hit['primitive_sequence']
                    if set(_cp) == set(prims or []):
                        continue
                    _okp, _whyp = self.validate_plan(_cp)
                    if not _okp:
                        continue
                    _code, _why = self.compose(_cp, fname=task_name)
                    if not _code:
                        continue
                    _cl, _res, _m = self.nm.cluster([{'code': _code, 'source': 'case_fallback', 'prims': _cp}],
                                                    tests, task_name)
                    if any(r.get('ok') for r in _res):
                        return {'ok': True, 'mode': 'DEEP', 'primitives': _cp,
                                'plan_src': 'case_fallback', 'code': _code,
                                'code_src': 'case_fallback+' + _why, 'decision': decision,
                                'trail': trail + [{'case_fallback': True}], 'attempts': attempts,
                                'sec': round(time.time() - t0, 1), 'n_samples': total_samples}
                break
        # ---- DEEP失敗 → 直感リトライ (Plan A/C: retrieval主・capability補助 + first_lpゲート) ----
        if self.planner is not None and mode == 'DEEP':
            inj_code, inj_info = self._inject_retry(spec, tests, task_name)
            attempts.append({'mode': 'DEEP_inject', 'gate': inj_info.get('gate'),
                             'gated': inj_info.get('gated', 0),
                             'n_tried': len(inj_info.get('attempts', [])),
                             'rescued_by': inj_info.get('rescued_by')})
            if inj_code:
                return {'ok': True, 'mode': 'DEEP', 'primitives': (inj_info.get('rescued_by') or {}).get('cand'),
                        'plan_src': 'inject_retry', 'code': inj_code, 'code_src': 'inject_retry',
                        'decision': decision, 'trail': trail + [{'inject_retry': True}],
                        'attempts': attempts, 'sec': round(time.time() - t0, 1),
                        'n_samples': total_samples}
        rep_error = None
        for _a in reversed(attempts):
            if _a.get('cand_errors'):
                rep_error = _a['cand_errors'][0]; break
            if _a.get('why'):
                rep_error = _a['why']; break
        if rep_error is None:
            rep_error = why_plan
        return {'ok': False, 'mode': mode, 'primitives': prims, 'plan_src': plan_src,
                'planner_raw': planner_raw, 'fail_stage': fail_stage,
                'error': rep_error,
                'decision': decision, 'trail': trail, 'attempts': attempts,
                'sec': round(time.time() - t0, 1), 'n_samples': total_samples,
                'status': 'UNSUPPORTED' if mode == 'DEEP' else 'FAILED'}

    # ---------- フィードバック (§13) ----------
    def feedback(self, spec, tests, result, capabilities=None):
        try:
            if result['ok']:
                self.cases.register(task=spec, goal=(result['primitives'][-1] if result['primitives'] else 'unknown'),
                                    capabilities=capabilities or [], primitives=result['primitives'],
                                    type_validation='passed', execution_validation='passed',
                                    test_count=len(tests), failure_count=0,
                                    meta={'mode': result['mode'], 'code_src': result['code_src']})
                self.stats['registered'] += 1
            else:
                why = result['attempts'][-1].get('why', 'INVALID_PLAN') if result['attempts'] else 'INVALID_PLAN'
                ftype = {'low_support': 'SPECIFICATION_MISMATCH', 'tie_both_wrong': 'SPECIFICATION_MISMATCH',
                         'no_candidate': 'INVALID_PLAN', 'no_plan': 'INVALID_PLAN',
                         'verified_pass_but_low_support': 'SPECIFICATION_MISMATCH'}.get(why, 'RUNTIME_ERROR')
                self.cases.register_failure(task=spec, attempted=result['attempts'][-1].get('plan') or [],
                                            failure_type=ftype, detail=str(why))
                self.stats['failure'] += 1
        except Exception as e:
            self.stats['feedback_error'] += 1
            if self.verbose:
                print('feedback error', e)


def main():
    if '--seed' in sys.argv:
        seed_everything(int(sys.argv[sys.argv.index('--seed') + 1]))
    if '--query' in sys.argv:
        spec = sys.argv[sys.argv.index('--query') + 1]
        e = Engine()
        r = e.solve(spec, [])
        print(json.dumps({k: v for k, v in r.items() if k != 'code'}, ensure_ascii=False, indent=1))
        print(r.get('code', '')[:300])
    else:
        print(__doc__)


if __name__ == '__main__':
    main()
