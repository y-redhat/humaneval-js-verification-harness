# v3/next_modules/test_next_modules.py — Task A の最小ユニットテスト
# 実行:  python v3/next_modules/test_next_modules.py
#        (または python -m unittest discover -s v3/next_modules -p 'test_*.py')
# 方針: 標準ライブラリのみ。torch / sentencepiece / node を一切起動しない
#       (並行中の学習・評価に負荷をかけない)。既存 v3/*.py は **読み取りのみ**。
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import feedback_to_train as ft            # noqa: E402
import forgetting_guard as fg             # noqa: E402
import form_input as fi                   # noqa: E402
import metrics_v3 as m3                   # noqa: E402
import plan_output_schema as pos          # noqa: E402
import sampling_policy as sp              # noqa: E402
import unknown_classifier as uc           # noqa: E402


# ==================================================================== sampling
class TestSamplingPolicy(unittest.TestCase):
    def test_engine_source_constants(self):
        """engine.py の実ソースから N_BY_MODE / T_BY_MODE / SAMPLE_LIMIT / DEPTH_LIMIT を読む。"""
        d = sp.legacy_values_from_engine_source()
        self.assertEqual(d['N_BY_MODE'], {'FAST': 1, 'PLAN': 5, 'DEEP': 5})
        self.assertEqual(d['T_BY_MODE'], {'FAST': 0.0, 'PLAN': 0.8, 'DEEP': 1.0})
        self.assertEqual(d['SAMPLE_LIMIT'], 30)
        self.assertEqual(d['DEPTH_LIMIT'], 2)

    def test_disabled_is_identical_to_engine(self):
        """enabled=False は engine.py:17-18 と同一値を返す (旧互換)。"""
        eng = sp.legacy_values_from_engine_source()
        pol = sp.SamplingPolicy()          # 既定 = disabled
        self.assertFalse(pol.enabled)
        for mode in ('FAST', 'PLAN', 'DEEP'):
            self.assertEqual(pol.temperature(mode), eng['T_BY_MODE'][mode])
            self.assertEqual(pol.t_by_mode[mode], eng['T_BY_MODE'][mode])
            self.assertEqual(pol.n_by_mode[mode], eng['N_BY_MODE'][mode])
            for consumed in (0, 1, 5, 29, 30, 40):
                expect = min(eng['N_BY_MODE'][mode], eng['SAMPLE_LIMIT'] - consumed)
                self.assertEqual(pol.n_for(mode, consumed=consumed), max(0, expect),
                                 f'{mode} consumed={consumed}')
        self.assertEqual(pol.sample_limit, eng['SAMPLE_LIMIT'])
        self.assertEqual(pol.depth_limit, eng['DEPTH_LIMIT'])
        # stage を跨いでも旧互換時は engine と同じ (stage は効かない)
        self.assertEqual(pol.n_for('PLAN', consumed=25, stage='replan'), 5)
        self.assertEqual(pol.stage_allowance('replan'), 30)

    def test_stage_budget_sums_to_30(self):
        self.assertEqual(sum(sp.STAGE_BUDGET.values()), 30)
        self.assertEqual(sp.STAGE_BUDGET, {'initial': 11, 'regen_lowconf': 10, 'replan': 9})
        pol = sp.SamplingPolicy(enabled=True)
        for stage in sp.STAGES:
            self.assertEqual(pol.stage_allowance(stage), sp.STAGE_BUDGET[stage])
        # 合計が sample_limit を超えない
        self.assertLessEqual(sum(pol.stage_allowance(s) for s in sp.STAGES), pol.sample_limit)

    def test_budget_never_exceeds_limit(self):
        b = sp.SamplingPolicy(enabled=True).budget()
        self.assertEqual(b.take(10), 10)
        self.assertEqual(b.take(100), 20)
        self.assertEqual(b.take(10), 0)
        self.assertEqual(b.remaining, 0)

    def test_depth_guard(self):
        pol = sp.SamplingPolicy(enabled=True)
        self.assertTrue(pol.allow_replan(0))
        self.assertTrue(pol.allow_replan(1))
        self.assertFalse(pol.allow_replan(2))       # DEPTH_LIMIT=2
        self.assertFalse(pol.allow_replan(3))
        # 再計画ガードが効くと n_for は 0
        self.assertEqual(pol.n_for('DEEP', consumed=0, stage='replan', depth=2), 0)
        self.assertEqual(pol.n_for('DEEP', consumed=0, stage='replan', depth=1), 5)

    def test_temperature_schedule(self):
        legacy = sp.SamplingPolicy()
        self.assertEqual(legacy.temperature('FAST'), 0.0)
        self.assertEqual(legacy.temperature('PLAN'), 0.8)
        self.assertEqual(legacy.temperature('DEEP'), 1.0)
        self.assertEqual(set(legacy.schedule()['PLAN']), {'initial'})   # 旧互換は 1 段のみ
        v3 = sp.SamplingPolicy(enabled=True)
        # FAST は常に貪欲 (0.0)、PLAN/DEEP のみ段階で上昇
        for stage in sp.STAGES:
            self.assertEqual(v3.temperature('FAST', stage), 0.0)
        self.assertLess(v3.temperature('PLAN', 'initial'), v3.temperature('PLAN', 'replan'))
        self.assertLessEqual(v3.temperature('DEEP', 'replan'), 1.5)

    def test_unknown_stage_raises(self):
        pol = sp.SamplingPolicy(enabled=True)
        with self.assertRaises(KeyError):
            pol.stage_allowance('nope')
        with self.assertRaises(KeyError):
            sp.SamplingPolicy().allow_stage('nope')


# ========================================================== unknown_classifier
class TestUnknownClassifier(unittest.TestCase):
    BASE = {'entropy': 0.4, 'pattern_match': 0.9, 'primitive_coverage': 1.0,
            'novelty': 0.2, 'composition_complexity': 1, 'execution_failed': False,
            'agreement_ratio': 1.0, 'confidence_score': 0.9}

    def test_router3_source_has_feature_keys(self):
        """router3.py:197-205 の特徴量辞書キーが実ソースに存在することを確認 (読み取りのみ)。"""
        src = (V3 / 'router3.py').read_text(encoding='utf-8')
        for k in uc.ROUTER3_FEATURE_KEYS:
            self.assertIn(f"'{k}'", src, f'router3.py に {k} が無い')
        # :205 の unknown 複合条件のしきい値も実ソースと一致
        self.assertIn("f['pattern_match'] < 0.35 and f['novelty'] > 0.7", src)

    def test_missing_key_raises(self):
        with self.assertRaises(KeyError):
            uc.classify({'entropy': 0.1})

    def test_is_unknown_rederived_when_absent(self):
        f = dict(self.BASE, pattern_match=0.1, novelty=0.9, primitive_coverage=0.0)
        f.pop('is_unknown', None)
        out = uc.features_from_router3(f)
        self.assertTrue(out['is_unknown'])

    def test_all_seven_labels_reachable(self):
        cases = {
            uc.CLASS_KNOWN: self.BASE,
            uc.CLASS_EXECUTION: dict(self.BASE, execution_failed=True),
            uc.CLASS_UNKNOWN_PRIMITIVE: dict(self.BASE, pattern_match=0.1, novelty=0.9,
                                             primitive_coverage=0.0),
            uc.CLASS_UNKNOWN_COMPOSITION: dict(self.BASE, primitive_coverage=0.5),
            uc.CLASS_UNKNOWN_SPEC: dict(self.BASE, pattern_match=0.5, novelty=0.9),
            uc.CLASS_UNKNOWN_DISTRIBUTION: dict(self.BASE, entropy=1.9),
            uc.CLASS_UNKNOWN_AMBIGUOUS: dict(self.BASE, agreement_ratio=0.95,
                                             confidence_score=0.3),
        }
        seen = set()
        for expect, feat in cases.items():
            out = uc.classify(feat)
            self.assertEqual(out['label'], expect, f'{expect} に到達できない: {out["reason"]}')
            self.assertIn(out['kind'], ('known', 'unknown', 'execution'))
            self.assertIn(out['mode'], ('FAST', 'PLAN', 'DEEP'))
            seen.add(out['label'])
        self.assertEqual(seen, set(uc.ALL_LABELS))
        self.assertEqual(len(uc.UNKNOWN_CLASSES), 5)

    def test_deterministic(self):
        f = dict(self.BASE, entropy=1.0)
        self.assertEqual(uc.classify(f), uc.classify(f))

    def test_classify_many(self):
        res = uc.classify_many([self.BASE, dict(self.BASE, execution_failed=True)])
        self.assertEqual(res['n'], 2)
        self.assertEqual(res['by_label'].get(uc.CLASS_KNOWN), 1)
        self.assertEqual(res['unknown_rate'], 0.0)


# ======================================================== plan_output_schema
class TestPlanOutputSchema(unittest.TestCase):
    LEGACY = ('<PLAN> goal: compose_a__b required_capabilities: arithmetic '
              'selected_primitives: a, b composition: a -> b status: COMPOSABLE </PLAN>')

    def test_planner_source_regex_literals(self):
        """planner.py:129-152 の正規式が本モジュールと逐次同一であること (同期テスト)。"""
        src = (V3 / 'planner.py').read_text(encoding='utf-8')
        self.assertIn(pos.LEGACY_RE_COMPOSITION, src)
        self.assertIn(pos.LEGACY_RE_STATUS, src)
        self.assertIn(pos.LEGACY_RE_TARGET, src)
        self.assertIn("('none', 'unsupported', 'too_complex')", src)

    def test_engine_max_primitives_matches(self):
        src = (V3 / 'engine.py').read_text(encoding='utf-8')
        m = re.search(r'^MAX_PRIMITIVES\s*=\s*(\d+)', src, re.M)
        self.assertIsNotNone(m)
        self.assertEqual(pos.MAX_PRIMITIVES, int(m.group(1)))

    def test_legacy_extract(self):
        ex = pos.extract(self.LEGACY)
        self.assertEqual(ex.format, 'legacy')
        self.assertEqual(ex.primitives, ['a', 'b'])
        self.assertEqual(ex.expr, 'a -> b')
        self.assertEqual(ex.status, 'COMPOSABLE')

    def test_legacy_reject_tokens(self):
        for tok in ('none', 'unsupported', 'too_complex'):
            txt = f'<PLAN> goal: g selected_primitives: {tok} composition: none ' \
                  f'status: UNSUPPORTED </PLAN>'
            self.assertEqual(pos.parse_legacy_target(txt), [])

    def test_legacy_no_plan(self):
        self.assertEqual(pos.parse_legacy_target('no tags here'), [])
        self.assertIsNone(pos.parse_legacy_composition('no tags here'))
        self.assertIsNone(pos.parse_legacy_status('no tags here'))

    def test_new_tags_extract(self):
        txt = pos.format_output('THINK', ['map_square', 'prefix_sums'],
                                expr='map_square(prefix_sums(x))',
                                think='two steps', why='because')
        ex = pos.extract(txt)
        self.assertEqual(ex.format, 'new')
        self.assertEqual(ex.primitives, ['map_square', 'prefix_sums'])
        self.assertEqual(ex.expr, 'map_square(prefix_sums(x))')
        self.assertEqual(ex.think, 'two steps')
        self.assertEqual(ex.why, 'because')
        self.assertEqual(ex.status, 'COMPOSABLE')

    def test_max_primitives_enforced(self):
        prims = [f'p{i}' for i in range(7)]
        got, trunc, too = pos.enforce_max_primitives(prims, 5, 'reject')
        self.assertEqual(got, [])
        self.assertTrue(too)
        got, trunc, too = pos.enforce_max_primitives(prims, 5, 'truncate')
        self.assertEqual(len(got), 5)
        self.assertTrue(trunc)
        self.assertFalse(too)
        # 新タグ経由でも強制される (タグ内が 6 個なら抽出側で切る/拒否る)
        ex = pos.extract('<PRIMITIVES> ' + ', '.join(prims) + ' </PRIMITIVES>',
                         policy='truncate')
        self.assertEqual(len(ex.primitives), 5)
        self.assertTrue(ex.truncated)
        # format_output 側で truncate 済みなら抽出側では既に 5 個
        ex_fmt = pos.extract(pos.format_output('MINIMAL', prims, policy='truncate'))
        self.assertEqual(len(ex_fmt.primitives), 5)
        self.assertFalse(ex_fmt.truncated)
        ex2 = pos.extract('<PRIMITIVES> ' + ', '.join(prims) + ' </PRIMITIVES>')
        self.assertEqual(ex2.primitives, [])
        self.assertTrue(ex2.too_complex)
        self.assertEqual(ex2.status, 'TOO_COMPLEX')

    def test_format_output_ex_exposes_dropped_flags(self):
        """`_trunc` 破棄の撤廃: format_output と同一文字列＋切り捨てメタを返す（Section 2）。"""
        prims = [f'p{i}' for i in range(7)]
        text_ex, meta = pos.format_output_ex('MINIMAL', prims, policy='truncate')
        self.assertEqual(text_ex, pos.format_output('MINIMAL', prims, policy='truncate'))
        self.assertTrue(meta['truncated'])
        self.assertEqual(meta['n_input'], 7)
        self.assertEqual(meta['n_kept'], 5)
        self.assertEqual(meta['dropped'], ['p5', 'p6'])          # 切られた分が可視化される
        # 既定 reject: 切らずに TOO_COMPLEX（文字列は従来と同一）
        text_r, meta_r = pos.format_output_ex('MINIMAL', prims)
        self.assertEqual(text_r, pos.format_output('MINIMAL', prims))
        self.assertTrue(meta_r['too_complex'])
        self.assertFalse(meta_r['truncated'])
        self.assertEqual(meta_r['n_kept'], 0)
        # 上限内ではフラグなし（文字列同一性の回帰チェック）
        text_ok, meta_ok = pos.format_output_ex('MINIMAL', ['a', 'b'])
        self.assertEqual(text_ok, pos.format_output('MINIMAL', ['a', 'b']))
        self.assertFalse(meta_ok['truncated'])
        self.assertFalse(meta_ok['too_complex'])
        self.assertEqual(meta_ok['n_input'], 2)
        self.assertEqual(meta_ok['dropped'], [])

    def test_prompt_modes(self):
        for mode in pos.MODES:
            p = pos.build_prompt('do x', io='a => 1', mode=mode, catalog=['a', 'b'])
            self.assertIn('<SPEC>do x</SPEC>', p)
            self.assertIn('CATALOG: a, b', p)
        self.assertNotIn('<THINK>', pos.build_prompt('x', mode='MINIMAL'))
        self.assertIn('<THINK>', pos.build_prompt('x', mode='THINK'))
        self.assertIn('<WHY>', pos.build_prompt('x', mode='WHY'))
        with self.assertRaises(ValueError):
            pos.build_prompt('x', mode='NOPE')

    def test_build_planner_input_matches_engine(self):
        src = (V3 / 'engine.py').read_text(encoding='utf-8')
        self.assertIn("'TASK: ' + spec + ' CATALOG: '", src)
        self.assertEqual(pos.build_planner_input('q', ['a', 'b']), 'TASK: q CATALOG: a, b')


# ========================================================== feedback_to_train
class TestFeedbackToTrain(unittest.TestCase):
    def test_validator_extraction(self):
        ns = ft.load_validator_functions()
        self.assertTrue(callable(ns['normalize_spec']))
        self.assertEqual(ns['normalize_spec']('  A\n\tB  '), 'a b')
        self.assertEqual(ns['normalize_spec']('X'), 'x')
        # validate_data_clean1.py の実ソースと一致すること
        src = (V3 / 'data_clean1' / 'validate_data_clean1.py').read_text(encoding='utf-8')
        self.assertIn(r"return re.sub(r'\s+', ' ', s.strip().lower())", src)
        self.assertEqual(ft.normalize_spec('  A  B '), 'a b')

    def test_module_side_effect_not_triggered(self):
        """validate_data_clean1.py を import せず、評価も走らせないこと。"""
        self.assertFalse(any('validate_data_clean1' in m for m in sys.modules
                             if m != 'feedback_to_train'))

    def test_eval_hash_gate_excludes(self):
        spec = 'write a function to frobnicate the zebra'
        h = hashlib.sha256(ft.normalize_spec(spec).encode('utf-8')).hexdigest()
        gate = {h}
        hit, where = ft.hash_is_eval(spec, None, gate)
        self.assertTrue(hit)
        self.assertEqual(where, 'spec')
        hit2, _ = ft.hash_is_eval('something else', None, gate)
        self.assertFalse(hit2)
        # composition_expr 側も検査される
        hit3, where3 = ft.hash_is_eval('other', 'a(b(x))', gate)
        self.assertFalse(hit3)
        gate2 = {hashlib.sha256(ft.normalize_spec('a(b(x))').encode()).hexdigest()}
        hit4, where4 = ft.hash_is_eval('other', 'a(b(x))', gate2)
        self.assertTrue(hit4)
        self.assertEqual(where4, 'composition_expr')

    def test_real_eval_hashes_load(self):
        p = ft.DEFAULT_EVAL_HASHES
        self.assertTrue(p.exists(), f'{p} が無い')
        hs = ft.load_eval_hashes(p)
        self.assertEqual(len(hs), 1616)
        self.assertTrue(all(len(x) == 64 for x in hs))

    def test_gate_keeps_data_clean1_clean(self):
        """既存 data_clean1 3 ファイルに eval ハッシュ一致行が 0 件であること (読み取りのみ)。"""
        hs = ft.load_eval_hashes()
        d = V3 / 'data_clean1'
        total = 0
        for name in ('data_clean1_fix.jsonl', 'data_clean1_aug.jsonl',
                     'data_clean1_aug_io.jsonl'):
            with open(d / name, encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    hit, _ = ft.hash_is_eval(r.get('spec'), r.get('composition_expr'), hs)
                    total += int(hit)
        self.assertEqual(total, 0)

    def test_build_rows_deterministic_and_gated(self):
        a = ft.build_rows()
        b = ft.build_rows()
        self.assertEqual(json.dumps(a['rows'], sort_keys=True, ensure_ascii=False),
                         json.dumps(b['rows'], sort_keys=True, ensure_ascii=False))
        self.assertGreater(a['stats']['n_rows'], 0)
        # reject 行は io 空で良い / それ以外は io 必須 (ゲータ nonreject_no_empty_io)
        for r in a['rows']:
            if r['task'] != 'reject':
                self.assertTrue(str(r.get('io') or '').strip(),
                                f'非 reject で io 空: {r}')
            else:
                self.assertEqual(r['target'], ft.REJECT_TARGET)
                self.assertEqual(r['io'], '')
        # eval ハッシュ一致行が 1 件も入っていない
        hs = ft.load_eval_hashes()
        for r in a['rows']:
            hit, _ = ft.hash_is_eval(r.get('spec'), r.get('target'), hs)
            self.assertFalse(hit)
        self.assertEqual(a['stats']['eval_hashes'], 1616)

    def test_writer_gates_empty_io(self):
        rows = [{'spec': 'x', 'io': '', 'primitives': ['a'], 'task': 'known'},
                {'spec': 'y', 'io': '', 'target': ft.REJECT_TARGET, 'primitives': [],
                 'task': 'reject'}]
        buf = HERE / '_test_feedback_rows.jsonl'
        try:
            out = ft.write_jsonl(rows, buf)
            self.assertEqual(out['written'], 1)
            self.assertEqual(out['skipped_empty_io'], 1)
            lines = buf.read_text(encoding='utf-8').strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])['task'], 'reject')
        finally:
            if buf.exists():
                buf.unlink()

    def test_why_target_matches_builder(self):
        src = (V3 / 'build_planner_tasks.py').read_text(encoding='utf-8')
        self.assertIn("' status: COMPOSABLE </PLAN> <WHY> ' + why_for(", src)
        self.assertIn('reversing the order would feed', src)
        t = ft.why_target(['a', 'b'], ['arithmetic'])
        self.assertIn('selected_primitives: a, b', t)
        self.assertIn('<WHY>', t)
        self.assertTrue(t.endswith('</WHY>'))

    def test_io_from_catalog_full_retention(self):
        """切り捨て撤廃: `tcs[:3]` / `tc["input"][0]` ともに全量保持（Section 2）。

        - test_cases が 5 件あっても 5 件すべてが io に入る（旧: 先頭 3 件）。
        - input が複数引数でも全引数が書かれる（旧: 第 1 引数のみ）。
        """
        catalog = {'p_multi': {'test_cases': [
            {'input': [i, f'x{i}'], 'output': i * 2} for i in range(5)]}}
        io = ft._io_from_catalog(['p_multi'], catalog)
        self.assertIn('0, x0 => 0', io)               # 全引数
        self.assertIn('4, x4 => 8', io)               # 5 件目（旧 [:3] なら欠落）
        self.assertEqual(len(io.split(' ; ')), 5)     # 全テストケース
        # 単一引数・2 件のみのカタログも従来どおり動作する
        io2 = ft._io_from_catalog(['p_one'], {'p_one': {'test_cases': [
            {'input': [1], 'output': 2}, {'input': [3], 'output': 4}]}})
        self.assertEqual(io2, '1 => 2 ; 3 => 4')
        # test_cases 無し /複数原語は従来どおり空
        self.assertEqual(ft._io_from_catalog(['p_none'], {'p_none': {}}), '')
        self.assertEqual(ft._io_from_catalog(['a', 'b'], catalog), '')


# ============================================================ forgetting_guard
class TestForgettingGuard(unittest.TestCase):
    ROWS = list(range(50))

    def test_default_is_zero_penalty(self):
        g = fg.ForgettingGuard()
        self.assertEqual(g.mode, 'replay_only')
        self.assertEqual(g.penalty(), 0.0)
        self.assertEqual(g.hook(1.25), 1.25)
        for mode in fg.MODES:
            g2 = fg.ForgettingGuard(mode=mode)     # ewc_lambda / houdini は既定 0
            self.assertEqual(g2.penalty(), 0.0, mode)
            self.assertEqual(g2.hook(2.0), 2.0, mode)

    def test_replay_matches_colab_planner(self):
        """colab_planner.py:109-113 と同一 (seed=42, k=int(len*ratio))。"""
        src = (V3 / 'colab_planner.py').read_text(encoding='utf-8')
        self.assertIn("_r.seed(42)", src)
        self.assertIn("_r.sample(tr_all, int(len(tr_all) * a.replay))", src)
        ratio = 0.2
        expect_k = int(len(self.ROWS) * ratio)
        self.assertEqual(len(fg.replay_rows(self.ROWS, ratio)), expect_k)
        rng = random.Random(42)
        expect = rng.sample(self.ROWS, expect_k)
        self.assertEqual(fg.replay_rows(self.ROWS, ratio), expect)
        g = fg.ForgettingGuard(replay_ratio=ratio)
        mixed = g.mix([999], self.ROWS)
        self.assertEqual(mixed[0], 999)
        self.assertEqual(len(mixed), 1 + expect_k)
        self.assertEqual(g.stats['replayed'], expect_k)

    def test_replay_ratio_zero(self):
        self.assertEqual(fg.replay_rows(self.ROWS, 0.0), [])
        g = fg.ForgettingGuard(replay_ratio=0.0)
        self.assertEqual(g.mix([1], self.ROWS), [1])

    def test_ewc_lambda_zero_is_identity(self):
        params = {'w': 1.0}
        self.assertEqual(fg.ewc_penalty(params, {'w': 2.0}, {'w': 0.0}, 0.0), 0.0)
        self.assertEqual(fg.ewc_penalty(params, {}, {}, 1.0), 0.0)

    def test_ewc_lambda_positive_produces_penalty(self):
        v = fg.ewc_penalty({'w': 2.0}, {'w': 3.0}, {'w': 1.0}, 1.0)
        self.assertAlmostEqual(v, 0.5 * 3.0 * (2.0 - 1.0) ** 2)
        g = fg.ForgettingGuard(mode='ewc', ewc_lambda=1.0,
                               fisher={'w': 3.0}, anchor={'w': 1.0})
        self.assertGreater(g.penalty(params={'w': 2.0}), 0.0)

    def test_asfloat_failure_warns_instead_of_silent_zero(self):
        """A5: 変換失敗を黙って 0.0 にせず警告を記録する（返り値は従来どおり 0.0）。"""
        fg.pop_warnings()                                   # 前テストの警告をクリア

        class BadVal:
            def item(self):
                raise RuntimeError('boom')

            def __float__(self):
                raise TypeError('no float for you')

        self.assertEqual(fg._asfloat(BadVal()), 0.0)         # 従来どおり 0.0（挙動不変）
        got = fg.pop_warnings()
        self.assertTrue(any('asfloat_item_failed' in w for w in got), got)
        self.assertEqual(fg.WARNINGS, [])                    # pop でクリア

        # _dot の except pass（旧: 理由を捨てていた）も記録される。
        # .mul が在って例外 → 従来どおり float(a)*float(b) にフォールバック（挙動不変）。
        class BadMul:
            def mul(self, o):
                raise RuntimeError('boom')

            def sum(self):
                return 1.0                              # mul 成功時のみ到達

            def __float__(self):
                return 3.0

        self.assertEqual(fg._dot(BadMul(), 2.0), 6.0)        # フォールバック結果は従来どおり
        self.assertTrue(any('dot_mul_failed' in w for w in fg.pop_warnings()))
        # as_dict に warnings が載る（可視化）
        g = fg.ForgettingGuard()
        g.as_dict()
        self.assertIn('warnings', g.as_dict())

    def test_houdini_stub(self):
        self.assertEqual(fg.houdini_stub(), 0.0)
        self.assertAlmostEqual(fg.houdini_stub(fn=lambda m, p: 0.5), 0.5)

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            fg.ForgettingGuard(mode='nope')
        with self.assertRaises(ValueError):
            fg.ForgettingGuard(replay_ratio=2.0)


# ================================================================== form_input
class TestFormInput(unittest.TestCase):
    FORM = {'op': 'chunk', 'args': ['arr', 'n'],
            'in_types': ['array<number>', 'number'],
            'out_type': 'array<array<number>>', 'mode': 'PLAN',
            'constraints': ['pure function', 'no mutation']}

    def test_adapt(self):
        d = fi.adapt(self.FORM)
        self.assertEqual(d['spec'],
                         fi.spec_from_op('chunk', ['arr', 'n'],
                                         ['array<number>', 'number'],
                                         'array<array<number>>'))
        self.assertEqual(d['manual'], 'PLAN')
        self.assertEqual(d['constraints'], ['pure function', 'no mutation'])
        self.assertEqual(d['op'], 'chunk')
        self.assertEqual(d['task_name'], 'chunk')
        self.assertIn('spec', d)

    def test_default_manual_is_auto(self):
        self.assertEqual(fi.adapt({'op': 'len'})['manual'], 'AUTO')
        self.assertEqual(fi.to_manual({'op': 'len'}), 'AUTO')

    def test_spec_passthrough(self):
        d = fi.adapt({'op': 'len', 'spec': 'return the length of an array'})
        self.assertEqual(d['spec'], 'return the length of an array')

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            fi.adapt({})
        with self.assertRaises(ValueError):
            fi.adapt({'op': 'Bad Op'})
        with self.assertRaises(ValueError):
            fi.adapt({'op': 'x', 'mode': 'TURBO'})
        with self.assertRaises(ValueError):
            fi.adapt({'op': 'x', 'args': ['a', 'b'], 'in_types': ['number']})
        with self.assertRaises(ValueError):
            fi.adapt({'op': 'x', 'tests': [{'call': 'f(1)'}]})

    def test_catalog_cross_check(self):
        cat = {'chunk': {'input_types': ['array<number>', 'number'],
                         'output_type': 'array<array<number>>'}}
        ok = fi.validate_against_catalog(self.FORM, cat)
        self.assertTrue(ok['ok'], ok['issues'])
        bad = fi.validate_against_catalog({'op': 'chunk', 'in_types': ['number']}, cat)
        self.assertFalse(bad['ok'])
        self.assertTrue(any('arity' in i for i in bad['issues']))
        miss = fi.validate_against_catalog({'op': 'nope'}, cat)
        self.assertFalse(miss['ok'])

    def test_to_helpers(self):
        self.assertTrue(fi.to_constraints(self.FORM))
        self.assertEqual(len(fi.to_constraints(self.FORM)), 2)


# ================================================================ metrics_v3
class TestMetricsV3(unittest.TestCase):
    SET_REC = [
        {'idx': 0, 'spec': 'sum array', 'gold': ['sum_array'], 'mode': 'FAST',
         'plan_src': 'pattern', 'code_src': 'pattern+atom_plan', 'exec_success': True,
         'plan_ok': True, 'planner_raw': None, 'planner_prims': ['sum_array'],
         'final_prims': ['sum_array'], 'fail_stage': None, 'error': None,
         'attempts': [{'mode': 'FAST', 'plan': ['sum_array'], 'plan_src': 'pattern',
                       'why_plan': 'atom_plan(verified)', 'n_cand': 1}],
         'trail': [{'mode': 'FAST'}],
         'why': '<WHY> sum_array alone provides the required behavior. </WHY>'},
        {'idx': 1, 'spec': 'a then b', 'gold': ['a', 'b'], 'mode': 'PLAN',
         'plan_src': 'planner', 'code_src': None, 'exec_success': False, 'plan_ok': False,
         'planner_raw': None, 'planner_prims': ['a', 'zz'],
         'final_prims': ['a', 'zz'], 'fail_stage': 'validate_plan',
         'error': 'catalog_miss:zz',
         'attempts': [{'mode': 'PLAN', 'plan': ['a', 'zz'], 'plan_src': 'planner',
                       'why_plan': 'catalog_miss:zz'}],
         'trail': [], 'why': None},
        {'idx': 2, 'spec': 'x', 'gold': ['p', 'q'], 'mode': 'DEEP', 'plan_src': 'planner',
         'code_src': None, 'exec_success': False, 'plan_ok': False, 'planner_raw': None,
         'planner_prims': ['p', 'q'], 'final_prims': ['p', 'q'],
         'fail_stage': 'validate_plan', 'error': 'type_mismatch:p(number)->q(string)',
         'attempts': [{'mode': 'DEEP', 'plan': ['p', 'q'], 'plan_src': 'planner',
                       'why_plan': 'type_mismatch:p(number)->q(string)'}],
         'trail': [], 'why': None},
    ]

    UNKNOWN_REC = [
        {'tid': 'gcd', 'solved': True, 'ok': True, 'rejected': False, 'plan_ok': True,
         'mode': 'DEEP', 'plan_src': 'case', 'code_src': 'case+ok',
         'prims': ['loop_iterate', 'modulo']},
        {'tid': 'average', 'solved': False, 'ok': False, 'rejected': True, 'plan_ok': False,
         'mode': 'DEEP', 'plan_src': None, 'code_src': None, 'prims': []},
        {'tid': 'sha256_hex', 'solved': True, 'ok': False, 'rejected': True,
         'plan_ok': None, 'mode': 'DEEP', 'plan_src': None, 'code_src': None, 'prims': []},
        {'tid': 'not_a_tid', 'solved': False, 'ok': False, 'rejected': False,
         'plan_ok': None, 'mode': 'DEEP', 'plan_src': None, 'code_src': None, 'prims': []},
    ]

    def test_unknown_split_is_12_plus_3(self):
        s = m3.unknown_split(m3.ALL_UNKNOWN_TIDS)
        self.assertEqual(s['n_main'], 12)
        self.assertEqual(s['n_reference'], 3)
        self.assertEqual(s['n_main'] + s['n_reference'], 15)
        self.assertEqual(set(m3.MAIN_UNKNOWN_TIDS) & set(m3.REFERENCE_UNKNOWN_TIDS), set())
        self.assertEqual(set(m3.MAIN_UNKNOWN_TIDS) | set(m3.REFERENCE_UNKNOWN_TIDS),
                         set(m3.ALL_UNKNOWN_TIDS))
        # build_planner_tasks.py:12-14 の 15 tid と一致すること
        src = (V3 / 'build_planner_tasks.py').read_text(encoding='utf-8')
        block = src[src.index('UNKNOWN_HOLDOUT ='):src.index('cat = json.load')]
        listed = set(re.findall(r"'([a-z0-9_]+)'", block))
        self.assertEqual(listed, set(m3.ALL_UNKNOWN_TIDS))

    def test_unknown_resolution_split(self):
        out = m3.unknown_resolution(self.UNKNOWN_REC)
        self.assertEqual(out['n'], 4)
        self.assertEqual(out['main']['n'], 2)                  # gcd + sha256_hex
        self.assertEqual(out['main']['rate'], 1.0)
        self.assertEqual(out['reference']['n'], 1)             # average
        self.assertEqual(out['reference']['rate'], 0.0)
        self.assertEqual(out['unassigned']['n'], 1)            # not_a_tid は隔離
        # sha256_hex は UNSUPPORTED で正しく拒否 -> 正解として数える
        self.assertEqual(out['by_kind'].get('correct_rejection'), 1)
        self.assertIn('sha256_hex', out['main']['tids'])
        self.assertNotIn('average', out['main']['tids'])

    def test_planner_validity(self):
        out = m3.planner_validity(self.SET_REC)
        self.assertEqual(out['n'], 3)
        self.assertEqual(out['valid'], 1)
        self.assertEqual(out['catalog_miss'], 1)
        self.assertEqual(out['type_mismatch'], 1)
        self.assertAlmostEqual(out['rate'], 1 / 3, places=3)

    def test_type_validation_rate(self):
        out = m3.type_validation_rate(self.SET_REC)
        self.assertEqual(out['n_plans'], 3)
        self.assertEqual(out['mismatch'], 1)
        self.assertEqual(out['passed'], 1)
        self.assertTrue(any('type_mismatch' in s for s in out['mismatch_samples']))

    def test_specification_accuracy(self):
        out = m3.specification_accuracy(self.SET_REC)
        self.assertEqual(out['n'], 3)
        self.assertEqual(out['correct'], 2)
        self.assertAlmostEqual(out['rate'], 2 / 3, places=3)
        self.assertIn('1', out['by_gold_len'])

    def test_why_quality(self):
        out = m3.why_quality(self.SET_REC)
        self.assertEqual(out['n'], 3)
        self.assertEqual(out['present'], 1)
        self.assertEqual(out['non_empty'], 1)
        self.assertEqual(out['grounded'], 1)
        self.assertAlmostEqual(out['present_rate'], 1 / 3, places=3)

    def test_augment_report_non_mutating(self):
        rep = {'planner': 'x', 'sets': {'comp': {'n': 3, 'exec_success': 0.5,
                                                 'plan_accuracy': 0.3, 'modes': {},
                                                 'sec': 1.0, 'samples': self.SET_REC},
                                        'unknown_kb': {'n': 4, 'exec_success': 0.5,
                                                       'ok': 1, 'correct_rej': 1,
                                                       'plan_accuracy': 0.5, 'sec': 1.0,
                                                       'tasks': self.UNKNOWN_REC}}}
        snap = json.dumps(rep, sort_keys=True)
        out = m3.augment_report(rep)
        self.assertEqual(json.dumps(rep, sort_keys=True), snap)   # 入力は不変
        self.assertIn('metrics_v3', out['sets']['comp'])
        self.assertIn('unknown_resolution', out['sets']['unknown_kb']['metrics_v3'])
        self.assertEqual(out['metrics_v3']['unknown_split']['main'],
                         list(m3.MAIN_UNKNOWN_TIDS))
        self.assertEqual(m3.metric_names(), list(m3.METRIC_NAMES))

    def test_empty_records(self):
        out = m3.planner_validity([])
        self.assertIsNone(out['rate'])
        self.assertEqual(m3.augment_report({'sets': {'x': {'n': 0}}})
                         ['sets']['x']['metrics_v3']['n_records'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
