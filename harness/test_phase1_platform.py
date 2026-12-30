# v3/next_modules/harness/test_phase1_platform.py — Phase 1（④ capabilities / ⑤ ablation・estimator・UsageTracker）テスト
# 実行: python v3/next_modules/harness/test_phase1_platform.py
from __future__ import annotations

import sys
import unittest
from unittest import mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
NM = HERE.parent
for p in (str(NM), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from harness import budget_est, capabilities, usage, ablation          # noqa: E402
from harness.config import KEY_DEFAULTS, HarnessConfig                  # noqa: E402

# H0 スナップショット（変更統制）: 既定 57 キー × baseline_legacy の config_hash。
# これが変わったら「無自覚なベースライン汚染」として落ちる。
H0_HASH_SNAPSHOT = 'c8bc7e0d7b87'
ABLATION_HASH_SNAPSHOT = 'a7cecd2a93a4'


class TestCapabilities(unittest.TestCase):
    def test_known_model_exact_key(self):
        caps, warns = capabilities.resolve_capabilities('qwen2.5-coder-3b-instruct-q4_k_m')
        self.assertEqual(warns, [])
        self.assertEqual(caps['model_family'], 'qwen2.5-coder')
        self.assertEqual(caps['logprobs_mode'], 'openai_chat')
        self.assertEqual(caps['chars_per_token_p10'], 2.4)
        self.assertTrue(caps['supports_prefix_cache'])

    def test_unknown_model_is_conservative_and_warns(self):
        caps, warns = capabilities.resolve_capabilities('some-unknown-model-xx')
        self.assertEqual(caps['chars_per_token_p10'], 2.0)
        self.assertEqual(caps['logprobs_mode'], 'none')
        self.assertEqual(caps['thought_tag_style'], 'think')
        self.assertTrue(any('unknown model' in w for w in warns))

    def test_no_substring_inference(self):
        # 'deepseek' を部分文字列に持つだけの未知名は推定されない（完全一致のみ）
        caps, warns = capabilities.resolve_capabilities('my-deepseek-clone')
        self.assertEqual(caps['model_family'], 'unknown')
        self.assertTrue(warns)

    def test_provider_override_layer(self):
        caps, warns = capabilities.resolve_capabilities(
            'qwen2.5-coder-1.5b-instruct-q4_k_m', provider='llama_cpp_b13735')
        self.assertEqual(caps['logprobs_mode'], 'openai_chat')
        caps2, w2 = capabilities.resolve_capabilities(
            'qwen2.5-coder-1.5b-instruct-q4_k_m', provider='unknown-prov')
        self.assertTrue(any('unknown provider' in w for w in w2))

    def test_runtime_and_env_override(self):
        caps, warns = capabilities.resolve_capabilities(
            'qwen2.5-coder-3b-instruct-q4_k_m',
            runtime_override={'recommended_max_tokens': 2048},
            env={'HARNESS_CAP_CHARS_PER_TOKEN_P10': '1.9'})
        self.assertEqual(caps['recommended_max_tokens'], 2048)
        self.assertAlmostEqual(caps['chars_per_token_p10'], 1.9)
        # 未知キーは無視され warning が出る
        caps2, warns2 = capabilities.resolve_capabilities(
            'qwen2.5-coder-3b-instruct-q4_k_m', runtime_override={'bogus_key': 1})
        self.assertTrue(any('bogus_key' in w for w in warns2))

    def test_capability_table_json_roundtrip(self):
        import json
        doc = json.loads(capabilities.capability_table_json())
        self.assertIn('fields', doc)
        self.assertIn('models', doc)
        self.assertEqual(set(doc['fields']), set(capabilities.CAPABILITY_FIELDS))


class TestBudgetEstimator(unittest.TestCase):
    def test_estimate_is_conservative_ceil(self):
        self.assertEqual(budget_est.estimate_tokens('', chars_per_token=2.4), 0)
        self.assertEqual(budget_est.estimate_tokens('a' * 10, chars_per_token=2.4), 5)  # ceil(4.16)
        self.assertGreaterEqual(budget_est.estimate_tokens('x' * 100, chars_per_token=2.0),
                                budget_est.estimate_tokens('x' * 100, chars_per_token=2.6))

    def test_pre_send_guard_clips_overflow(self):
        # 最悪入力 953 + max_tokens 4096 > n_ctx 4096 → クリップ（送信前にブロック）
        allowed, clipped, reason = budget_est.pre_send_guard(953, 4096, 4096)
        self.assertTrue(clipped)
        self.assertEqual(allowed, 4096 - 953 - budget_est.N_CTX_MARGIN)
        self.assertIn('clipped', reason)
        # 余裕があれば素通し
        a2, c2, r2 = budget_est.pre_send_guard(953, 1024, 4096)
        self.assertFalse(c2)
        self.assertEqual(a2, 1024)
        # 溢れ → allowed=0
        a3, c3, r3 = budget_est.pre_send_guard(4096, 1024, 4096)
        self.assertTrue(c3)
        self.assertEqual(a3, 0)

    def test_prepare_request_budget_without_server(self):
        msgs = [{'role': 'user', 'content': 'x' * 1000}]
        r = budget_est.prepare_request_budget(msgs, 1024, 4096, port=None)
        self.assertEqual(r['est_source'], 'estimate')
        self.assertGreater(r['est_prompt_tokens'], 0)
        self.assertFalse(r['clipped'])
        self.assertEqual(r['allowed_max_tokens'], 1024)

    def test_try_server_tokenize_failure_returns_none(self):
        out = budget_est.try_server_tokenize('hello', port=1, timeout=0.2)
        self.assertIsNone(out)


class TestUsageTracker(unittest.TestCase):
    def test_add_and_totals(self):
        t = usage.UsageTracker()
        t.add(model_tag='qwen3b', role='gen', prompt_tokens=100, completion_tokens=50,
              wall_ms=10.0)
        t.add(model_tag='qwen3b', role='fix', prompt_tokens=20, completion_tokens=10,
              wall_ms=5.0)
        tot = t.totals()
        self.assertEqual(tot['n_calls'], 2)
        self.assertEqual(tot['prompt_tokens'], 120)
        self.assertEqual(tot['completion_tokens'], 60)
        by = t.by_role()
        self.assertEqual(by['gen']['prompt_tokens'], 100)
        self.assertEqual(by['fix']['n_calls'], 1)

    def test_add_from_llama_maps_timings(self):
        t = usage.UsageTracker()
        t.add_from_llama(model_tag='qwen3b', role='gen',
                         usage={'prompt_tokens': 200, 'completion_tokens': 30,
                                'prompt_tokens_details': {'cached_tokens': 128}},
                         timings={'cache_n': 128, 'prompt_ms': 12.5, 'predicted_ms': 300.0},
                         wall_ms=320.0)
        r = t.rows()[0]
        self.assertEqual(r['cached_tokens'], 128)
        self.assertEqual(r['prompt_tokens'], 200)
        self.assertAlmostEqual(r['prompt_eval_ms'], 12.5)
        self.assertAlmostEqual(r['gen_ms'], 300.0)


class TestAblationBaseline(unittest.TestCase):
    def test_ablation_baseline_turns_off_extensions(self):
        vals = ablation.apply_ablation_baseline(KEY_DEFAULTS)
        self.assertTrue(ablation.is_ablation_baseline(vals))
        self.assertEqual(vals['fix_max_retries'], 0)
        self.assertFalse(vals['inject_retry'])
        self.assertFalse(vals['use_kb'])
        self.assertEqual(vals['supervisor_mode'], 'off')

    def test_ablation_does_not_mutate_input(self):
        src = dict(KEY_DEFAULTS)
        _ = ablation.apply_ablation_baseline(src)
        self.assertEqual(src['inject_retry'], KEY_DEFAULTS['inject_retry'])

    def test_ablation_hash_snapshot(self):
        h = HarnessConfig(ablation.apply_ablation_baseline(KEY_DEFAULTS),
                          'baseline_legacy').config_hash
        self.assertEqual(h, ABLATION_HASH_SNAPSHOT)


class TestConfigSnapshot(unittest.TestCase):
    """変更統制: 既定 57 キー × baseline_legacy の config_hash を固定（H0）。"""

    def test_h0_hash_unchanged(self):
        cfg = HarnessConfig(dict(KEY_DEFAULTS), 'baseline_legacy')
        self.assertEqual(cfg.config_hash, H0_HASH_SNAPSHOT)

    def test_57_keys_count(self):
        self.assertEqual(len(KEY_DEFAULTS), 57)


class TestAdditionalAcceptance(unittest.TestCase):
    """受け入れチェックリストの追加項目（キャッシュ・ロール合計・resolved_config 刻印）。"""

    def test_tokenize_cache_hit_does_not_call_twice(self):
        import json as _j
        calls = {'n': 0}

        class _R:
            def read(self): return _j.dumps({'tokens': [1, 2, 3]}).encode()
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def fake(req, timeout=None):
            calls['n'] += 1
            return _R()

        budget_est._TOKENIZE_CACHE.clear()
        try:
            with mock.patch.object(budget_est.urllib.request, 'urlopen', fake):
                a = budget_est.try_server_tokenize('hello world', port=9999)
                b = budget_est.try_server_tokenize('hello world', port=9999)
            self.assertEqual(a, 3); self.assertEqual(b, 3)
            self.assertEqual(calls['n'], 1)          # 2 回目はキャッシュヒット
        finally:
            budget_est._TOKENIZE_CACHE.clear()

    def test_usage_roles_sum_equals_total(self):
        t = usage.UsageTracker()
        for role in ('gen', 'fix', 'fork', 'verify', 'advisor'):
            t.add(model_tag='qwen3b', role=role, prompt_tokens=10, cached_tokens=2,
                  completion_tokens=5, prompt_eval_ms=1.0, gen_ms=2.0, wall_ms=3.0)
        tot = t.totals(); by = t.by_role()
        self.assertEqual(tot['prompt_tokens'], sum(v['prompt_tokens'] for v in by.values()))
        self.assertEqual(tot['completion_tokens'],
                         sum(v['completion_tokens'] for v in by.values()))
        self.assertEqual(tot['wall_ms'],
                         round(sum(v['wall_ms'] for v in by.values()), 2))
        self.assertEqual(set(by), {'gen', 'fix', 'fork', 'verify', 'advisor'})

    def test_estimator_kinds_and_margin(self):
        txt = 'あいうえお' * 20            # 日本語
        est_ja = budget_est.estimate_tokens(txt, kind='ja_comment')
        est_code = budget_est.estimate_tokens(txt, kind='code')
        self.assertGreaterEqual(est_ja, est_code)   # ja の係数 1.6 の方が保守的
        r = budget_est.prepare_request_budget([{'role': 'user', 'content': txt}],
                                              1024, 4096, port=None)
        self.assertEqual(r['margin'], 256)
        self.assertGreater(r['est_prompt_tokens'], 0)

    def test_resolved_config_stamps_capabilities_resolved(self):
        import tempfile, json as _j
        from harness.config import EndpointConfig
        from harness.telemetry import Telemetry
        with tempfile.TemporaryDirectory() as td:
            vals = dict(KEY_DEFAULTS); vals['trace_out'] = str(Path(td) / 'trace.jsonl')
            cfg = HarnessConfig(vals, 'baseline_legacy')
            ep = EndpointConfig(model='qwen2.5-coder-3b-instruct-q4_k_m').validate()
            tel = Telemetry(cfg, endpoint=ep)
            path = tel.write_sidecar()
            doc = _j.loads(Path(path).read_text(encoding='utf-8'))
            self.assertIn('capabilities_resolved', doc)
            self.assertEqual(doc['capabilities_resolved']['model_family'], 'qwen2.5-coder')
            self.assertIn('capabilities_warnings', doc)

    def test_ablation_snapshot_detects_change(self):
        vals = ablation.apply_ablation_baseline(KEY_DEFAULTS)
        vals['fix_max_retries'] = 2                    # わざと壊す
        h = HarnessConfig(vals, 'baseline_legacy').config_hash
        self.assertNotEqual(h, ABLATION_HASH_SNAPSHOT)  # スナップショット検知
        self.assertFalse(ablation.is_ablation_baseline(vals))


class TestAnalyzeAblationSanity(unittest.TestCase):
    """analyze_ablation.py の統計サニティ（手計算一致・Holm・擬似反復拒否）。"""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        from pathlib import Path as _P
        ap = _P(__file__).resolve().parents[3] / 'v5' / 'main_v2_output' / 'colab_paper_bench' / 'analyze_ablation.py'
        spec = importlib.util.spec_from_file_location('gate_analyze_ablation', ap)
        cls.aa = importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.aa)

    def test_mcnemar_hand_values(self):
        self.assertAlmostEqual(self.aa.mcnemar_exact(0, 6), 0.03125, places=6)
        self.assertAlmostEqual(self.aa.mcnemar_exact(0, 8), 0.0078125, places=6)
        self.assertAlmostEqual(self.aa.mcnemar_exact(1, 8), 0.0390625, places=6)

    def test_holm_boundary(self):
        adj = self.aa.holm([0.01, 0.04, 0.2])
        # 0.04*2=0.08 >= 0.05 → 非有意になる境界を確認
        self.assertGreaterEqual(adj[1], 0.05)
        self.assertLess(adj[0], 0.05)

    def test_duplicate_task_ids_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'dup.jsonl'
            p.write_text('{"task_id": "A"}\n{"task_id": "A"}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                self.aa.check_unique_task_ids(str(p))

    def test_clopper_pearson_bounds(self):
        lo, hi = self.aa.clopper_pearson(0, 6)
        self.assertEqual(lo, 0.0)
        self.assertLess(hi, 0.6)
        lo2, hi2 = self.aa.clopper_pearson(6, 6)
        self.assertEqual(hi2, 1.0)
        self.assertGreater(lo2, 0.5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
