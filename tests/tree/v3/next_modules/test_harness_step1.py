# v3/next_modules/test_harness_step1.py — Step 1（config / ports / core）の単体テスト
# 実行:  python v3/next_modules/test_harness_step1.py
#        (または python -m unittest discover -s v3/next_modules -p 'test_*.py')
# 方針: 標準ライブラリのみ。torch / node を起動しない。書込は本ファイルと同じ
#       next_modules/ 配下（resolved_config サイドカー）のみで、後で必ず削除する。
#       既存 v3/*.py は**読み取りのみ**（engine.py はソース文字列照合に使う）。
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from harness import (                                  # noqa: E402
    BUDGET_PRESETS,
    ENUMS,
    EVAL_SETS,
    KEY_DEFAULTS,
    PHASE9_KEYS,
    PROFILES,
    ConfigError,
    HarnessConfig,
    normalize_eval_set,
    parse_override,
    validate_config,
)
from harness.core import (                             # noqa: E402
    CLUSTER_ERR_PREFIX,
    CLUSTER_OK,
    CLUSTER_VALUE_PREFIX,
    STATES,
    STATUS_VALUES,
    HarnessAbort,
    HarnessCore,
    RunRequest,
    cluster_key,
    derive_seed,
)
from harness.ports import (                            # noqa: E402
    BudgetExceeded,
    BudgetTracker,
    RunState,
    ToolResult,
    ToolSpec,
)


def cfg_of(profile='baseline_legacy', overrides=None, env=None, supervisor_injected=False):
    """テスト用: env は既定で {}（実環境の mcp_locked_nokb 等に依存しない）。"""
    return HarnessConfig.from_profile(
        profile, overrides, env={} if env is None else env,
        supervisor_injected=supervisor_injected)


# ==================================================================== モックアダプタ
class FakeAdapters:
    """Adapters プロトコルの完全モック（Step 1 はこれで全経路を完走させる）。"""

    def __init__(self, route='gen', gen_counts=(1,), dict_branch='gen', plan_branch='gen',
                 verify_seq=None, two_axis_seq=('record',), ref_target='vote',
                 sup_target=None, sup_intervened=False, sup_warns=(),
                 strip_out=None, route_exc=None):
        self.route_branch = route
        self.gen_counts = list(gen_counts) or [1]
        self.dict_branch = dict_branch
        self.plan_branch = plan_branch
        self.verify_seq = list(verify_seq) if verify_seq else [
            ([{'ok': True, 'values': ['x']}], 'pass')]
        self.two_axis_seq = list(two_axis_seq) or ['record']
        self.ref_target = ref_target
        self.sup_target = sup_target
        self.sup_intervened = sup_intervened
        self.sup_warns = list(sup_warns)
        self.strip_out = strip_out
        self.route_exc = route_exc
        self._gen_calls = 0
        self._verify_calls = 0
        self._two_calls = 0
        self.gen_seeds = []
        self.record_calls = []
        self.planner_calls = 0

    def normalize_input(self, spec, cfg):
        return spec.strip()

    def route(self, text, cfg):
        if self.route_exc is not None:
            raise self.route_exc
        return self.route_branch

    def dict_lookup(self, text, cfg, tools):
        return self.dict_branch

    def plan(self, text, cfg, tracker):
        self.planner_calls += 1
        return self.plan_branch

    def gen_count(self, state, cfg, tracker):
        k = self.gen_counts[min(self._gen_calls, len(self.gen_counts) - 1)]
        self._gen_calls += 1
        return k

    def generate_one(self, text, state, cfg, rng_seed):
        self.gen_seeds.append(rng_seed)
        return {'code': f'cand{len(self.gen_seeds)}', 'rng_seed': rng_seed}

    def strip(self, text, cfg):
        return self.strip_out if self.strip_out is not None else (text, True, True)

    def verify(self, state, cfg, tracker):
        results, verdict = self.verify_seq[min(self._verify_calls, len(self.verify_seq) - 1)]
        self._verify_calls += 1
        return list(results), verdict

    def ref_resolve(self, state, cfg, tracker):
        return self.ref_target

    def two_axis(self, state, cfg, vote_info):
        target = self.two_axis_seq[min(self._two_calls, len(self.two_axis_seq) - 1)]
        self._two_calls += 1
        return target

    def supervise(self, state, cfg, tracker):
        return self.sup_target, self.sup_intervened, list(self.sup_warns)

    def record(self, outcome, cfg):
        self.record_calls.append(outcome)


# ==================================================================== スキーマ・決裁
class TestSchemaAndRulings(unittest.TestCase):
    def test_key_counts(self):
        """57 キー（v1 50 ＋ Phase 9 7）・5 プロファイル・12 評価セット。"""
        self.assertEqual(len(KEY_DEFAULTS), 57)
        self.assertEqual(len(PHASE9_KEYS), 7)
        self.assertEqual(len(PROFILES), 5)
        self.assertEqual(set(PROFILES), {
            'baseline_legacy', 'eval_nokb_strict', 'eval_nokb_cases', 'eval_kb', 'prod_hybrid'})
        self.assertEqual(len(EVAL_SETS), 12)
        self.assertIn('exp', EVAL_SETS)                     # 決裁 4: exp を保持
        self.assertIn('legacy', ENUMS['budget_schedule'])   # A-5 α: 第3プリセット
        # 区分件数の内訳（LLD §2.1）
        v1_keys = set(KEY_DEFAULTS) - set(PHASE9_KEYS)
        self.assertEqual(len(v1_keys), 50)

    def test_ruled_defaults(self):
        """✅ 最終決裁の既定値（runner_shim=True / budget=legacy / seed=42 等）。"""
        c = cfg_of()
        self.assertTrue(c.runner_shim)                       # 決裁 3 (a)
        self.assertEqual(c.budget_schedule, 'legacy')        # 決裁 1 (A-5 α)
        self.assertEqual(c.temp_policy, 'legacy')
        self.assertFalse(c.cap_fallback)                     # 決裁 3: False = off のみ
        self.assertEqual(c.seed, 42)                         # C-1-2
        self.assertEqual(c.seed_offset, 0)
        self.assertEqual(c.seed_list, ())
        self.assertTrue(c.strip_fallback_to_fn)
        self.assertFalse(c.strip_tags)
        self.assertEqual(c.inject_first_lp_gate, -25.0)

    def test_runner_shim_env_independent(self):
        """runner_shim は env 非依存（決裁 (a)）: PLANNER_RUNNER_SHIM=0 でも既定 True。"""
        c = cfg_of(env={'PLANNER_RUNNER_SHIM': '0'})
        self.assertTrue(c.runner_shim)
        c2 = cfg_of(env={'PLANNER_RUNNER_SHIM': '1'})
        self.assertTrue(c2.runner_shim)

    def test_budget_presets(self):
        """A-5 α: 3 プリセットとも合計 30。legacy=フラット30・three=11+10+9・five=1+5+10+5+9。"""
        self.assertEqual(BUDGET_PRESETS['legacy'], (30,))
        self.assertEqual(BUDGET_PRESETS['three_stage'], (11, 10, 9))
        self.assertEqual(BUDGET_PRESETS['five_stage'], (1, 5, 10, 5, 9))
        for name, preset in BUDGET_PRESETS.items():
            self.assertEqual(sum(preset), 30, name)

    def test_legacy_times_staged_is_config_error(self):
        """決裁 1: budget_schedule=legacy × temp_policy=staged は矛盾指定 → ConfigError。"""
        with self.assertRaises(ConfigError):
            cfg_of(overrides={'temp_policy': 'staged'})          # 既定 budget=legacy
        # それ以外の組合せは許可
        cfg_of(overrides={'budget_schedule': 'three_stage', 'temp_policy': 'staged'})
        cfg_of(overrides={'budget_schedule': 'five_stage', 'temp_policy': 'staged'})
        cfg_of(overrides={'budget_schedule': 'legacy', 'temp_policy': 'legacy'})

    def test_cap_fallback_one_meaning(self):
        """決裁 3: cap_fallback 1 義固定。True(wrapper) = ConfigError("NotImplementedInV1")。"""
        with self.assertRaises(ConfigError) as cm:
            cfg_of(overrides={'cap_fallback': True})
        self.assertIn('NotImplementedInV1', str(cm.exception))
        self.assertIn('cap_fallback', str(cm.exception))
        c = cfg_of(overrides={'cap_fallback': False})
        self.assertFalse(c.cap_fallback)

    def test_phase9_rejection(self):
        """LLD §2.4-7: Phase 9 予約キーの非既定 = ConfigError("NotImplementedInV1")。"""
        cases = [
            {'distant_inject': True}, {'gate_near': -20.0}, {'gate_mid': -28.0},
            {'gate_far': -40.0}, {'prompt_seed_prefix': True},
            {'router_temp': 1.1}, {'ssot_dsc': True},
        ]
        self.assertEqual(len(cases), len(PHASE9_KEYS))
        for ov in cases:
            with self.assertRaises(ConfigError, msg=str(ov)) as cm:
                cfg_of(overrides=ov)
            self.assertIn('NotImplementedInV1', str(cm.exception), ov)
        # すべて既定なら通る
        c = cfg_of()
        for k in PHASE9_KEYS:
            self.assertEqual(getattr(c, k), KEY_DEFAULTS[k])

    def test_unknown_key_and_types_fail_fast(self):
        with self.assertRaises(ConfigError):
            cfg_of(overrides={'no_such_key': 1})
        with self.assertRaises(ConfigError):
            cfg_of(overrides={'seed': '42'})                    # 型違い
        with self.assertRaises(ConfigError):
            cfg_of(overrides={'budget_schedule': 'xyz'})        # enum 違反
        with self.assertRaises(ConfigError):
            cfg_of(profile='no_such_profile')

    def test_parse_override(self):
        self.assertEqual(parse_override('seed=7'), ('seed', 7))
        self.assertEqual(parse_override('runner_shim=false'), ('runner_shim', False))
        self.assertEqual(parse_override('seed_list=42,123,2026'), ('seed_list', (42, 123, 2026)))
        self.assertEqual(parse_override('accept_threshold=0.7'), ('accept_threshold', 0.7))
        self.assertEqual(parse_override('budget_schedule=five_stage'),
                         ('budget_schedule', 'five_stage'))
        self.assertEqual(parse_override('eval_set=none'), ('eval_set', None))
        for bad in ('seed', 'nokey=1', 'budget_schedule=xyz', 'runner_shim=maybe'):
            with self.assertRaises(ConfigError, msg=bad):
                parse_override(bad)


# ==================================================================== 評価セット・profile
class TestEvalSetAndProfile(unittest.TestCase):
    def test_alias_normalization(self):
        """LLD §2.4-1: unknown_nokb → unknown_nokb_cases（alias 元を記録）。"""
        self.assertEqual(normalize_eval_set('unknown_nokb'),
                         ('unknown_nokb_cases', 'unknown_nokb'))
        c = cfg_of(overrides={'eval_set': 'unknown_nokb'})
        self.assertEqual(c.eval_set, 'unknown_nokb_cases')
        self.assertEqual(c.eval_set_alias_from, 'unknown_nokb')

    def test_strict_is_profile_not_eval_set(self):
        """決裁 4: unknown_nokb_strict は eval_set の値でない → ConfigError で profile 案内。"""
        with self.assertRaises(ConfigError) as cm:
            normalize_eval_set('unknown_nokb_strict')
        self.assertIn('profile', str(cm.exception))
        with self.assertRaises(ConfigError):
            cfg_of(overrides={'eval_set': 'unknown_nokb_strict'})

    def test_unknown_eval_set_rejected(self):
        with self.assertRaises(ConfigError):
            normalize_eval_set('no_such_set')
        cfg_of(overrides={'eval_set': 'custom'})                # REPL 用は許可

    def test_combination_space_192(self):
        """決裁 4: 12 種 / 192 通り（2×2×5×12 − stage3×{PLAN,FIXR} 48）。"""
        self.assertEqual(len(EVAL_SETS), 12)
        self.assertEqual(2 * 2 * 5 * len(EVAL_SETS) - 48, 192)

    def test_profile_stamped_in_resolved(self):
        """決裁 4: resolved_config に profile を刻印（JSONL と同一値の土台）。"""
        for name in PROFILES:
            c = cfg_of(name)
            r = c.resolved_dict()
            self.assertEqual(r['profile'], name)
            self.assertEqual(r['config_hash'], c.config_hash)
            self.assertIn('overridden_keys', r)


# ==================================================================== G1 リーク遮断
class TestG1LeakBlocking(unittest.TestCase):
    def test_strict_blocks_everything(self):
        """① profile=eval_nokb_strict: 全遮断 + supervisor intervene 禁止。"""
        for k in ('use_kb', 'use_patterns', 'use_prim_graph', 'use_alias_dict', 'use_web'):
            with self.assertRaises(ConfigError, msg=k) as cm:
                cfg_of('eval_nokb_strict', {k: True})
            self.assertIn('G1', str(cm.exception))
        with self.assertRaises(ConfigError):
            cfg_of('eval_nokb_strict', {'supervisor_mode': 'intervene',
                                        'supervisor_adapter': 'pluggable'})
        cfg_of('eval_nokb_strict')                               # 既定は通る

    def test_cases_blocks_kb_alias_web_allows_patterns(self):
        """② profile=eval_nokb_cases: kb/alias/web/intervene 遮断・patterns/graph は任意。"""
        for k in ('use_kb', 'use_alias_dict', 'use_web'):
            with self.assertRaises(ConfigError, msg=k):
                cfg_of('eval_nokb_cases', {k: True})
        with self.assertRaises(ConfigError):
            cfg_of('eval_nokb_cases', {'supervisor_mode': 'intervene',
                                       'supervisor_adapter': 'pluggable'})
        cfg_of('eval_nokb_cases', {'use_patterns': True, 'use_prim_graph': True})

    def test_eval_kb_profile(self):
        """eval_kb: use_kb=ON 許可・use_web 遮断。"""
        c = cfg_of('eval_kb')
        self.assertTrue(c.use_kb)
        with self.assertRaises(ConfigError):
            cfg_of('eval_kb', {'use_web': True})
        cfg_of('eval_kb', {'use_patterns': True, 'use_prim_graph': True})

    def test_eval_set_layer(self):
        """③ eval_set 層: unknown_nokb_cases / unsupported は kb/alias/web/intervene 遮断。"""
        for es in ('unknown_nokb_cases', 'unsupported'):
            with self.assertRaises(ConfigError, msg=es):
                cfg_of('baseline_legacy', {'eval_set': es, 'use_kb': True})
        # alias 正規化後にも効く（unknown_nokb → cases に正規化してから遮断）
        with self.assertRaises(ConfigError):
            cfg_of('baseline_legacy', {'eval_set': 'unknown_nokb', 'use_alias_dict': True})
        # 対象外の eval_set は許可
        cfg_of('baseline_legacy', {'eval_set': 'comp_seen', 'use_kb': True})

    def test_mcp_locked_env_layer(self):
        """env mcp_locked_nokb=1: 有効化 override はすべて ConfigError。"""
        with self.assertRaises(ConfigError) as cm:
            cfg_of('baseline_legacy', {'use_kb': True}, env={'mcp_locked_nokb': '1'})
        self.assertIn('mcp_locked_nokb', str(cm.exception))
        cfg_of('prod_hybrid', env={'mcp_locked_nokb': '1'},               # 全 False の既定でも…
               overrides={'use_kb': False, 'use_patterns': False,
                          'use_prim_graph': False, 'use_alias_dict': False})
        cfg_of('baseline_legacy', env={'mcp_locked_nokb': '1'})            # 既定は全遮断で通る

    def test_eval_profiles_force_supervisor_off(self):
        for p in ('eval_nokb_strict', 'eval_nokb_cases', 'eval_kb'):
            with self.assertRaises(ConfigError, msg=p):
                cfg_of(p, {'supervisor_mode': 'audit_rules',
                           'supervisor_adapter': 'local_rules'})


# ==================================================================== fail-fast その他
class TestFailFastMisc(unittest.TestCase):
    def test_stage3_task_limit(self):
        with self.assertRaises(ConfigError):
            cfg_of('baseline_legacy', {'task_format': 'PLAN'})
        with self.assertRaises(ConfigError):
            cfg_of('baseline_legacy', {'task_format': 'FIXR'})
        cfg_of('baseline_legacy', {'task_format': 'GEN'})         # stage3 は GEN 可

    def test_stage4_strip_gate(self):
        """D2 タスクゲート: stage4 評価で strip=False は明示許可が必要。"""
        with self.assertRaises(ConfigError):
            cfg_of('baseline_legacy', {'backend': 'stage4', 'task_format': 'GEN',
                                       'strip_tags': False, 'eval_set': 'comp_seen'})
        cfg_of('baseline_legacy', {'backend': 'stage4', 'task_format': 'GEN',
                                   'strip_tags': False, 'eval_set': 'comp_seen',
                                   'allow_unstripped_stage4_eval': True})
        # アドホック（eval_set=None）は許可（警告のみ）
        c = cfg_of('baseline_legacy', {'backend': 'stage4', 'strip_tags': False})
        self.assertTrue(any('ad-hoc' in w for w in c.warnings))

    def test_supervisor_consistency(self):
        with self.assertRaises(ConfigError):                       # audit_rules → local_rules
            cfg_of('baseline_legacy', {'supervisor_mode': 'audit_rules',
                                       'supervisor_adapter': 'none'})
        with self.assertRaises(ConfigError):                       # intervene → pluggable + 注入
            cfg_of('baseline_legacy', {'supervisor_mode': 'intervene',
                                       'supervisor_adapter': 'pluggable'})
        with self.assertRaises(ConfigError):
            cfg_of('baseline_legacy', {'supervisor_mode': 'intervene',
                                       'supervisor_adapter': 'local_rules'})
        c = cfg_of('baseline_legacy',
                   {'supervisor_mode': 'intervene', 'supervisor_adapter': 'pluggable'},
                   supervisor_injected=True)
        self.assertEqual(c.supervisor_mode, 'intervene')
        cfg_of('prod_hybrid')                                      # audit_rules + local_rules

    def test_eval_hashes_required(self):
        readable = str(HERE / 'test_next_modules.py')
        with self.assertRaises(ConfigError):
            cfg_of('baseline_legacy', {'feedback_dump_path': 'out.jsonl'})
        with self.assertRaises(ConfigError):
            cfg_of('baseline_legacy', {'use_web': True})           # キャッシュ書込で必須
        cfg_of('baseline_legacy', {'feedback_dump_path': 'out.jsonl',
                                   'eval_hashes_path': readable})
        with self.assertRaises(ConfigError):                       # 読めないパス
            cfg_of('baseline_legacy', {'use_web': True,
                                       'eval_hashes_path': str(HERE / 'no_such_file.jsonl')})

    def test_contradictions(self):
        with self.assertRaises(ConfigError):                       # allow_web_on_missing
            cfg_of('baseline_legacy', {'allow_web_on_missing': True})
        with self.assertRaises(ConfigError):                       # accept_threshold 範囲
            cfg_of('baseline_legacy', {'accept_threshold': 0.4})
        with self.assertRaises(ConfigError):
            cfg_of('baseline_legacy', {'accept_threshold': 1.5})
        cfg_of('baseline_legacy', {'accept_threshold': 0.7})
        with self.assertRaises(ConfigError):                       # helper_gen 上限
            cfg_of('baseline_legacy', {'helper_gen_loop': True, 'helper_gen_max': 0})
        cfg_of('baseline_legacy', {'helper_gen_loop': True, 'helper_gen_max': 3})
        with self.assertRaises(ConfigError):                       # enforce_limits 超過
            cfg_of('baseline_legacy', {'enforce_limits': True, 'sample_limit': 20})
        cfg_of('baseline_legacy', {'enforce_limits': True, 'sample_limit': 30})

    def test_warnings_collected_not_silent(self):
        c = cfg_of('baseline_legacy', {'use_patterns': True})
        self.assertTrue(any('holdout' in w for w in c.warnings))
        c2 = cfg_of('baseline_legacy', {'sample_limit': 25})
        self.assertTrue(any('enforce_limits=False' in w for w in c2.warnings))
        # use_patterns は ConfigError にしない（LLD: 警告ログ）


# ==================================================================== config_hash
class TestConfigHash(unittest.TestCase):
    def test_determinism_and_sensitivity(self):
        a = cfg_of()
        b = cfg_of()
        self.assertEqual(a.config_hash, b.config_hash)
        self.assertEqual(len(a.config_hash), 12)
        self.assertNotEqual(a.config_hash, cfg_of(overrides={'seed': 43}).config_hash)
        # profile はハッシュ対象（遮断強度に効く）— 57 キー同一でも別ハッシュ
        base = HarnessConfig.from_values({}, profile='baseline_legacy', env={})
        kb = HarnessConfig.from_values({}, profile='eval_kb', env={})
        self.assertEqual(base.as_dict(), kb.as_dict())
        self.assertNotEqual(base.config_hash, kb.config_hash)
        # override 経路はハッシュに影響しない（実効設定のみ）
        via_ov = cfg_of(overrides={'seed': 42})                    # 既定と同じ値を明示指定
        self.assertEqual(a.config_hash, via_ov.config_hash)

    def test_sidecar_json_written_inside_next_modules(self):
        path = HERE / '_test_resolved_config.json'
        try:
            c = cfg_of('prod_hybrid', overrides={'seed': 7})
            c.write_resolved_config(str(path))
            data = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(data['profile'], 'prod_hybrid')
            self.assertEqual(data['config_hash'], c.config_hash)
            self.assertEqual(data['seed'], 7)
            for k in KEY_DEFAULTS:
                self.assertIn(k, data)
            self.assertEqual(len(KEY_DEFAULTS), 57)
        finally:
            if path.exists():
                path.unlink()

    def test_validate_config_direct(self):
        values = dict(KEY_DEFAULTS)
        norm, warns, alias = validate_config(values, profile='baseline_legacy', env={})
        self.assertEqual(len(norm), 57)
        self.assertEqual(alias, None)
        self.assertIsInstance(warns, list)


# ==================================================================== クラスタキー（A-6）
def _ref_engine_key(res, cluster_by_value):
    """engine.py:74-79 の判定順をそのまま写した参照実装（齟齬検出用）。"""
    if res.get('ok'):
        if not cluster_by_value:
            return 'OK'
        return 'V:' + hashlib.md5(json.dumps(res.get('values')).encode()).hexdigest()[:10]
    if res.get('values'):
        return 'V:' + hashlib.md5(json.dumps(res['values']).encode()).hexdigest()[:10]
    return 'ERR:' + (res.get('error') or '')


class TestClusterKeys(unittest.TestCase):
    def test_constants(self):
        """決裁 2 (A-6): 失敗側キー名を定数化。LLD §5.2 ↔ engine 実装の齟齬なし。"""
        self.assertEqual(CLUSTER_OK, 'OK')
        self.assertEqual(CLUSTER_VALUE_PREFIX, 'V:')
        self.assertEqual(CLUSTER_ERR_PREFIX, 'ERR:')

    def test_engine_source_literals(self):
        """既存 engine.py の実装文字列と定数・順序が一致すること（無編集・読み取りのみ）。"""
        src = (V3 / 'engine.py').read_text(encoding='utf-8', errors='replace')
        self.assertIn("key = 'OK'", src)
        self.assertIn("key = 'ERR:' + (r.get('error') or '')", src)
        self.assertIn("key = 'V:' + hashlib.md5(json.dumps(r['values']).encode()).hexdigest()[:10]",
                      src)
        self.assertIn("kv[0] == 'OK'", src)                       # OK クラスタ優先（engine.py:93）

    def test_cluster_key_matches_engine(self):
        cases = [
            {'ok': True, 'values': [1, 2]},
            {'ok': True, 'values': None},
            {'ok': False, 'values': ['a', 'b']},
            {'ok': False, 'values': []},                          # 空は falsy → ERR 側
            {'ok': False, 'error': 'TypeError: x is not defined'},
            {'ok': False, 'error': ''},
            {'ok': False},
        ]
        for res in cases:
            for flag in (False, True):
                self.assertEqual(cluster_key(res, flag), _ref_engine_key(res, flag),
                                 f'{res} by_value={flag}')

    def test_a6_success_split_only_when_flag_true(self):
        """A-6: False = 成功 OK 一括（既存互換）/ True = 成功も値分離。失敗側は不変。"""
        r1 = {'ok': True, 'values': ['a']}
        r2 = {'ok': True, 'values': ['b']}
        self.assertEqual(cluster_key(r1, False), cluster_key(r2, False))      # 'OK' 一括
        self.assertNotEqual(cluster_key(r1, True), cluster_key(r2, True))     # 値で分離
        self.assertTrue(cluster_key(r1, True).startswith('V:'))
        f1 = {'ok': False, 'values': ['a']}
        f2 = {'ok': False, 'error': 'boom'}
        for flag in (False, True):                                            # 失敗側は 2 フラグ共通
            self.assertTrue(cluster_key(f1, flag).startswith('V:'))
            self.assertEqual(cluster_key(f2, flag), 'ERR:boom')


# ==================================================================== ports
class TestPorts(unittest.TestCase):
    def test_budget_tracker_pre_consumption_check(self):
        t = BudgetTracker(sample_limit=3)
        t.consume_samples(3)                                  # 上限ちょうどは可
        with self.assertRaises(BudgetExceeded) as cm:
            t.consume_samples(1)                              # 超過は送出（消費前検査）
        self.assertEqual(cm.exception.limit_name, 'samples_used')
        self.assertEqual(cm.exception.limit, 3)
        self.assertEqual(t.samples_used, 3)
        self.assertEqual(set(t.snapshot()), {
            'samples_used', 'depth_max', 'fix_used', 'helper_gen_used', 'supervisor_calls'})

    def test_budget_tracker_other_limits(self):
        t = BudgetTracker(fix_max_retries=0)
        with self.assertRaises(BudgetExceeded):
            t.consume_fix()
        t2 = BudgetTracker(helper_gen_max=0)
        with self.assertRaises(BudgetExceeded):
            t2.consume_helper()
        t3 = BudgetTracker(supervisor_max_calls=1)
        t3.consume_supervisor()
        with self.assertRaises(BudgetExceeded):
            t3.consume_supervisor()

    def test_budget_exceeded_is_not_swallowed(self):
        """アダプタは BudgetExceeded を握りつぶさない（例外は Exception 系として素通し）。"""
        self.assertTrue(issubclass(BudgetExceeded, Exception))
        t = BudgetTracker(sample_limit=0)
        with self.assertRaises(BudgetExceeded):
            t.consume_samples(1)

    def test_runstate_frozen_to(self):
        st = RunState(state='INIT', item_id='q1')
        st2 = st.to('ROUTE', depth=1)
        self.assertEqual(st2.state, 'ROUTE')
        self.assertEqual(st2.depth, 1)
        self.assertEqual(st.state, 'INIT')                     # 元は不変（frozen）
        with self.assertRaises(Exception):
            st.state = 'ROUTE'

    def test_tool_spec_fields(self):
        spec = ToolSpec(name='catalog', kind='readonly', leak_class='catalog_static',
                        read_only=True, timeout_ms=1000,
                        invoke=lambda args, ctx: ToolResult(ok=True, data=args))
        res = spec.invoke({'q': 1}, {})
        self.assertTrue(res.ok)
        self.assertEqual(res.data, {'q': 1})


# ==================================================================== 状態機械・予算境界
class TestStateMachine(unittest.TestCase):
    def test_states_and_status_enums(self):
        self.assertEqual(STATES, (
            'INIT', 'INPUT_NORM', 'ROUTE', 'DICT_LOOKUP', 'PLAN', 'GEN', 'POST_STRIP',
            'EXEC_VERIFY', 'REF_RESOLVE', 'FIX_LOOP', 'VOTE', 'TWO_AXIS_CHECK',
            'TOP_DOWN_RECURSE', 'SUPERVISE', 'RECORD'))
        self.assertEqual(len(STATES), 15)
        self.assertEqual(STATUS_VALUES, (
            'SOLVED', 'REJECT', 'UNSOLVED', 'BUDGET_EXHAUSTED', 'UNVERIFIED', 'ABORT'))

    def test_happy_path_solved(self):
        cfg = cfg_of('prod_hybrid')                             # stage4 + strip ON
        ad = FakeAdapters()
        out = HarnessCore(cfg, ad).run(RunRequest(item_id='q1', spec='  do it  '))
        self.assertEqual(out.status, 'SOLVED')
        self.assertEqual(out.states_visited, (
            'INIT', 'INPUT_NORM', 'ROUTE', 'GEN', 'POST_STRIP', 'EXEC_VERIFY',
            'VOTE', 'TWO_AXIS_CHECK', 'RECORD'))
        self.assertFalse(out.budget_exhausted_during_search)
        self.assertEqual(out.profile, 'prod_hybrid')            # 決裁 4: profile 刻印
        self.assertEqual(out.config_hash, cfg.config_hash)
        self.assertEqual(out.vote_info['why'], 'verified_pass')
        self.assertEqual(len(ad.record_calls), 1)               # record は 1 回だけ
        self.assertEqual(out.budget['samples_used'], 1)

    def test_reject_path(self):
        cfg = cfg_of()
        ad = FakeAdapters(route='reject')
        out = HarnessCore(cfg, ad).run(RunRequest(item_id='q2', spec='impossible'))
        self.assertEqual(out.status, 'REJECT')
        self.assertEqual(out.states_visited,
                         ('INIT', 'INPUT_NORM', 'ROUTE', 'RECORD'))
        self.assertEqual(ad.record_calls[0]['status'], 'REJECT')

    def test_dict_lookup_plan_path(self):
        cfg = cfg_of()
        ad = FakeAdapters(route='dict', dict_branch='plan', plan_branch='gen')
        out = HarnessCore(cfg, ad).run(RunRequest(item_id='q3', spec='lookup me'))
        self.assertEqual(out.status, 'SOLVED')
        for s in ('DICT_LOOKUP', 'PLAN', 'GEN', 'EXEC_VERIFY', 'VOTE'):
            self.assertIn(s, out.states_visited)
        self.assertEqual(ad.planner_calls, 1)

    def test_budget_exhausted_to_vote_boundary(self):
        """BudgetExceeded → 即 VOTE。通過クラスタ無し = BUDGET_EXHAUSTED（データ残す）。

        LLD §2.4-7: enforce_limits=True は sample_limit >= プリセット合計(30) が必須
        → sample_limit=30 のまま 28+5 で超過させる。
        """
        cfg = cfg_of(overrides={'enforce_limits': True, 'sample_limit': 30,
                                'fix_max_retries': 2})
        ad = FakeAdapters(gen_counts=(28, 5),
                          verify_seq=[([{'ok': False, 'values': ['a']}], 'fail')])
        out = HarnessCore(cfg, ad).run(RunRequest(item_id='q4', spec='hard'))
        self.assertEqual(out.status, 'BUDGET_EXHAUSTED')
        self.assertTrue(out.budget_exhausted_during_search)
        self.assertIn('VOTE', out.states_visited)
        self.assertEqual(out.states_visited[-1], 'RECORD')
        # VOTE 直後に RECORD（枯渇後の再検索なし）
        vi = out.states_visited.index('VOTE')
        self.assertEqual(out.states_visited[vi + 1], 'RECORD')
        self.assertEqual(out.budget['samples_used'], 28)     # 5 件目は消費前に超過

    def test_budget_exhausted_with_pass_cluster_is_solved(self):
        """通過クラスタあり → SOLVED ＋ budget_exhausted_during_search=True（LLD §3）。"""
        cfg = cfg_of(overrides={'fix_max_retries': 0, 'accept_threshold': 0.70})
        ad = FakeAdapters(verify_seq=[([{'ok': True, 'values': ['x']}], 'fail')])
        out = HarnessCore(cfg, ad).run(RunRequest(item_id='q5', spec='tricky'))
        self.assertEqual(out.status, 'SOLVED')
        self.assertTrue(out.budget_exhausted_during_search)
        self.assertIn('FIX_LOOP', out.states_visited)           # fix 予算 0 → ここで超過
        self.assertIn('VOTE', out.states_visited)
        self.assertEqual(out.budget['fix_used'], 0)
        self.assertEqual(out.vote_info['why'], 'verified_pass')

    def test_unverified_and_abort(self):
        ad = FakeAdapters(verify_seq=[([], 'no_expects')])
        out = HarnessCore(cfg_of(), ad).run(RunRequest(item_id='q6', spec='no tests'))
        self.assertEqual(out.status, 'UNVERIFIED')

        ad2 = FakeAdapters(route_exc=HarnessAbort('user interrupt'))
        out2 = HarnessCore(cfg_of(), ad2).run(RunRequest(item_id='q7', spec='abort'))
        self.assertEqual(out2.status, 'ABORT')
        self.assertEqual(out2.states_visited, ('INIT', 'INPUT_NORM', 'ROUTE', 'RECORD'))

    def test_two_axis_recurse_path(self):
        cfg = cfg_of()
        ad = FakeAdapters(verify_seq=[([], 'no_expects'),
                                      ([{'ok': True, 'values': ['y']}], 'pass')],
                          two_axis_seq=('recurse', 'record'))
        out = HarnessCore(cfg, ad).run(RunRequest(item_id='q8', spec='split task'))
        self.assertEqual(out.status, 'SOLVED')
        self.assertIn('TOP_DOWN_RECURSE', out.states_visited)
        self.assertGreaterEqual(out.states_visited.count('GEN'), 2)
        self.assertEqual(out.states_visited[-1], 'RECORD')

    def test_supervise_path(self):
        cfg = cfg_of(overrides={'supervisor_mode': 'audit_rules',
                                'supervisor_adapter': 'local_rules'})
        ad = FakeAdapters(verify_seq=[([], 'no_expects')],
                          two_axis_seq=('supervise',),
                          sup_intervened=True, sup_warns=['suspicious pattern'])
        out = HarnessCore(cfg, ad).run(RunRequest(item_id='q9', spec='audit me'))
        self.assertIn('SUPERVISE', out.states_visited)
        self.assertTrue(out.supervisor_intervened)
        self.assertIn('suspicious pattern', out.warnings)
        self.assertEqual(out.status, 'UNVERIFIED')

    def test_derive_seed_determinism(self):
        """LLD §5.1: SHA-256 導出（hash() 不使用）・同一入力は同一・sample で分岐。"""
        s1 = derive_seed(42, 0, 'q1', 0, 0, 0)
        s2 = derive_seed(42, 0, 'q1', 0, 0, 0)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, derive_seed(42, 0, 'q1', 0, 1, 0))
        self.assertNotEqual(s1, derive_seed(42, 0, 'q2', 0, 0, 0))
        payload = '42|q1|0|0|0'
        expect = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], 'big')
        self.assertEqual(s1, expect)

    def test_generate_seeds_reproducible(self):
        cfg = cfg_of(overrides={'seed': 42})
        ad1 = FakeAdapters(gen_counts=(3,))
        ad2 = FakeAdapters(gen_counts=(3,))
        HarnessCore(cfg, ad1).run(RunRequest(item_id='qA', spec='x'))
        HarnessCore(cfg, ad2).run(RunRequest(item_id='qA', spec='x'))
        self.assertEqual(ad1.gen_seeds, ad2.gen_seeds)
        self.assertEqual(len(ad1.gen_seeds), 3)
        # seed_offset は effective_seed に効く
        ad3 = FakeAdapters(gen_counts=(3,))
        HarnessCore(cfg_of(overrides={'seed_offset': 1}), ad3).run(
            RunRequest(item_id='qA', spec='x'))
        self.assertNotEqual(ad1.gen_seeds, ad3.gen_seeds)


if __name__ == '__main__':
    unittest.main(verbosity=2)
