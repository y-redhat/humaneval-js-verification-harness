# v3/next_modules/harness/test_harness_step2.py — Step 2 の単体テスト（すべてモック完結）
# 実行:  python v3/next_modules/harness/test_harness_step2.py
#        (または python -m unittest discover -s v3/next_modules -p 'test_*.py')
# 方針: 標準ライブラリのみ。torch / node / 実 Web 通信を起動しない。
#       書込は next_modules/out/ 配下の一時ディレクトリのみで、最後に必ず削除する。
#       既存 v3/*.py・diag/runner.js・v5/ は**読み取りのみ**。
from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent          # .../v3/next_modules/harness
NM = HERE.parent                                # .../v3/next_modules
V3 = NM.parent
for p in (str(NM), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import helper_resolver                           # noqa: E402
import web_rag                                   # noqa: E402
from harness import ConfigError, HarnessConfig   # noqa: E402
from harness import api as harness_api           # noqa: E402
from harness import cli as harness_cli           # noqa: E402
from harness import mcp_server as harness_mcp    # noqa: E402
from harness import telemetry as harness_telemetry  # noqa: E402
from harness.adapters import (                      # noqa: E402
    GenericAdapters,
    JsRunnerVerifier,
    LegacyJsSolverAdapter,
    MockAdapters,
    OpenAICompatAdapter,
    RealConnection,
    apply_output_parser,
)
from harness.config import (                       # noqa: E402
    ENDPOINT_KEYS,
    KEY_DEFAULTS,
    EndpointConfig,
    is_local_host,
)
from harness.core import HarnessCore, RunRequest, derive_seed  # noqa: E402
from harness.mechanisms import loops, sampling, voting  # noqa: E402
from harness.mechanisms.resolver import ToolResolver  # noqa: E402
from harness.ports import BudgetTracker, RunState, ToolResult, ToolSpec  # noqa: E402
from harness.tools import (                      # noqa: E402
    LEGACY_JS_TOOL,
    PROFILE_BLOCKED_CLASSES,
    RESERVED_TOOLS,
    ToolLeakBlocked,
    ToolRegistry,
)

DRAFT = NM / 'helper_alias_dict_v1.draft.json'
SCHEMA = NM / 'helper_alias_dict.schema.json'
CATALOG = V3 / 'catalog.json'

_TMP_DIRS = []


def tmp_dir() -> Path:
    out_root = NM / 'out'
    out_root.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix='step2_', dir=str(out_root)))
    _TMP_DIRS.append(d)
    return d


def tearDownModule() -> None:
    for d in _TMP_DIRS:
        shutil.rmtree(d, ignore_errors=True)


def load_resolver() -> helper_resolver.HelperAliasDict:
    return helper_resolver.HelperAliasDict.load(str(DRAFT), schema_path=str(SCHEMA),
                                                catalog_path=str(CATALOG))


def cfg_of(profile='baseline_legacy', overrides=None, env=None):
    return HarnessConfig.from_profile(profile, overrides or {},
                                      env={} if env is None else env)


# ==================================================================== helper_resolver
class TestHelperResolverLoad(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_resolver()

    def test_draft_loads(self):
        self.assertEqual(self.r.doc['status'], 'draft')
        self.assertEqual(self.r.doc['owner'], 'harness_design')

    def test_holdout_ssot_merged_15(self):
        # merge_ssot_holdout_at_load: UNKNOWN_HOLDOUT 12 + hold3 3 = 15 がすべて含まれる
        holdout = set(self.r.holdout_targets)
        self.assertTrue(set(helper_resolver.SSOT_HOLDOUT_15) <= holdout,
                        f'missing: {set(helper_resolver.SSOT_HOLDOUT_15) - holdout}')
        self.assertEqual(len(helper_resolver.UNKNOWN_HOLDOUT_12), 12)
        self.assertEqual(len(helper_resolver.SSOT_HOLDOUT_15), 15)

    def test_substring_keys_rejected(self):
        doc = json.loads(DRAFT.read_text(encoding='utf-8'))
        doc['substring_keys'] = ['name']
        bad = tmp_dir() / 'bad_substring.json'
        bad.write_text(json.dumps(doc), encoding='utf-8')
        with self.assertRaises(ConfigError):
            helper_resolver.HelperAliasDict.load(str(bad), schema_path=str(SCHEMA),
                                                 catalog_path=str(CATALOG))

    def test_additional_properties_rejected(self):
        doc = json.loads(DRAFT.read_text(encoding='utf-8'))
        doc['expected'] = '0'                       # 評価期待値の混入はスキーマで即拒否
        bad = tmp_dir() / 'bad_extra.json'
        bad.write_text(json.dumps(doc), encoding='utf-8')
        with self.assertRaises(ConfigError):
            helper_resolver.HelperAliasDict.load(str(bad), schema_path=str(SCHEMA),
                                                 catalog_path=str(CATALOG))

    def test_eval_hashes_count_mismatch(self):
        d = tmp_dir()
        (d / 'eh.json').write_text(json.dumps(['a' * 64, 'b' * 64]), encoding='utf-8')
        with self.assertRaises(ConfigError):
            helper_resolver.HelperAliasDict.load(str(DRAFT), schema_path=str(SCHEMA),
                                                 catalog_path=str(CATALOG),
                                                 eval_hashes_path=str(d / 'eh.json'))

    def test_eval_hashes_leak_string_rejected(self):
        doc = json.loads(DRAFT.read_text(encoding='utf-8'))
        doc['leak_policy']['eval_hashes_count'] = 1
        doc['generic_rules'][0]['notes'] = 'LEAKNOTE'   # 正解コード断片の混入を模擬
        d = tmp_dir()
        (d / 'leaky.json').write_text(json.dumps(doc), encoding='utf-8')
        leak_hash = hashlib.sha256(b'LEAKNOTE').hexdigest()
        (d / 'eh.json').write_text(json.dumps([leak_hash]), encoding='utf-8')
        with self.assertRaises(ConfigError):
            helper_resolver.HelperAliasDict.load(str(d / 'leaky.json'),
                                                 schema_path=str(SCHEMA),
                                                 catalog_path=str(CATALOG),
                                                 eval_hashes_path=str(d / 'eh.json'))

    def test_active_requires_full_sha256(self):
        doc = json.loads(DRAFT.read_text(encoding='utf-8'))
        doc['status'] = 'active'
        doc['leak_policy']['eval_hashes_count'] = 1
        d = tmp_dir()
        (d / 'act.json').write_text(json.dumps(doc), encoding='utf-8')
        (d / 'eh.json').write_text(json.dumps(['c' * 64]), encoding='utf-8')
        with self.assertRaises(ConfigError):           # fact_sheet_sha256=null は active 不可
            helper_resolver.HelperAliasDict.load(str(d / 'act.json'),
                                                 schema_path=str(SCHEMA),
                                                 catalog_path=str(CATALOG),
                                                 fact_sheet_path=str(DRAFT),
                                                 eval_hashes_path=str(d / 'eh.json'))

    def test_blocked_reason_by_profile(self):
        self.assertIsNotNone(self.r.blocked_reason('eval_nokb_strict', None))
        self.assertIsNotNone(self.r.blocked_reason('eval_nokb_cases', None))
        self.assertIsNotNone(self.r.blocked_reason('prod_hybrid', 'unknown_nokb_cases'))
        self.assertIsNone(self.r.blocked_reason('prod_hybrid', None))


class TestHelperResolverResolve(unittest.TestCase):
    """汎用規則の「すり抜け遮断」— 8 シンボルすべてが解決しないこと。"""

    @classmethod
    def setUpClass(cls):
        cls.r = load_resolver()

    def assert_blocked(self, raw: str, stages=('blocked_raw', 'blocked_transform',
                                               'allowlist_miss', 'no_rule')):
        res = self.r.resolve(raw)
        self.assertFalse(res.resolved, f'{raw} must not resolve (got {res})')
        self.assertIn(res.stage, stages, f'{raw}: unexpected stage {res.stage}')
        return res

    def test_hold3_six_raw_blocked(self):
        # hold3 系 6 件（sha256 / getQueryParam / toHex 追加分含む）= 生側で即遮断
        for raw in ('sha256Hex', 'getQueryParam', 'toHex', 'sha256', 'queryParam',
                    'bufferToHex'):
            res = self.assert_blocked(raw)
            self.assertEqual(res.stage, 'blocked_raw', raw)

    def test_ref3_four_raw_blocked(self):
        for raw in ('pickKeys', 'sortByLength', 'average', 'mean'):
            res = self.assert_blocked(raw)
            self.assertEqual(res.stage, 'blocked_raw', raw)

    def test_camel_escape_blocked_after_transform(self):
        # 生側ブロックに掛からない大小違いも、変換後 holdout 完全一致で遮断（すり抜け防止の要）
        res = self.assert_blocked('Sha256Hex')
        self.assertEqual(res.stage, 'blocked_transform')
        self.assertIn('sha256_hex', self.r.holdout_targets)
        res2 = self.assert_blocked('PickKeys')
        self.assertEqual(res2.stage, 'blocked_transform')

    def test_positive_resolve_longest_word(self):
        res = self.r.resolve('longestWord')
        self.assertTrue(res.resolved, res)
        self.assertEqual(res.target, 'longest_word')
        self.assertEqual(res.stage, 'ok')

    def test_allowlist_miss_unresolved(self):
        res = self.assert_blocked('nonexistentThing')
        self.assertEqual(res.stage, 'allowlist_miss')

    def test_chunk_array_prod_only_cannot_resolve(self):
        # chunk は catalog 169 に不在 → prod_only の canonical でも解決不可（active 化ゲート）
        res = self.r.resolve('chunk_array', scope='prod_only')
        self.assertFalse(res.resolved)
        self.assertEqual(res.stage, 'allowlist_miss')
        res2 = self.r.resolve('chunk_array', scope='eval_kb')   # scope 外 → canonical 不使用
        self.assertFalse(res2.resolved)

    def test_catalog_has_average_but_holdout_blocks(self):
        self.assertIn('average', self.r.catalog_ids)   # 実在しても holdout なら解決しない
        self.assertNotIn('chunk', self.r.catalog_ids)


# ==================================================================== tools (G2)
class TestToolRegistryG2(unittest.TestCase):
    def setUp(self):
        self.reg = ToolRegistry(env={})
        self.reg.attach_catalog({'longest_word': {}, 'split_words': {}})
        self.reg.attach_alias_resolver(load_resolver())
        self.reg.register_fn('case_lookup', 'retrieval', 'kb_cases',
                             lambda a, c: ToolResult(ok=True))
        self.reg.register_fn('pattern_search', 'retrieval', 'struct_patterns',
                             lambda a, c: ToolResult(ok=True))
        self.reg.register_fn('graph_lookup', 'retrieval', 'struct_graph',
                             lambda a, c: ToolResult(ok=True))
        self.reg.register_fn('web_fetch', 'retrieval', 'web_rag',
                             lambda a, c: ToolResult(ok=True))

    def test_unknown_leak_class_rejected(self):
        with self.assertRaises(ConfigError):
            self.reg.register(ToolSpec(name='x', kind='k', leak_class='nope',
                                       read_only=True, timeout_ms=1,
                                       invoke=lambda a, c: None))

    def test_strict_blocks_all_but_catalog(self):
        cfg = cfg_of('eval_nokb_strict')
        self.assertEqual(PROFILE_BLOCKED_CLASSES['eval_nokb_strict'],
                         frozenset(('struct_patterns', 'struct_graph', 'kb_cases',
                                    'alias_dict', 'web_rag')))
        # catalog_static は常時許可
        res = self.reg.invoke('catalog_lookup', {'query': 'longest'}, cfg=cfg)
        self.assertTrue(res.ok)
        for tool in ('helper_alias', 'web_fetch', 'case_lookup', 'pattern_search',
                     'graph_lookup'):
            with self.assertRaises(ToolLeakBlocked, msg=tool):
                self.reg.invoke(tool, {'raw_symbol': 'longestWord', 'url': 'u'}, cfg=cfg)
        self.assertEqual(len(self.reg.blocked_calls), 5)

    def test_catalog_lookup_full_hits_no_silent_cap(self):
        """切り捨て撤廃: `hits[:10]` を全量保持に（Section 2）。

        11 件以上一致しても全件を返し、`n_total` / `truncated=False` を明示する。
        """
        cfg = cfg_of('eval_nokb_strict')
        catalog = {f'longest_word_{i:02d}': {} for i in range(15)}
        catalog['split_words'] = {}
        self.reg.attach_catalog(catalog)
        res = self.reg.invoke('catalog_lookup', {'query': 'longest_word'}, cfg=cfg)
        self.assertTrue(res.ok)
        hits = res.data['hits']
        self.assertEqual(len(hits), 15)                      # 全件（旧: 10 件で打ち切り）
        self.assertEqual(res.data['n_total'], 15)
        self.assertFalse(res.data['truncated'])
        self.assertEqual(sorted(hits),
                         sorted(k for k in catalog if 'longest_word' in k))
        # 一致 0 件でも従来どおり空配列（追加キーあり）
        res2 = self.reg.invoke('catalog_lookup', {'query': 'zzz_no_match'}, cfg=cfg)
        self.assertEqual(res2.data['hits'], [])
        self.assertEqual(res2.data['n_total'], 0)

    def test_cases_blocks_three(self):
        cfg = cfg_of('eval_nokb_cases', {'use_patterns': True, 'use_prim_graph': True})
        # patterns / graph は任意（制御キー ON なら許可）
        self.assertTrue(self.reg.invoke('pattern_search', {}, cfg=cfg).ok)
        self.assertTrue(self.reg.invoke('graph_lookup', {}, cfg=cfg).ok)
        for tool in ('helper_alias', 'web_fetch', 'case_lookup'):
            with self.assertRaises(ToolLeakBlocked, msg=tool):
                self.reg.invoke(tool, {'raw_symbol': 'x', 'url': 'u'}, cfg=cfg)

    def test_control_key_blocks_when_flag_off(self):
        cfg = cfg_of('baseline_legacy')                 # use_kb=False
        with self.assertRaises(ToolLeakBlocked) as cm:
            self.reg.invoke('case_lookup', {}, cfg=cfg)
        self.assertIn('use_kb=False', str(cm.exception))

    def test_mcp_locked_env_blocks_all_but_catalog(self):
        cfg = cfg_of('prod_hybrid')                     # use_* すべて True
        reg = ToolRegistry(cfg=None, env={'mcp_locked_nokb': '1'})
        reg.attach_catalog({'a': {}})
        self.assertTrue(reg.invoke('catalog_lookup', {'query': 'a'}, cfg=cfg).ok)
        reg2 = ToolRegistry(env={'mcp_locked_nokb': '1'})
        reg2.register_fn('case_lookup', 'retrieval', 'kb_cases',
                         lambda a, c: None)
        with self.assertRaises(ToolLeakBlocked) as cm:
            reg2.invoke('case_lookup', {}, cfg=cfg)
        self.assertIn('mcp_locked_nokb', str(cm.exception))

    def test_tool_resolver_goes_through_registry(self):
        cfg = cfg_of('prod_hybrid', {'use_alias_dict': True})
        resolver = ToolResolver(self.reg)
        out = resolver.resolve_alias('longestWord', cfg)
        self.assertTrue(out.ok)
        self.assertEqual(out.data['target'], 'longest_word')
        # G2: cases プロファイルでは ToolLeakBlocked が出て直接解決しない
        cfg2 = cfg_of('eval_nokb_cases')
        with self.assertRaises(ToolLeakBlocked):
            resolver.resolve_alias('longestWord', cfg2)

    def test_available_list_respects_blocks(self):
        cfg = cfg_of('eval_nokb_strict')
        avail = self.reg.available(cfg=cfg, env={})
        self.assertEqual(avail, ['catalog_lookup'])


# ==================================================================== web_rag
class TestWebRag(unittest.TestCase):
    def _page(self, js_lines=3, extra=None):
        page = {'name': 'padStart', 'sig': 'str.padStart(len, pad)',
                'spec': 'Pads the current string with another string\nuntil the given length is reached.',
                'js_example': '\n'.join(f'line{i}' for i in range(js_lines)),
                'source_url': 'https://example.invalid/padStart',
                'fetched_at': '2026-12-27T00:00:00Z', 'verified': True}
        if extra:
            page.update(extra)
        return page

    def test_js_example_full_retention_with_warning_flag(self):
        """切り捨て撤廃: 15 行超でも**全行を保持**し、警告フラグだけ立てる（Section 2）。"""
        page = self._page(js_lines=40)
        entry = web_rag.compress_page(page)
        self.assertEqual(len(entry['js_example'].splitlines()), 40)     # 全量保持
        w = web_rag.page_warnings(page)
        self.assertEqual(w['js_example_lines'], 40)
        self.assertTrue(w['long_content'])                              # 長大は警告
        self.assertFalse(w['truncated'])                                # 切り捨てない
        e2, w2 = web_rag.compress_page_with_warnings(page)
        self.assertEqual(len(e2['js_example'].splitlines()), 40)
        self.assertTrue(w2['long_content'])
        self.assertEqual(web_rag.JS_EXAMPLE_MAX_LINES, 15)              # 閾値は維持（上限ではない）

    def test_spec_full_retention_and_extra_dropped(self):
        page = self._page(extra={'full_text': 'x' * 5000})
        page['spec'] = 'a\nb\nc\nd'
        entry = web_rag.compress_page(page)
        self.assertEqual(len(entry['spec'].splitlines()), 4)            # 全行保持（旧 [:2] 撤廃）
        self.assertNotIn('full_text', entry)                            # 余剰キーは破棄（7 キー契約）
        self.assertEqual(set(entry), set(web_rag.WEB_ENTRY_KEYS))
        w = web_rag.page_warnings(page)
        self.assertTrue(w['long_content'])
        self.assertFalse(w['truncated'])

    def test_cache_write_eval_hash_blocked_legacy_form(self):
        """全量保持へ変えても、**旧圧縮フォーム**の eval_hashes と一致すれば遮断する。

        eval_hashes（1,616 件）は旧 2行/15行フォームで計算されているため、
        全量保持に変えたことでリーク遮断が弱まらないことを確認する（ガード維持）。
        """
        d = tmp_dir()
        cache = str(d / 'web_cache.json')
        page = self._page(js_lines=40)
        entry = web_rag.compress_page(page)                             # 全量フォーム
        eh = {web_rag.entry_content_hash(web_rag.legacy_compress(page))}  # 旧フォームで計算
        with self.assertRaises(web_rag.WebCacheBlocked):
            web_rag.save_cache_entry(cache, entry, eh)
        self.assertFalse(Path(cache).exists())

    def test_missing_key_rejected(self):
        page = self._page()
        del page['sig']
        with self.assertRaises(ConfigError):
            web_rag.compress_page(page)

    def test_cache_write_eval_hash_blocked(self):
        d = tmp_dir()
        cache = str(d / 'web_cache.json')
        entry = web_rag.compress_page(self._page())
        eh = {web_rag.entry_content_hash(entry)}        # eval_hashes と一致 = 評価由来
        with self.assertRaises(web_rag.WebCacheBlocked):
            web_rag.save_cache_entry(cache, entry, eh)
        self.assertFalse(Path(cache).exists())          # 部分保存しない

    def test_cache_roundtrip_and_offline_fetch(self):
        d = tmp_dir()
        cache = str(d / 'web_cache.json')
        provider = web_rag.MockWebProvider(cache_path=cache)
        miss = provider.fetch('https://example.invalid/padStart')
        self.assertFalse(miss['ok'])                    # v1: 実通信しない
        self.assertEqual(miss['error'], 'not_cached')
        provider.store(self._page())
        hit = provider.fetch('https://example.invalid/padStart')
        self.assertTrue(hit['ok'])
        self.assertEqual(hit['entry']['name'], 'padStart')


# ==================================================================== sampling
class TestSampling(unittest.TestCase):
    def test_presets(self):
        self.assertEqual(sampling.stage_budget('legacy'), (30,))
        self.assertEqual(sampling.stage_budget('three_stage'), (11, 10, 9))
        self.assertEqual(sampling.stage_budget('five_stage'), (1, 5, 10, 5, 9))
        with self.assertRaises(ConfigError):
            sampling.stage_budget('free_form')

    def test_n_for_legacy_engine_parity(self):
        # engine.py:407 と同一: min(N_BY_MODE[mode], 30 - total)
        self.assertEqual(sampling.n_for('DEEP', schedule='legacy', total_consumed=0), 5)
        self.assertEqual(sampling.n_for('DEEP', schedule='legacy', total_consumed=28), 2)
        self.assertEqual(sampling.n_for('FAST', schedule='legacy', total_consumed=0), 1)
        self.assertEqual(sampling.n_for('PLAN', schedule='legacy', total_consumed=30), 0)

    def test_n_for_three_stage_quota(self):
        self.assertEqual(sampling.n_for('DEEP', schedule='three_stage', stage_idx=0,
                                        stage_consumed=10), 1)
        self.assertEqual(sampling.n_for('DEEP', schedule='three_stage', stage_idx=1,
                                        stage_consumed=0), 5)
        self.assertEqual(sampling.stage_quota('five_stage', 4), 9)
        self.assertEqual(sampling.stage_quota('five_stage', 5), 0)   # 段使い切り

    def test_temp_legacy_matches_engine(self):
        self.assertEqual(sampling.temp_for('PLAN', temp_policy='legacy'), 0.8)
        self.assertEqual(sampling.temp_for('DEEP', temp_policy='legacy'), 1.0)
        self.assertEqual(sampling.temp_for('FAST', temp_policy='legacy'), 0.0)

    def test_temp_staged_three_stage(self):
        t = lambda i: sampling.temp_for('PLAN', temp_policy='staged',
                                        budget_schedule='three_stage', stage_idx=i)
        self.assertEqual(t(0), 0.8)
        self.assertAlmostEqual(t(1), 0.9, places=6)
        self.assertAlmostEqual(t(2), 1.0, places=6)
        self.assertEqual(sampling.temp_for('FAST', temp_policy='staged',
                                           budget_schedule='three_stage', stage_idx=1), 0.0)

    def test_temp_staged_five_stage_absolute(self):
        self.assertEqual(sampling.temp_for('DEEP', temp_policy='staged',
                                           budget_schedule='five_stage', stage_idx=4), 0.9)

    def test_legacy_flat_with_staged_rejected(self):
        with self.assertRaises(ConfigError):
            sampling.temp_for('DEEP', temp_policy='staged', budget_schedule='legacy')


# ==================================================================== voting
def _res(ok, values=None, error=None, code='c', mean_lp=-1.0):
    r = {'ok': ok, 'code': code, 'mean_lp': mean_lp}
    if ok:
        r['values'] = values if values is not None else ['x']
    else:
        r['error'] = error or 'ERR:ValueError'
        if values is not None:
            r['values'] = values
    return r


class TestVoting(unittest.TestCase):
    def test_both_pass_same_val_never_under_by_value(self):
        # cluster_by_value=True で同値成功は同一クラスタへ統合 → both_pass_same_val は出ない
        results = [_res(True, [1]), _res(True, [1])]
        cfg = cfg_of('prod_hybrid')                     # cluster_by_value=True
        info = voting.decide(results, cfg)
        self.assertEqual(info['n_clusters'], 1)
        self.assertIsNone(info['tie'])
        self.assertNotEqual(info['why'], 'both_pass_same_val')
        self.assertEqual(info['why'], 'single_cluster_pass')
        self.assertIsNotNone(info['accepted'])

    def test_tie_label_one_pass_one_fail(self):
        top1 = ('OK', [_res(True)])
        top2 = ('ERR:ValueError', [_res(False)])
        self.assertEqual(voting.tie_label(top1, top2, False), 'one_pass_one_fail')

    def test_one_pass_one_fail_tie_gate(self):
        results = [_res(True), _res(False, error='ERR:SyntaxError')]
        # sizes 1-1 = 同点。tie_allow_verified=False → 採用しない
        cfg_off = cfg_of('baseline_legacy')             # tie_allow_verified=False 既定
        info = voting.decide(results, cfg_off)
        self.assertEqual(info['tie'], 'one_pass_one_fail')
        self.assertEqual(info['why'], 'one_pass_one_fail')
        self.assertIsNone(info['accepted'])
        # tie_allow_verified=True → 通過クラスタを採用
        cfg_on = cfg_of('baseline_legacy', {'tie_allow_verified': True})
        info2 = voting.decide(results, cfg_on)
        self.assertEqual(info2['tie'], 'one_pass_one_fail')
        self.assertIsNotNone(info2['accepted'])
        self.assertTrue(info2['accepted']['ok'])

    def test_both_pass_diff_val_never_accepted(self):
        results = [_res(True, [1]), _res(True, [1]), _res(True, [2]), _res(True, [2])]
        cfg = cfg_of('prod_hybrid')                     # cluster_by_value=True
        info = voting.decide(results, cfg)
        self.assertEqual(info['tie'], 'both_pass_diff_val')
        self.assertIsNone(info['accepted'])
        self.assertEqual(info['why'], 'both_pass_diff_val')

    def test_both_fail_label(self):
        results = [_res(False, error='ERR:A'), _res(False, error='ERR:B'),
                   _res(False, error='ERR:C'), _res(False, error='ERR:D')]
        # 2-2 同点・両方不通過
        info = voting.decide(results, cfg_of('baseline_legacy'))
        self.assertEqual(info['tie'], 'both_fail')
        self.assertEqual(info['why'], 'both_fail')
        self.assertIsNone(info['accepted'])

    def test_majority_but_unverified(self):
        results = [_res(False, error='ERR:X')] * 8 + [_res(False, error='ERR:Y')] * 2
        cfg = cfg_of('prod_hybrid')                     # accept_threshold=0.70
        info = voting.decide(results, cfg)
        self.assertEqual(info['why'], 'majority_but_unverified')
        self.assertIsNone(info['accepted'])

    def test_shortest_rep(self):
        members = [{'ok': True, 'code': 'x' * 50, 'mean_lp': -1.0},
                   {'ok': True, 'code': 'f(){}', 'mean_lp': -9.0}]
        rep = voting.representative(members, shortest_rep=True)
        self.assertEqual(rep['code'], 'f(){}')
        rep0 = voting.representative(members, shortest_rep=False)
        self.assertEqual(rep0['code'], 'x' * 50)

    def test_condorcet_note_present(self):
        info = voting.decide([_res(False)], cfg_of('baseline_legacy'))
        self.assertIn('Condorcet', info['condorcet_note'])


# ==================================================================== loops
class TestLoops(unittest.TestCase):
    def test_inject_retry_gate(self):
        cfg = cfg_of('baseline_legacy')                 # inject_first_lp_gate=-25.0
        self.assertTrue(loops.inject_retry_gate(cfg, -30.0))
        self.assertFalse(loops.inject_retry_gate(cfg, -20.0))
        cfg_off = cfg_of('baseline_legacy', {'inject_retry': False})
        self.assertFalse(loops.inject_retry_gate(cfg_off, -99.0))

    def test_helper_gen_default_off(self):
        cfg = cfg_of('baseline_legacy')
        tr = BudgetTracker()
        self.assertFalse(loops.helper_gen_allowed(cfg, tr, depth=0))
        cfg_on = cfg_of('baseline_legacy', {'helper_gen_loop': True})
        self.assertTrue(loops.helper_gen_allowed(cfg_on, tr, depth=0))
        self.assertFalse(loops.helper_gen_allowed(cfg_on, tr, depth=99))  # depth 上限

    def test_recurse_depth_guard(self):
        cfg = cfg_of('baseline_legacy')                 # depth_limit=2
        tr = BudgetTracker()
        self.assertEqual(loops.top_down_target(cfg, tr, 0), 'recurse')
        self.assertEqual(loops.top_down_target(cfg, tr, 1), 'recurse')
        self.assertEqual(loops.top_down_target(cfg, tr, 2), 'record')   # engine DEPTH_LIMIT=2

    def test_fix_loop_reads_tracker(self):
        cfg = cfg_of('baseline_legacy')                 # fix_max_retries=2
        tr = BudgetTracker(fix_max_retries=2)
        self.assertTrue(loops.fix_loop_allowed(cfg, tr))
        tr.fix_used = 2
        self.assertFalse(loops.fix_loop_allowed(cfg, tr))


# ==================================================================== adapters
class TestAdapters(unittest.TestCase):
    def test_d2_strip_gate_plan_noop(self):
        calls = []

        def strip_fn(text, task=None, fallback_to_fn=True):
            calls.append((task, fallback_to_fn))
            return text, False

        # stage3 × PLAN は config で禁止（LLD §2.4-3）→ stage4 で検証する
        cfg = cfg_of('baseline_legacy', {'task_format': 'PLAN', 'backend': 'stage4'})
        out, removed, used = RealConnection.strip('<PLAN>goal</PLAN>code', cfg, strip_fn)
        self.assertEqual(calls, [])                      # PLAN は思考が本体 = 触らない
        self.assertFalse(removed)

    def test_d2_strip_gate_gen_calls(self):
        calls = []

        def strip_fn(text, task=None, fallback_to_fn=True):
            calls.append((task, fallback_to_fn))
            return 'code', True

        cfg = cfg_of('prod_hybrid')                      # strip_tags=True, task GEN
        out, removed, used = RealConnection.strip('<RATIONALE>x</RATIONALE>code', cfg, strip_fn)
        self.assertEqual(calls, [('GEN', True)])         # fallback_to_fn=cfg を明示渡し
        self.assertTrue(removed)
        self.assertEqual(out, 'code')

    def test_strip_fn_absent_is_noop(self):
        cfg = cfg_of('prod_hybrid')
        out, removed, used = RealConnection.strip('text', cfg, None)
        self.assertEqual((out, removed, used), ('text', False, False))

    def test_runner_shim_explicit_in_verify_ctx(self):
        ad = MockAdapters()
        cfg = cfg_of('baseline_legacy')                  # runner_shim=True 既定
        st = RunState(state='EXEC_VERIFY', item_id='t',
                      candidates=({'code': 'c'},))
        results, verdict = ad.verify(st, cfg, BudgetTracker())
        self.assertTrue(ad.verify_ctxs[0]['runner_shim'])   # 明示渡し（env 非依存）
        self.assertIn('expects_strict', ad.verify_ctxs[0])
        cfg2 = cfg_of('baseline_legacy', {'runner_shim': False})
        ad.verify(st, cfg2, BudgetTracker())
        self.assertFalse(ad.verify_ctxs[1]['runner_shim'])

    def test_cap_fallback_env_contract(self):
        cfg = cfg_of('baseline_legacy')                  # cap_fallback=False
        env = RealConnection.planner_import_env(cfg)
        self.assertEqual(env, {'PLANNER_CAP_DICT': 'off'})   # import 前 env が正（実機訂正）

        class _TrueCfg:                                  # cap_fallback=True の防御側検査
            def get(self, k, d=None):
                return True if k == 'cap_fallback' else d

        with self.assertRaises(ConfigError):
            RealConnection.planner_import_env(_TrueCfg())

    def test_adapters_source_has_no_off_call(self):
        src = (HERE / 'adapters.py').read_text(encoding='utf-8')
        # 実行コードに load_cap_dict 呼び出しが無い（docstring での言及のみ許容 = ast で判定）
        tree = ast.parse(src)
        called = {n.func.attr for n in ast.walk(tree)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        self.assertNotIn('load_cap_dict', called)     # パス解釈で落ちる呼出禁止
        self.assertIn('PLANNER_CAP_DICT', src)        # import 前 env 契約を明記

    def test_gen_count_uses_sampling(self):
        ad = MockAdapters()
        cfg = cfg_of('baseline_legacy')
        tr = BudgetTracker(sample_limit=_UNBOUNDED_LIMIT)
        st = RunState(state='GEN', item_id='t')
        k = ad.gen_count(st, cfg, tr)
        self.assertEqual(k, 1)                           # gen_counts=[1] と n_for の小さい方
        self.assertLessEqual(k, sampling.n_for('DEEP', schedule='legacy',
                                               total_consumed=tr.samples_used))


_UNBOUNDED_LIMIT = 10 ** 9


# ==================================================================== telemetry
class TestTelemetry(unittest.TestCase):
    def _cfg(self, d: Path, **extra):
        ov = {'trace_out': str(d / 'trace.jsonl')}
        ov.update(extra)
        return cfg_of('baseline_legacy', ov)

    def test_row_fixed_schema_and_profile_stamp(self):
        d = tmp_dir()
        cfg = self._cfg(d, eval_set='unknown_nokb_cases')   # unknown 系で bucket を検証
        tel = harness_telemetry.Telemetry(cfg)
        outcome = {'item_id': 'uk_001', 'status': 'SOLVED',
                   'budget': {'samples_used': 2}, 'vote_info': {'support': 1.0,
                                                                'why': 'single_cluster_pass'},
                   'budget_exhausted_during_search': False}
        row = tel.row_from_outcome(outcome, seed=42, effective_seed=123)
        for k in harness_telemetry.TRACE_FIELDS:
            self.assertIn(k, row)
        self.assertEqual(row['profile'], 'baseline_legacy')     # ✅ 最終決裁 4
        self.assertEqual(row['config_hash'], cfg.config_hash)
        self.assertEqual(row['unknown_bucket'], 'main12')
        self.assertEqual(row['eval_set'], 'unknown_nokb_cases')
        self.assertTrue(row['ok'])

    def test_row_generation_meta_fields(self):
        """Section 1 観測: finish_reason / truncated / continued_rounds / n_ctx_budget_clipped。

        欠落時は None/0/False（捏造しない）。outcome にあればそのまま刻印する。
        """
        d = tmp_dir()
        cfg = self._cfg(d)
        tel = harness_telemetry.Telemetry(cfg)
        row = tel.row_from_outcome({'item_id': 'g1', 'status': 'SOLVED', 'budget': {}})
        self.assertIsNone(row['finish_reason'])
        self.assertFalse(row['truncated'])
        self.assertEqual(row['continued_rounds'], 0)
        self.assertFalse(row['n_ctx_budget_clipped'])
        row2 = tel.row_from_outcome({'item_id': 'g2', 'finish_reason': 'length',
                                     'truncated': True, 'continued_rounds': 2,
                                     'n_ctx_budget_clipped': True})
        self.assertEqual(row2['finish_reason'], 'length')
        self.assertTrue(row2['truncated'])
        self.assertEqual(row2['continued_rounds'], 2)
        self.assertTrue(row2['n_ctx_budget_clipped'])
        for k in ('finish_reason', 'truncated', 'continued_rounds', 'n_ctx_budget_clipped'):
            self.assertIn(k, harness_telemetry.TRACE_FIELDS)   # 固定スキーマに刻印

    def test_write_trace_jsonl(self):
        d = tmp_dir()
        cfg = self._cfg(d)
        tel = harness_telemetry.Telemetry(cfg)
        row = tel.row_from_outcome({'item_id': 'a', 'status': 'REJECT', 'budget': {}})
        path = tel.write_trace(row)
        self.assertTrue(Path(path).exists())
        lines = Path(path).read_text(encoding='utf-8').strip().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])['profile'], 'baseline_legacy')

    def test_sidecar_written_once(self):
        d = tmp_dir()
        cfg = self._cfg(d)
        tel = harness_telemetry.Telemetry(cfg)
        p1 = tel.write_sidecar()
        p2 = tel.write_sidecar()                          # 2 回目は書かない（Gate G3）
        self.assertIsNotNone(p1)
        self.assertIsNone(p2)
        doc = json.loads(Path(p1).read_text(encoding='utf-8'))
        self.assertEqual(doc['profile'], 'baseline_legacy')
        self.assertEqual(doc['config_hash'], cfg.config_hash)

    def test_feedback_split_assisted_vs_dump(self):
        d = tmp_dir()
        eh_path = d / 'eval_hashes.json'
        code_sha = hashlib.sha256(b'GOODCODE').hexdigest()
        eval_hash = hashlib.sha256(b'EXPECT').hexdigest()
        eh_path.write_text(json.dumps([eval_hash]), encoding='utf-8')
        cfg = cfg_of('baseline_legacy',
                     {'trace_out': str(d / 'trace.jsonl'),
                      'feedback_dump_path': str(d / 'feedback.jsonl'),
                      'eval_hashes_path': str(eh_path)})
        tel = harness_telemetry.Telemetry(cfg)
        base = {'ok': True, 'no_expects': False, 'code_sha': code_sha,
                'supervisor_intervened': False}
        # 介入あり → feedback_assisted.jsonl へ分離
        p_assist = tel.dump_feedback({**base, 'supervisor_intervened': True})
        self.assertTrue(p_assist.endswith(harness_telemetry.FEEDBACK_ASSISTED))
        # 介入なし → feedback_dump.jsonl
        p_dump = tel.dump_feedback(base)
        self.assertTrue(p_dump.endswith(harness_telemetry.FEEDBACK_DUMP))
        # eval_hashes 一致（評価由来）→ 両方とも書かない
        self.assertIsNone(tel.dump_feedback({**base, 'code_sha': eval_hash}))
        # no_expects → 書かない
        self.assertIsNone(tel.dump_feedback({**base, 'no_expects': True}))
        # 不通過 → 書かない
        self.assertIsNone(tel.dump_feedback({**base, 'ok': False}))
        self.assertTrue((d / harness_telemetry.FEEDBACK_ASSISTED).exists())
        self.assertTrue((d / harness_telemetry.FEEDBACK_DUMP).exists())
        self.assertFalse((d / 'feedback.jsonl').exists())   # 分離先以外は作られない

    def test_unknown_bucket(self):
        self.assertEqual(harness_telemetry.unknown_bucket_of('unknown_nokb_cases'), 'main12')
        self.assertEqual(harness_telemetry.unknown_bucket_of('unknown_nokb_cases',
                                                             ref3_symbols=('average',)),
                         'ref3')
        self.assertIsNone(harness_telemetry.unknown_bucket_of('comp_seen'))


# ==================================================================== api
class TestApi(unittest.TestCase):
    def test_run_smoke(self):
        cfg = cfg_of('baseline_legacy')
        ad = MockAdapters()
        eng = harness_api.HarnessEngine(cfg, adapters=ad)
        out = eng.run(RunRequest(item_id='t1', spec='make a function'))
        self.assertEqual(out.status, 'SOLVED')
        self.assertEqual(out.profile, 'baseline_legacy')
        self.assertEqual(len(ad.outcomes), 1)
        self.assertIn('INIT', out.states_visited)

    def test_reject_route(self):
        cfg = cfg_of('baseline_legacy')
        ad = MockAdapters(route='reject')
        out = harness_api.run(cfg, RunRequest(item_id='t2', spec='x'), adapters=ad)
        self.assertEqual(out.status, 'REJECT')
        self.assertEqual(out.states_visited, ('INIT', 'INPUT_NORM', 'ROUTE', 'RECORD'))

    def test_run_batch(self):
        cfg = cfg_of('baseline_legacy')
        outs = harness_api.run_batch(cfg, [RunRequest(item_id=f'b{i}', spec='s')
                                           for i in range(3)])
        self.assertEqual([o.status for o in outs], ['SOLVED'] * 3)

    def test_seed_list_deterministic(self):
        cfg = cfg_of('baseline_legacy')
        r1 = harness_api.run_seed_list(cfg, 'spec', seeds=(42, 123, 2026),
                                       adapters_factory=MockAdapters)
        r2 = harness_api.run_seed_list(cfg, 'spec', seeds=(42, 123, 2026),
                                       adapters_factory=MockAdapters)
        self.assertEqual(r1, r2)                          # 決定的（C-1-2）
        self.assertEqual(r1['n'], 3)
        self.assertEqual(r1['seeds'], [42, 123, 2026])
        self.assertEqual(r1['ok_mean'], 1.0)
        self.assertEqual(r1['ok_sd'], 0.0)

    def test_mean_sd(self):
        m, s = harness_api.mean_sd([1.0, 0.0])
        self.assertEqual(m, 0.5)
        self.assertAlmostEqual(s, 0.7071067, places=5)   # 標本 SD（n-1）
        self.assertEqual(harness_api.mean_sd([1.0]), (1.0, 0.0))


# ==================================================================== cli
class TestCli(unittest.TestCase):
    def test_parse_repl_line_separation(self):
        # `:` コマンドと `<TAG>` を分離して解釈する（共通パーサ）
        self.assertEqual(harness_cli.parse_repl_line(':set backend=stage4'),
                         ('cmd', 'set', 'backend=stage4'))
        self.assertEqual(harness_cli.parse_repl_line(':quit'), ('cmd', 'quit', ''))
        self.assertEqual(harness_cli.parse_repl_line('<GEN>function f(){}'),
                         ('tag', 'GEN', 'function f(){}'))
        self.assertEqual(harness_cli.parse_repl_line('just text'),
                         ('raw', None, 'just text'))

    def test_cli_overridden_keys_stamped(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = harness_cli.main(['--profile', 'baseline_legacy',
                                   '--override', 'backend=stage4',
                                   '--spec', 'write hello', '--json'], env={})
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out['overridden_keys'], ['backend'])   # 刻印
        self.assertEqual(out['profile'], 'baseline_legacy')
        self.assertEqual(len(out['config_hash']), 12)
        self.assertEqual(out['status'], 'SOLVED')

    def test_cli_seed_list_output(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = harness_cli.main(['--profile', 'baseline_legacy',
                                   '--seed-list', '42,123,2026',
                                   '--spec', 's', '--json'], env={})
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out['seeds'], [42, 123, 2026])
        self.assertIn('ok_mean', out)
        self.assertIn('ok_sd', out)

    def test_cli_config_error_exit_2(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = harness_cli.main(['--profile', 'baseline_legacy',
                                   '--override', 'no_such_key=1', '--spec', 'x'],
                                  env={})
        self.assertEqual(rc, 2)
        self.assertIn('ConfigError', buf.getvalue())

    def test_cli_no_shell(self):
        src = (HERE / 'cli.py').read_text(encoding='utf-8')
        self.assertNotIn('import subprocess', src)       # OS シェル完全遮断（LLD §5.4）
        self.assertNotIn('os.system(', src)

    def test_legacy_staged_rejected_via_cli(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = harness_cli.main(['--profile', 'baseline_legacy',
                                   '--override', 'temp_policy=staged',
                                   '--spec', 'x', '--json'], env={})
        self.assertEqual(rc, 2)                           # legacy×staged = ConfigError


# ==================================================================== mcp_server
class TestMcpServer(unittest.TestCase):
    def test_tools_list(self):
        # 新方針: 4 ツール + おまけ legacy_js_solve = 5 ツール
        srv = harness_mcp.McpServer(env={})
        resp = srv.handle({'id': 1, 'method': 'tools/list'})
        self.assertEqual(sorted(resp['result']['tools']),
                         sorted(['harness_run', 'harness_verify_js',
                                 'harness_lookup_tool', 'harness_status',
                                 'legacy_js_solve']))

    def test_mcp_locked_nokb_rejects_leak_override(self):
        srv = harness_mcp.McpServer(env={'mcp_locked_nokb': '1'})
        resp = srv.handle({'id': 2, 'method': 'tools/call',
                           'params': {'name': 'harness_run',
                                      'arguments': {'profile': 'prod_hybrid',
                                                    'spec': 'x',
                                                    'overrides': {'use_kb': True}}}})
        self.assertIn('error', resp)
        self.assertIn('mcp_locked_nokb', resp['error']['message'])
        self.assertIn('ConfigError', resp['error']['message'])

    def test_mcp_locked_allows_catalog_lookup(self):
        reg = ToolRegistry(env={'mcp_locked_nokb': '1'})
        reg.attach_catalog({'longest_word': {}})
        srv = harness_mcp.McpServer(env={'mcp_locked_nokb': '1'}, registry=reg)
        resp = srv.handle({'id': 3, 'method': 'tools/call',
                           'params': {'name': 'harness_lookup_tool',
                                      'arguments': {'name': 'catalog_lookup'}}})
        self.assertIn('result', resp)
        self.assertIn('catalog_lookup', resp['result']['available'])
        self.assertEqual(resp['result']['blocked'], False)

    def test_mcp_run_smoke(self):
        srv = harness_mcp.McpServer(env={})
        resp = srv.handle({'id': 4, 'method': 'tools/call',
                           'params': {'name': 'harness_run',
                                      'arguments': {'profile': 'baseline_legacy',
                                                    'spec': 'make fn'}}})
        self.assertIn('result', resp)
        self.assertEqual(resp['result']['status'], 'SOLVED')
        self.assertEqual(resp['result']['profile'], 'baseline_legacy')

    def test_verify_js_requires_injected_verifier(self):
        srv = harness_mcp.McpServer(env={})
        resp = srv.handle({'id': 5, 'method': 'tools/call',
                           'params': {'name': 'harness_verify_js',
                                      'arguments': {'code': 'function f(){}'}}})
        self.assertFalse(resp['result']['ok'])
        self.assertIn('not injected', resp['result']['error'])
        src = (HERE / 'mcp_server.py').read_text(encoding='utf-8')
        self.assertNotIn('import subprocess', src)       # 実プロセス起動なし（v1）
        self.assertNotIn('os.system', src)

    def test_parse_error_line(self):
        srv = harness_mcp.McpServer(env={})
        line = harness_mcp.handle_line('{not json', srv)
        self.assertEqual(json.loads(line)['error']['code'], -32700)


# ==================================================================== 新方針（Step 2 転換）
class TestEndpointConfig(unittest.TestCase):
    """EndpointConfig = 57 キーの**外側**・localhost ガード・api_key_env 名のみ。"""

    def test_endpoint_keys_outside_57(self):
        self.assertEqual(len(KEY_DEFAULTS), 57)              # 土台維持
        self.assertEqual(len(ENDPOINT_KEYS), 7)
        for k in ENDPOINT_KEYS:
            self.assertNotIn(k, KEY_DEFAULTS)                # config_hash 不変
        h1 = HarnessConfig.from_profile('baseline_legacy').config_hash
        self.assertEqual(len(h1), 12)                         # SHA-256 先頭12桁（不変）
        self.assertFalse(set(ENDPOINT_KEYS) & set(KEY_DEFAULTS))

    def test_remote_host_rejected_by_default(self):
        with self.assertRaises(ConfigError) as c:
            EndpointConfig(base_url='https://api.example.com/v1').validate()
        self.assertIn('allow_remote_api', str(c.exception))

    def test_remote_host_allowed_when_explicit(self):
        e = EndpointConfig(base_url='https://api.example.com/v1',
                           allow_remote_api=True).validate()
        self.assertTrue(e.allow_remote_api)

    def test_local_hosts_pass(self):
        for u in ('http://localhost:8080/v1', 'http://127.0.0.1:8080/v1',
                  'http://[::1]:8080/v1', 'http://127.5.5.5:1/v1'):
            e = EndpointConfig(base_url=u).validate()        # 例外なし
            self.assertTrue(e.allow_remote_api is False)
        self.assertTrue(is_local_host('localhost'))
        self.assertTrue(is_local_host('127.0.0.1'))
        self.assertTrue(is_local_host('::1'))
        self.assertFalse(is_local_host('example.com'))

    def test_api_key_env_must_be_name_not_value(self):
        EndpointConfig(api_key_env='MY_TOKEN').validate()    # 名前は OK
        with self.assertRaises(ConfigError) as c:
            EndpointConfig(api_key_env='sk-live-secret-123').validate()
        self.assertIn('ENVIRONMENT VARIABLE NAME', str(c.exception))

    def test_no_credentials_query_fragment_in_url(self):
        for u in ('http://user:pass@127.0.0.1/v1',
                  'http://127.0.0.1/v1?key=x',
                  'http://127.0.0.1/v1#frag'):
            with self.assertRaises(ConfigError):
                EndpointConfig(base_url=u).validate()

    def test_redacted_has_no_key_value(self):
        env = {'MY_TOKEN': 'sk-live-secret-123'}
        e = EndpointConfig(api_key_env='MY_TOKEN').validate()
        doc = e.redacted(env)
        self.assertTrue(doc['api_key_set'])
        self.assertNotIn('sk-live-secret-123', json.dumps(doc))
        self.assertEqual(doc['api_key_env'], 'MY_TOKEN')

    def test_unknown_endpoint_key_rejected(self):
        with self.assertRaises(ConfigError):
            EndpointConfig.from_mapping({'base_url': 'http://127.0.0.1:8080/v1',
                                         'no_such': 1})


class _RecordingTransport:
    """モック HTTP（実通信なし）。seed echo を返す／返さないを切り替え可能。"""

    def __init__(self, *, echo_seed: bool = False, content: str = 'function f(){}'):
        self.calls = []
        self.echo_seed = echo_seed
        self.content = content

    def __call__(self, url, payload, headers, timeout_s):
        self.calls.append({'url': url, 'payload': dict(payload),
                           'headers': dict(headers), 'timeout_s': timeout_s})
        doc = {'choices': [{'message': {'content': self.content}}],
               'usage': {'completion_tokens': 7}}
        if self.echo_seed and 'seed' in payload:
            doc['seed'] = payload['seed']      # サーバが echo を返す場合（稀）
        return doc


class TestOpenAICompatAdapter(unittest.TestCase):
    """新方針の主役: urllib のみ・直列 derive_seed・seed_echo 注記・キー非出力。"""

    def _ad(self, **kw):
        ep = kw.pop('endpoint', None) or EndpointConfig().validate()
        return OpenAICompatAdapter(ep, transport=kw.pop('transport',
                                                        _RecordingTransport()), **kw)

    def test_generate_uses_chat_completions_and_scrubs_key(self):
        env = {'MY_TOKEN': 'sk-live-secret-123'}
        tr = _RecordingTransport(content='```js\nfunction f(){}\n```')
        ad = OpenAICompatAdapter(EndpointConfig(api_key_env='MY_TOKEN').validate(),
                                 transport=tr, env=env, output_parser='markdown_code')
        out = ad.generate('PROMPT', rng_seed=42)
        self.assertEqual(tr.calls[0]['url'], 'http://127.0.0.1:8080/v1/chat/completions')
        self.assertEqual(tr.calls[0]['headers']['Authorization'],
                         'Bearer sk-live-secret-123')         # ヘッダには生値を使う
        self.assertEqual(out['code'], 'function f(){}')       # 出力側だけパース
        self.assertNotIn('sk-live-secret-123', json.dumps(ad.redacted()))
        self.assertNotIn('sk-live-secret-123',
                         json.dumps(ad.last_meta))            # メタにも生値なし

    def test_exception_message_is_scrubbed(self):
        env = {'MY_TOKEN': 'sk-live-secret-123'}

        def boom(url, payload, headers, timeout_s):
            raise RuntimeError(f'401 for key sk-live-secret-123 at {url}')

        ad = OpenAICompatAdapter(EndpointConfig(api_key_env='MY_TOKEN').validate(),
                                 transport=boom, env=env)
        with self.assertRaises(Exception) as c:
            ad.generate('x', rng_seed=1)
        self.assertNotIn('sk-live-secret-123', str(c.exception))
        self.assertIn('***', str(c.exception))

    def test_seeds_serial_and_ordered(self):
        tr = _RecordingTransport()
        ad = self._ad(transport=tr)
        outs = ad.generate_n('PROMPT', n=3, item_id='it', seed=42, stage_idx=1, depth=2)
        want = [derive_seed(42, 0, 'it', 1, i, 2) for i in range(3)]
        got = [c['payload']['seed'] for c in tr.calls]        # 直列 = 記録順が送信順
        self.assertEqual(got, want)                           # 並列・シャッフルなし
        self.assertEqual([o['rng_seed'] for o in outs], want)

    def test_seed_echo_false_is_annotation_not_assertion(self):
        ad = self._ad(transport=_RecordingTransport(echo_seed=False))
        out = ad.generate('x', rng_seed=42)
        self.assertFalse(out['seed_echo'])
        self.assertTrue(out['nondeterministic'])             # 「非対応」とは断定しない
        ad2 = self._ad(transport=_RecordingTransport(echo_seed=True))
        out2 = ad2.generate('x', rng_seed=42)
        self.assertTrue(out2['seed_echo'])
        self.assertFalse(out2['nondeterministic'])

    def test_logprobs_absent_is_none_not_zero(self):
        out = self._ad().generate('x', rng_seed=1)
        self.assertIsNone(out['first_lp'])
        self.assertIsNone(out['mean_lp'])

    def test_finish_reason_read_and_truncated_flag(self):
        """A7: `finish_reason` を読まなかった旧実装の撤廃（length 切れが観測可能に）。"""

        class LengthTransport(_RecordingTransport):
            def __call__(self, url, payload, headers, timeout_s):
                doc = super().__call__(url, payload, headers, timeout_s)
                doc['choices'][0]['finish_reason'] = 'length'
                doc['usage']['prompt_tokens'] = 11
                return doc

        ad = self._ad(transport=LengthTransport())
        out = ad.generate('x', rng_seed=1)
        self.assertEqual(out['finish_reason'], 'length')
        self.assertTrue(out['truncated'])                 # 切れが可視化される
        self.assertEqual(out['prompt_tokens'], 11)
        self.assertTrue(ad.last_meta['truncated'])
        self.assertEqual(ad.last_meta['finish_reason'], 'length')
        # 既定 transport（finish_reason 無し）→ None / False（捏造しない）
        out2 = self._ad().generate('x', rng_seed=1)
        self.assertIsNone(out2['finish_reason'])
        self.assertFalse(out2['truncated'])
        # 既存キーは不変（後方互換）
        for k in ('code', 'raw', 'rng_seed', 'first_lp', 'n_tokens',
                  'seed_echo', 'nondeterministic'):
            self.assertIn(k, out2)

    def test_code_fence_closed_flag(self):
        """code_fence_closed: 閉じ ``` 欠落でも本文は保持し、フラグのみ観測する。"""
        closed = self._ad(transport=_RecordingTransport(
            content='```js\nfunction f(){}\n```'))
        out = closed.generate('x', rng_seed=1)
        self.assertTrue(out['code_fence_closed'])
        self.assertIn('function f(){}', out['code'])          # 本体は保持
        unclosed = self._ad(transport=_RecordingTransport(
            content='```js\nfunction f(){}'))
        out2 = unclosed.generate('x', rng_seed=1)
        self.assertFalse(out2['code_fence_closed'])           # 欠落を記録（黙らない）
        self.assertIn('function f(){}', out2['code'])          # 本体は保持
        self.assertIn('code_fence_closed', closed.last_meta)   # メタにも刻印
        for k in ('code', 'raw', 'finish_reason', 'truncated', 'prompt_tokens'):
            self.assertIn(k, out)                              # 既存キーは不変

    def test_no_subprocess_or_network_libs(self):
        src = (HERE / 'adapters.py').read_text(encoding='utf-8')
        for bad in ('import subprocess', 'os.system(', 'import requests',
                    'import httpx', 'import torch', 'urllib.request.urlopen('):
            if bad == 'urllib.request.urlopen(':
                continue                       # 既定 transport のみが使う（下で分離確認）
            self.assertNotIn(bad, src)          # コメント中の語は除外できないため '('付きで判定
        # 実 HTTP は `urllib_transport` 1 箇所だけ（アダプタ本体は transport 注入）
        self.assertEqual(src.count('urlopen('), 1)


class TestOutputParserSeparation(unittest.TestCase):
    """output_parser は**生成出力側だけ**（入力 prompt / strip には流さない）。"""

    def test_parsers(self):
        self.assertEqual(apply_output_parser('```js\nA\n```', 'markdown_code'), 'A')
        self.assertEqual(apply_output_parser('<PLAN>p</PLAN>\nCODE', 'strip_thought'),
                         'CODE')
        self.assertEqual(apply_output_parser('  hi  \nnext', 'first_line'), 'hi')
        self.assertEqual(apply_output_parser('raw', 'none'), 'raw')
        with self.assertRaises(ConfigError):
            apply_output_parser('x', 'no_such_parser')

    def test_prompt_never_parsed(self):
        seen = []

        def gen(prompt, *, rng_seed, temperature):
            seen.append(prompt)
            return '```js\nCODE\n```'

        ad = GenericAdapters(generator=gen, output_parser='markdown_code')
        cfg = HarnessConfig.from_profile('baseline_legacy')
        ad.generate_one('<PLAN>think</PLAN>INPUT',
                        RunState(state='GEN', item_id='i1'), cfg, 42)
        self.assertEqual(seen, ['<PLAN>think</PLAN>INPUT'])    # 入力は無加工でそのまま

    def test_parser_not_called_from_core_post_strip(self):
        core_src = (HERE / 'core.py').read_text(encoding='utf-8')
        self.assertNotIn('apply_output_parser', core_src)     # POST_STRIP 入力に流さない
        self.assertNotIn('output_parser', core_src)


class TestGenericAndVerifier(unittest.TestCase):
    def test_generic_generate_one_without_generator_is_mock(self):
        ad = GenericAdapters()
        cfg = HarnessConfig.from_profile('baseline_legacy')
        row = ad.generate_one('x', RunState(state='GEN', item_id='i1'), cfg, 42)
        self.assertIn('code', row)
        self.assertEqual(ad.gen_seeds, [42])

    def test_verifier_not_injected_never_runs(self):
        v = JsRunnerVerifier()
        out = v.verify_one('f()', {})
        self.assertFalse(out['ok'])
        self.assertIn('not injected', out['error'])
        res, verdict = v([{'code': 'f()'}], [{'ok': True}])
        self.assertEqual(verdict, 'fail')                     # runner なし = 実行しない
        self.assertFalse(res[0]['ok'])

    def test_verifier_no_expects(self):
        v = JsRunnerVerifier()
        res, verdict = v([{'code': 'f()'}], [])
        self.assertEqual(verdict, 'no_expects')
        self.assertEqual(res, [])

    def test_verifier_injected_runner(self):
        def runner(code, tests):
            return {'ok': code == 'f()' and bool(tests)}
        v = JsRunnerVerifier(runner)
        res, verdict = v([{'code': 'f()'}], [{'t': 1}])
        self.assertEqual(verdict, 'pass')
        self.assertTrue(v.verify_one('f()', {'t': 1})['ok'])


class TestLegacyJsSolver(unittest.TestCase):
    """おまけ legacy_js_solve: 既定 OFF・非 JS スキップ・env 契約・MCP 遮断。"""

    def test_default_off(self):
        ad = LegacyJsSolverAdapter(solver=lambda *a, **k: {'ok': True}, env={})
        out = ad.solve('write a javascript function')
        self.assertFalse(out['ok'])
        self.assertIn('disabled', out['error'])

    def test_non_js_task_skipped(self):
        ad = LegacyJsSolverAdapter(solver=lambda *a, **k: {'ok': True},
                                   env={'LEGACY_JS_SOLVE': '1'})
        out = ad.solve('sort a list of integers', lang='python')
        self.assertTrue(out.get('skipped'))
        self.assertEqual(out['reason'], 'non_js_task')

    def test_solver_env_sets_cap_dict_off_before_import(self):
        ad = LegacyJsSolverAdapter(env={'LEGACY_JS_SOLVE': '1'})
        self.assertEqual(ad.solver_env()['PLANNER_CAP_DICT'], 'off')

    def test_mcp_locked_nokb_blocks(self):
        ad = LegacyJsSolverAdapter(solver=lambda *a, **k: {'ok': True},
                                   env={'LEGACY_JS_SOLVE': '1', 'mcp_locked_nokb': '1'})
        out = ad.solve('javascript f')
        self.assertFalse(out['ok'])
        self.assertIn('mcp_locked_nokb', out['error'])

    def test_registered_only_on_demand_and_mcp_call(self):
        srv = harness_mcp.McpServer(env={})                    # 既定 = 未登録
        resp = srv.handle({'id': 9, 'method': 'tools/call',
                           'params': {'name': LEGACY_JS_TOOL, 'arguments': {'spec': 'f'}}})
        self.assertFalse(resp['result']['ok'])
        self.assertIn('not registered', resp['result']['error'])

        reg = ToolRegistry(env={'LEGACY_JS_SOLVE': '1'})
        reg.attach_legacy_js_solver(solver=lambda spec, env=None, cfg=None:
                                    {'ok': True, 'code': 'f()'})
        srv2 = harness_mcp.McpServer(env={'LEGACY_JS_SOLVE': '1'}, registry=reg)
        resp2 = srv2.handle({'id': 10, 'method': 'tools/call',
                             'params': {'name': LEGACY_JS_TOOL,
                                        'arguments': {'spec': 'javascript f'}}})
        self.assertTrue(resp2['result']['ok'])

    def test_mcp_locked_env_blocks_registered_tool(self):
        reg = ToolRegistry(env={'LEGACY_JS_SOLVE': '1', 'mcp_locked_nokb': '1'})
        reg.attach_legacy_js_solver(solver=lambda spec, env=None, cfg=None: {'ok': True})
        srv = harness_mcp.McpServer(env={'LEGACY_JS_SOLVE': '1', 'mcp_locked_nokb': '1'},
                                    registry=reg)
        resp = srv.handle({'id': 11, 'method': 'tools/call',
                           'params': {'name': LEGACY_JS_TOOL,
                                      'arguments': {'spec': 'javascript f'}}})
        self.assertIn('error', resp)                            # ConfigError で遮断
        self.assertIn('mcp_locked_nokb', resp['error']['message'])

    def test_not_adapters_protocol_no_tool_calls_forcing(self):
        src = (HERE / 'adapters.py').read_text(encoding='utf-8')
        self.assertNotIn("'tool_calls'", src)                   # メインモデルへ強制しない
        self.assertNotIn('"tool_calls"', src)

    def test_reserved_synth_enum_raises_not_implemented(self):
        self.assertIn('synth_enum', RESERVED_TOOLS)
        reg = ToolRegistry(env={})
        reg.register_reserved('synth_enum')
        with self.assertRaises(ConfigError) as c:
            reg.invoke('synth_enum', {}, cfg=None, env={})
        self.assertIn('NotImplementedInV1', str(c.exception))
        with self.assertRaises(ConfigError):
            reg.register_reserved('not_reserved')


class TestCliEndpointFlags(unittest.TestCase):
    def test_backend_openai_compat_accepted(self):
        rc = harness_cli.main(['--profile', 'baseline_legacy',
                               '--backend', 'openai_compat',
                               '--base-url', 'http://127.0.0.1:8080/v1',
                               '--model', 'llama', '--spec', 'x', '--json'], env={})
        self.assertEqual(rc, 0)

    def test_remote_base_url_exits_2(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = harness_cli.main(['--profile', 'baseline_legacy',
                                   '--backend', 'openai_compat',
                                   '--base-url', 'https://api.example.com/v1',
                                   '--spec', 'x'], env={})
        self.assertEqual(rc, 2)
        self.assertIn('allow_remote_api', buf.getvalue())

    def test_raw_api_key_value_rejected(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = harness_cli.main(['--profile', 'baseline_legacy',
                                   '--api-key-env', 'sk-live-secret-123',
                                   '--spec', 'x'], env={})
        self.assertEqual(rc, 2)
        self.assertIn('ENVIRONMENT VARIABLE NAME', buf.getvalue())
        # 生値は「ENVIRONMENT VARIABLE NAME」という失敗理由として再掲されない
        # （`got 'sk-live-secret-123'` は env 名チェックの例示。API キーとして扱わない）
        self.assertNotIn('Authorization', buf.getvalue())
        self.assertNotIn('api_key_set', buf.getvalue())

    def test_endpoint_not_in_overridden_keys(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = harness_cli.main(['--profile', 'baseline_legacy',
                                   '--base-url', 'http://127.0.0.1:9/v1',
                                   '--spec', 'x', '--json'], env={})
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out['overridden_keys'], [])
        self.assertEqual(out['endpoint']['base_url'], 'http://127.0.0.1:9/v1')
        self.assertNotIn('api_key', json.dumps(out['endpoint'].get('api_key_set', '')))

    def test_probe_n_ctx_no_endpoint_no_io(self):
        # モック既定（endpoint=None）では一切通信しない
        self.assertIsNone(harness_cli.probe_n_ctx(None))
        self.assertEqual(harness_cli.MIN_N_CTX, 4096)

    def test_n_ctx_warn_only_by_default_fail_fast_opt_in(self):
        """n_ctx 起動時検査: 既定は警告のみで起動継続、--n-ctx-fail-fast で rc 2。"""
        orig = harness_cli.probe_n_ctx
        base = ['--profile', 'baseline_legacy', '--base-url', 'http://127.0.0.1:9/v1',
                '--spec', 'x', '--json']
        try:
            # n_ctx 不足（2048 < 4096）
            harness_cli.probe_n_ctx = lambda endpoint, timeout_s=2.0: 2048
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = harness_cli.main(base, env={})
            self.assertEqual(rc, 0)                            # 既定 = 警告のみで起動
            self.assertIn('WARN', err.getvalue())
            self.assertIn('n_ctx=2048', err.getvalue())
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc2 = harness_cli.main(base + ['--n-ctx-fail-fast'], env={})
            self.assertEqual(rc2, 2)                           # 明示時のみ即停止
            self.assertIn('ConfigError', buf.getvalue())
            # probe 失敗（None）も同じ扱い
            harness_cli.probe_n_ctx = lambda endpoint, timeout_s=2.0: None
            err3 = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err3):
                rc3 = harness_cli.main(base, env={})
            self.assertEqual(rc3, 0)
            self.assertIn('n_ctx=unknown', err3.getvalue())
            buf4 = io.StringIO()
            with contextlib.redirect_stdout(buf4):
                rc4 = harness_cli.main(base + ['--n-ctx-fail-fast'], env={})
            self.assertEqual(rc4, 2)
            self.assertIn('ConfigError', buf4.getvalue())
        finally:
            harness_cli.probe_n_ctx = orig


class TestTelemetryEndpointMeta(unittest.TestCase):
    def test_row_and_sidecar_carry_endpoint_meta_without_key(self):
        d = tmp_dir()
        cfg = HarnessConfig.from_profile('baseline_legacy',
                                         {'trace_out': str(d / 't.jsonl')})
        ep = EndpointConfig(api_key_env='MY_TOKEN').validate()
        tel = harness_telemetry.Telemetry(cfg, endpoint=ep)
        row = tel.row_from_outcome({'item_id': 'i1', 'seed_echo': False,
                                    'nondeterministic': True})
        self.assertEqual(row['endpoint'], 'http://127.0.0.1:8080/v1')
        self.assertEqual(row['api_key_env'], 'MY_TOKEN')
        self.assertFalse(row['allow_remote_api'])
        self.assertFalse(row['seed_echo'])
        self.assertTrue(row['nondeterministic'])
        tel.write_trace(row)
        sidecar = tel.write_sidecar()
        blob = Path(sidecar).read_text(encoding='utf-8')
        doc = json.loads(blob)
        self.assertEqual(doc['endpoint']['api_key_env'], 'MY_TOKEN')
        self.assertNotIn('sk-', blob)                           # 生値は絶対に出さない
        for f in ('endpoint', 'api_key_env', 'seed_echo', 'nondeterministic'):
            self.assertIn(f, harness_telemetry.TRACE_FIELDS)


# ==================================================================== greedy anchor (N>=2)
class TestGreedyAnchorSampling(unittest.TestCase):
    """greedy アンカー: slot0=T0.0 / slot1..=base_temp（既定 False は完全後方互換）。"""

    def test_default_all_base_temp(self):
        self.assertEqual(sampling.sample_temp_plan(5, 0.7), (0.7,) * 5)
        self.assertEqual(sampling.sample_temp_plan(1, 0.8), (0.8,))
        self.assertEqual(sampling.sample_temp_plan(0, 0.7), ())

    def test_greedy_anchor_plan_temps(self):
        self.assertEqual(sampling.sample_temp_plan(5, 0.7, greedy_anchor=True),
                         (0.0, 0.7, 0.7, 0.7, 0.7))
        self.assertEqual(sampling.sample_temp_plan(1, 0.8, greedy_anchor=True), (0.0,))

    def test_sample_plan_is_anchor(self):
        plan = sampling.sample_plan(5, 0.7, greedy_anchor=True)
        self.assertEqual([p['temperature'] for p in plan], [0.0, 0.7, 0.7, 0.7, 0.7])
        self.assertEqual([p['is_anchor'] for p in plan], [True, False, False, False, False])
        off = sampling.sample_plan(5, 0.7)
        self.assertEqual([p['temperature'] for p in off], [0.7] * 5)
        self.assertTrue(all(p['is_anchor'] is False for p in off))

    def test_temp_for_legacy_unchanged(self):
        self.assertEqual(sampling.temp_for('PLAN', temp_policy='legacy'), 0.8)
        self.assertEqual(sampling.temp_for('DEEP', temp_policy='legacy'), 1.0)
        self.assertEqual(sampling.temp_for('FAST', temp_policy='legacy'), 0.0)


class TestAnchorTiebreak(unittest.TestCase):
    """voting.decide(anchor_tiebreak=...): 同点時のみアンカー優先・多数決は不変。"""

    def _tie(self, anchor_a=True, anchor_b=False):
        a = [_res(True, [1], code='a1'), _res(True, [1], code='a2')]
        b = [_res(True, [2], code='b1'), _res(True, [2], code='b2')]
        for r in a:
            r['is_anchor'] = anchor_a
        for r in b:
            r['is_anchor'] = anchor_b
        return a + b

    def test_default_unchanged_both_pass_diff_val(self):
        cfg = cfg_of('prod_hybrid')                       # cluster_by_value=True
        info = voting.decide(self._tie(), cfg)
        self.assertEqual(info['tie'], 'both_pass_diff_val')
        self.assertIsNone(info['accepted'])
        self.assertFalse(info['anchor_tiebreak_used'])

    def test_anchor_tiebreak_one_side_anchor(self):
        cfg = cfg_of('prod_hybrid')
        info = voting.decide(self._tie(anchor_a=True, anchor_b=False),
                             cfg, anchor_tiebreak=True)
        self.assertTrue(info['anchor_tiebreak_used'])
        self.assertEqual(info['why'], 'anchor_tiebreak')
        self.assertIsNotNone(info['accepted'])
        self.assertEqual(info['accepted']['values'], [1])

    def test_anchor_tiebreak_no_anchor_stays_none(self):
        cfg = cfg_of('prod_hybrid')
        info = voting.decide(self._tie(anchor_a=False, anchor_b=False),
                             cfg, anchor_tiebreak=True)
        self.assertFalse(info['anchor_tiebreak_used'])
        self.assertIsNone(info['accepted'])
        self.assertEqual(info['why'], 'both_pass_diff_val')

    def test_anchor_tiebreak_both_anchor_stays_none(self):
        cfg = cfg_of('prod_hybrid')
        info = voting.decide(self._tie(anchor_a=True, anchor_b=True),
                             cfg, anchor_tiebreak=True)
        self.assertFalse(info['anchor_tiebreak_used'])
        self.assertIsNone(info['accepted'])

    def test_majority_wins_over_anchor(self):
        # 非アンカー側が厳密多数（2 票 vs 1 票）→ anchor_tiebreak=True でも多数側採用
        majority = [_res(True, [2], code='m1'), _res(True, [2], code='m2')]
        minority = [_res(True, [1], code='k1')]
        minority[0]['is_anchor'] = True
        results = majority + minority
        cfg = cfg_of('prod_hybrid')
        info = voting.decide(results, cfg, anchor_tiebreak=True)
        self.assertIsNotNone(info['accepted'])
        self.assertEqual(info['accepted']['values'], [2])
        self.assertFalse(info['anchor_tiebreak_used'])
        self.assertIsNone(info['tie'])

    def test_cluster_results_has_anchor(self):
        results = [_res(True, [1], code='a1'), _res(True, [2], code='b1')]
        results[0]['is_anchor'] = True
        buckets = voting.cluster_results(results, True)
        self.assertEqual(len(buckets), 2)
        self.assertTrue(any(buckets.has_anchor.values()))
        self.assertFalse(all(buckets.has_anchor.values()))
        self.assertEqual(voting.cluster_anchors(results, True), dict(buckets.has_anchor))

    def test_representative_prefers_anchor_on_exact_tie(self):
        members = [{'ok': True, 'code': 'abc', 'mean_lp': -1.0, 'is_anchor': False},
                   {'ok': True, 'code': 'abc', 'mean_lp': -1.0, 'is_anchor': True}]
        rep = voting.representative(members, True, prefer_anchor=True)
        self.assertTrue(rep['is_anchor'])
        rep_off = voting.representative(members, True)
        self.assertEqual(rep_off['code'], 'abc')        # 既定は従来と同一（コード同一）


class TestGenerateNGreedyAnchor(unittest.TestCase):
    """OpenAICompatAdapter.generate_n(greedy_anchor=True)：slot0 が T0.0、seed は直列。"""

    def _ad(self, tr):
        return OpenAICompatAdapter(EndpointConfig().validate(), transport=tr)

    def test_greedy_anchor_temperatures_and_seeds(self):
        tr = _RecordingTransport()
        ad = self._ad(tr)
        outs = ad.generate_n('PROMPT', n=5, item_id='it', seed=42, temperature=0.7,
                             greedy_anchor=True)
        temps = [c['payload']['temperature'] for c in tr.calls]
        self.assertEqual(temps, [0.0, 0.7, 0.7, 0.7, 0.7])
        self.assertEqual([o['is_anchor'] for o in outs], [True, False, False, False, False])
        want = [derive_seed(42, 0, 'it', 0, i, 0) for i in range(5)]
        self.assertEqual([c['payload']['seed'] for c in tr.calls], want)   # 直列・順序
        self.assertEqual([o['rng_seed'] for o in outs], want)

    def test_default_generate_n_all_base_temp(self):
        tr = _RecordingTransport()
        ad = self._ad(tr)
        outs = ad.generate_n('PROMPT', n=3, item_id='it', seed=42, temperature=0.7)
        self.assertEqual([c['payload']['temperature'] for c in tr.calls], [0.7, 0.7, 0.7])
        self.assertTrue(all(o['is_anchor'] is False for o in outs))

    def test_generic_adapters_passes_is_anchor_through(self):
        def gen(prompt, *, rng_seed=None, temperature=0.0):
            return {'code': 'function f(){}', 'is_anchor': True}
        ga = GenericAdapters(generator=gen)
        cfg = cfg_of('baseline_legacy')
        st = RunState(state='GEN', item_id='it')
        row0 = ga.generate_one('p', st, cfg, 1)
        self.assertIn('is_anchor', row0)
        self.assertTrue(row0['is_anchor'])
        row1 = ga.generate_one('p', st, cfg, 2)
        self.assertIn('is_anchor', row1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
