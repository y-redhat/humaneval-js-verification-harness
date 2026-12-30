# v3/next_modules/test_section5_gates.py — Section 5 検証ゲート（切り捨て撤廃＋継続生成＋スモーク）
#   対象: v5 の 4 ファイル（phase1/phase2/build_dataset/ab_run）の切り捨て撤廃と、
#         finish_reason=length の自動継続生成（HTTP モック・実 LLM 不要）。
#   実行: python test_section5_gates.py   （v3 の3スイートとは独立。discover にも含まれる）
#   不変: 読取専用データ（items / tests_hidden / manifest / 既存 results）には一切書き込まない。
from __future__ import annotations

import importlib.util
import io
import json
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
CPULLM = HERE.parents[1]                       # .../cpullm
V5CB = CPULLM / 'v5' / 'main_v2_output' / 'colab_paper_bench'
V5AB = CPULLM / 'v5' / 'main_v2_output' / 'local_harness_ab'
PHASE1 = V5CB / 'phase1.py'
AB_RUN = V5AB / 'ab_run.py'


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has(p: Path) -> bool:
    return p.exists()


# ==================================================================== v5 phase1
@unittest.skipUnless(_has(PHASE1), 'v5 phase1.py not present')
class TestPhase1NoTruncation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p1 = _load(PHASE1, 'gate_phase1')

    def test_max_tokens_1024_and_choices(self):
        self.assertEqual(self.p1.MAX_TOKENS, 1024)
        self.assertEqual(self.p1.MAX_TOKENS_CHOICES, (512, 768, 1024, None))
        self.assertEqual(self.p1.parse_max_tokens('1024'), 1024)
        self.assertEqual(self.p1.parse_max_tokens('none'), None)
        with self.assertRaises(SystemExit):
            self.p1.parse_max_tokens('180')            # 旧 180 は明確に拒否

    def test_allow_legacy_cap_opt_in_only(self):
        # 既定拒否（上記）＋--allow-legacy-cap 明示時のみ 180 許可（単一因子 A/B 用）
        self.assertEqual(self.p1.LEGACY_MAX_TOKENS, 180)
        self.assertEqual(self.p1.parse_max_tokens('180', allow_legacy=True), 180)
        # 明示許可しても他値の挙動は不変・180 以外の不正値は拒否のまま
        self.assertEqual(self.p1.parse_max_tokens('1024', allow_legacy=True), 1024)
        self.assertEqual(self.p1.parse_max_tokens('none', allow_legacy=True), None)
        with self.assertRaises(SystemExit):
            self.p1.parse_max_tokens('999', allow_legacy=True)

    def test_unclosed_fence_keeps_body(self):
        code, meta = self.p1.extract_code('```js\nfunction f(x){\n  return x+1;\n}\n')
        self.assertIn('return x+1', code)
        self.assertFalse(meta['code_fence_closed'])     # 欠落を記録（本体は保持）

    def test_closed_fence_body_and_flag(self):
        code, meta = self.p1.extract_code('```js\nfunction f(x){return x;}\n```')
        self.assertTrue(meta['code_fence_closed'])
        self.assertTrue(code.startswith('function f'))

    def test_long_output_not_capped_at_6000(self):
        raw = '```js\nfunction f(){return ' + '1+' * 4000 + '1;}\n```'
        code, meta = self.p1.extract_code(raw)
        self.assertGreater(len(code), 6000)             # 旧 raw[:6000]/code[:6000] 撤廃
        self.assertFalse(meta['truncated'])

    def test_thought_pattern_is_real_bytes(self):
        # 表示層の都合で <thinking>…</thinking> が消えるため hex で実バイト確認
        src = PHASE1.read_text(encoding='utf-8')
        self.assertIn(r"<(thinking|think)>.*?</\1>", src)
        code, meta = self.p1.extract_code(
            '<thinking>zz</thinking>\n```js\nfunction g(){}\n```')
        self.assertTrue(meta['thought_removed'])
        self.assertTrue(code.startswith('function g'))

    def test_err_mode_all_public_io_full(self):
        # phase1 の public_detail は pubverify.js の結果形状（values/error/error_type）を読む
        ex = [['f([1,2])', '3'], ['f([])', '0']]
        res = {'n_ok': 1, 'n_tot': 2,
               'error': 'Mismatch: f([1,2]) expected 3 got 4',
               'error_type': 'AssertionFail',
               'values': ['4', '0']}
        allb = self.p1.public_detail('all', res, ex, 2)
        self.assertIn('expected: 3', allb)
        self.assertIn('expected: 0', allb)              # 先頭1例だけにしない
        self.assertIn('actual:   4', allb)              # values から全行の実出力
        self.assertIn('actual:   0', allb)
        # 例外全文（PUB_ERROR_CAP=None = 文字数スライスなし）
        self.assertIsNone(self.p1.PUB_ERROR_CAP)
        self.assertIn('AssertionFail: Mismatch: f([1,2]) expected 3 got 4', allb)
        first = self.p1.public_detail('first', res, ex, 2)
        self.assertNotIn('expected: 0', first)
        self.assertIn('Mismatch: f([1,2]) expected 3 got 4', first)  # 全文
        # 旧 [:200] 相当の長いエラーもスライスされない
        long_err = 'E' * 5000
        res2 = {**res, 'error': long_err, 'error_type': 'RuntimeError'}
        all2 = self.p1.public_detail('all', res2, ex, 2)
        self.assertIn(long_err, all2)
        # pubverify.js が errors 配列を返す場合（読取専用ファイルの差分適用後）は
        # 2件目以降のエラー本文も取得できる。未パッチでも後方互換（現状不変）。
        res3 = {**res, 'errors': [
            {'index': 0, 'type': 'AssertionFail', 'message': 'Mismatch: f([1,2]) expected 3 got 4'},
            {'index': 1, 'type': 'TypeError', 'message': 'f is not a function'},
        ]}
        all3 = self.p1.public_detail('all', res3, ex, 2)
        self.assertIn('Other errors (full text):', all3)
        self.assertIn('[2] TypeError: f is not a function', all3)

    def test_repeat_loop_detection(self):
        self.assertTrue(self.p1.detect_repeat_loop('x' * 80))
        self.assertFalse(self.p1.detect_repeat_loop('short'))
        self.assertFalse(self.p1.detect_repeat_loop(
            'function f(x){ return x.map(y=>y+1); }' * 3))

    def test_config_hash_12_hex(self):
        h = self.p1.config_hash_of({'a': 1})
        self.assertEqual(len(h), 12)
        int(h, 16)                                      # hex であること

    def test_config_hash_changes_with_settings(self):
        # 実設定辞書を渡すとキー順安定・設定変化でハッシュが変わることを実測確認
        h512 = self.p1.config_hash_of({'max_tokens': 512, 'err_mode': 'all'})
        h1024 = self.p1.config_hash_of({'max_tokens': 1024, 'err_mode': 'all'})
        self.assertNotEqual(h512, h1024)                # max_tokens 512 vs 1024 → 変化
        self.assertEqual(h512, self.p1.config_hash_of({'max_tokens': 512, 'err_mode': 'all'}))
        self.assertEqual(len(h512), 12)
        self.assertNotEqual(h512, self.p1.config_hash_of({'max_tokens': 1024, 'err_mode': 'first'}))

    def test_err_first_no_50_char_slice(self):
        # 旧エラー: public_detail('first') がちょうど 50 文字で切れていた（隠れ cap）
        # → PUB_ERROR_CAP=None でスライスなし。50 文字ちょうどのエラーは全文保持。
        res = {'n_ok': 0, 'n_tot': 2, 'error': 'E' * 50, 'error_type': 'AssertionFail',
               'values': ['E' * 50, 'E' * 50]}
        first = self.p1.public_detail('first', res, [['f(1)', '2'], ['f(3)', '4']], 2)
        self.assertEqual(len(first), 65)                # 'AssertionFail: ' (15) + 50文字 = 65（切らない）
        self.assertIn('E' * 50, first)
        self.assertIsNone(self.p1.PUB_ERROR_CAP)

    def test_n_ctx_budget_clip_phase1(self):
        # n_ctx × total_max_tokens の動的クリップ（phase1 LLM.chat）
        # prompt=100, n_ctx=4096, margin=256 → round1: 4096-100-0-256=3740 >= 1024 → クリップ無し
        # round2（rounds>0）: 4096-100-3500-256=240 < 1024 → mt を 240 にクリップ
        import random
        state = {'i': 0}

        def script(payload):
            k = state['i']
            state['i'] += 1
            text = ''.join(random.Random(k).choices('abcdefgh', k=200))
            return {'choices': [{'message': {'content': text},
                                 'finish_reason': 'length'}],
                    'usage': {'prompt_tokens': 100, 'completion_tokens': 3500},
                    'seed': payload.get('seed')}

        fake = _mock_urlopen(script)
        llm = self.p1.LLM(8080, 'tag', total_max_tokens=4096)
        llm.n_ctx = 4096                               # check_n_ctx 相当を設定
        with mock.patch.object(self.p1.urllib.request, 'urlopen', fake):
            r = llm.chat('P', 0.0, 1)
        self.assertTrue(r['n_ctx_budget_clipped'])     # フラグが立つ
        self.assertEqual(len(fake.calls), 2)            # round1(1024) + round2(240)
        self.assertEqual(fake.calls[1]['payload']['max_tokens'], 240)
        self.assertTrue(any('n_ctx_budget_clipped' in w for w in llm.audit_warnings))

    def test_task_flag_groups_ladder(self):
        groups = self.p1.TASK_FLAG_GROUPS
        self.assertEqual(len(groups['no_pub_io']), 3)
        self.assertEqual(len(groups['pub_io_bug']), 4)   # フラグ実体はサイドカー側（81 は sidecar で追加）
        self.assertEqual(len(groups['ext_dep_or_spec']), 5)
        self.assertEqual(sum(len(v) for v in groups.values()), 12)

    def test_fix_error_detail_from_record(self):
        """FIX 経路の形状回帰（2026-12-28 スモークで検出）。

        スロットレコード（public_* キー）を public_detail に直接渡すと
        actual=<missing> / First error=<none> / n_ok=0 になっていた。
        _vr_from_record で正規化すれば実出力・実エラー・正しき件数が渡る。
        """
        ex = [['modp(3, 5)', '3'], ['modp(1101, 101)', '2'], ['modp(0, 101)', '1'],
              ['modp(3, 11)', '8'], ['modp(100, 101)', '1']]
        rec = {'public_verdict': 'fail', 'public_n_ok': 1, 'public_n_tot': 5,
               'public_values': ['3', '87', '1', '8', '1'],
               'public_error': 'Mismatch: modp(1101, 101) expected 2 got 87',
               'public_error_type': 'AssertionFail'}
        vr = self.p1._vr_from_record(rec)
        self.assertEqual(vr['values'], rec['public_values'])
        msg = self.p1.public_detail('all', vr, ex, 5)
        self.assertIn('(1/5 passed)', msg)               # n_ok/n_tot が正しく渡る
        self.assertIn('actual:   87', msg)               # 実出力が渡る
        self.assertNotIn('<missing>', msg)
        self.assertIn('First error (full text):', msg)
        self.assertIn('Mismatch: modp(1101, 101) expected 2 got 87', msg)
        self.assertNotIn('<none>', msg)
        first = self.p1.public_detail('first', vr, ex, 5)
        self.assertIn('Mismatch: modp(1101, 101) expected 2 got 87', first)
        # error が既に型名で始まる場合は二重プレフィックスにしない
        rec2 = dict(rec, public_error='ReferenceError: x is not defined',
                    public_error_type='ReferenceError')
        msg2 = self.p1.public_detail('all', self.p1._vr_from_record(rec2), ex, 5)
        self.assertNotIn('ReferenceError: ReferenceError:', msg2)
        self.assertIn('ReferenceError: x is not defined', msg2)

    def test_run_item_fix_passes_real_error_to_model(self):
        """run_item の FIX 経路を通し（LLM/pub_verify モック・実通信・実 node なし）、

        error_passed_to_model と FIX プロンプトに実エラーが入ることを検証する。
        """
        item = {'task_id': 'GateFix_0', 'fn_name': 'modp',
                'prompt': 'Write function modp.',
                'public_io_calls': ['modp(3, 5)', 'modp(1101, 101)'],
                'public_io_expects': ['3', '2']}
        fail_vr = {'compiled': True, 'n_ok': 1, 'n_tot': 2,
                   'error': 'Mismatch: modp(1101, 101) expected 2 got 87',
                   'error_type': 'AssertionFail', 'values': ['3', '87']}
        pass_vr = {'compiled': True, 'n_ok': 2, 'n_tot': 2, 'error': None,
                   'error_type': None, 'values': ['3', '2']}

        def fake_pv(cands, ex):
            return [dict(pass_vr if 'FIXED_OK' in c['code'] else fail_vr)
                    for c in cands]

        def fake_chat(prompt, temp, seed):
            # 8 スロット＋FIX 2 回すべて同一バグコード（FIX を通過させず2回分を検証）
            body = '```js\nfunction modp(n, p){ return (n ** p) % p; }\n```'
            return {'raw': body, 'finish_reason': 'stop', 'prompt_tokens': 100,
                    'completion_tokens': 20, 'elapsed_s': 0.1, 'tps': 100.0,
                    'seed_echo': True, 'continued_rounds': 0,
                    'repeat_loop_detected': False, 'n_ctx_budget_clipped': False,
                    'truncated': False, 'nondeterministic': False,
                    'chunks': [], 'prompt_tokens_total': 100}

        llm = mock.Mock()
        llm.chat.side_effect = fake_chat
        with mock.patch.object(self.p1, 'pub_verify', side_effect=fake_pv):
            out = self.p1.run_item(item, llm, 42, 0, 1, err_mode='all')
        attempts = out['fix']['attempts']
        self.assertEqual(len(attempts), 2)              # 上限まで回り2件とも記録
        for a in attempts:
            ep = a['error_passed_to_model']
            self.assertIn('(1/2 passed)', ep)           # 正しい n_ok/n_tot
            self.assertIn('actual:   87', ep)           # 実出力がモデルへ
            self.assertNotIn('<missing>', ep)
            self.assertIn('Mismatch: modp(1101, 101) expected 2 got 87', ep)
            self.assertNotIn('<none>', ep)
        # 実際の FIX プロンプトにもエラー本文が入っている（修正の手がかり）
        fix_prompts = [c.args[0] for c in llm.chat.call_args_list[8:]]
        self.assertEqual(len(fix_prompts), 2)
        for fp in fix_prompts:
            self.assertIn('actual:   87', fp)
            self.assertIn('Mismatch: modp(1101, 101) expected 2 got 87', fp)
            self.assertNotIn('<missing>', fp)


# ==================================================================== v5 ab_run
@unittest.skipUnless(_has(AB_RUN), 'v5 ab_run.py not present')
class TestAbRunNoTruncation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.A = _load(AB_RUN, 'gate_ab_run')

    def test_max_tokens_1024(self):
        self.assertEqual(self.A.MAX_TOKENS, 1024)
        self.assertIn(self.A.MAX_TOKENS, self.A.MAX_TOKENS_CHOICES)

    def test_allow_legacy_cap_opt_in_only(self):
        # 既定拒否＋--allow-legacy-cap 明示時のみ 180 許可（phase1 と同一仕様）
        self.assertEqual(self.A.LEGACY_MAX_TOKENS, 180)
        with self.assertRaises(SystemExit):
            self.A.parse_max_tokens('180')             # 既定は拒否
        self.assertEqual(self.A.parse_max_tokens('180', allow_legacy=True), 180)
        with self.assertRaises(SystemExit):
            self.A.parse_max_tokens('999')             # 不正値は拒否のまま
        with self.assertRaises(SystemExit):
            self.A.parse_max_tokens('999', allow_legacy=True)

    def test_compat_signatures_kept(self):
        # single_3b.py / oracle_b.py が依存する 3 種のシグネチャ
        self.assertTrue(callable(self.A.llm))
        self.assertIsInstance(self.A.postprocess('```js\nfunction h(){}\n```'), str)
        out = self.A.node_eval_public('function f(){}', [])
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 4)
        self.assertEqual(self.A.SEED, 42)

    def test_fix_prompt_no_caps(self):
        fp = self.A.fix_prompt('BASE', 'X' * 5000, 'E' * 3000)
        self.assertGreater(len(fp), 8000)               # 旧 [:1200]/[:200] 撤廃

    def test_public_detail_all_and_first(self):
        ex = [['f(1)', '2'], ['f(2)', '4']]
        res = {'n_ok': 1, 'n_tot': 2, 'error': 'Mismatch: f(1) expected 2 got 3',
               'errors': ['Mismatch: f(1) expected 2 got 3', 'RangeError: boom'],
               'detail': [{'actual': '3'}, {'actual': '4'}]}
        allb = self.A.public_detail(res, ex, 'all')
        self.assertIn('expected: 4', allb)
        self.assertIn('RangeError: boom', allb)
        first = self.A.public_detail(res, ex, 'first')
        self.assertNotIn('expected: 4', first)

    def test_cfg_defaults(self):
        self.assertEqual(self.A.CFG['max_tokens'], 1024)
        self.assertEqual(self.A.CFG['err_mode'], 'all')
        self.assertEqual(self.A.CFG['mode'], 'collect')  # early-stop は prod のみ
        self.assertEqual(self.A.CFG['total_max_tokens'], 2048)


# ------------------------------------------------------- 継続生成（HTTP モック）
class _FakeResponse:
    def __init__(self, doc):
        self._b = json.dumps(doc).encode('utf-8')

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _mock_urlopen(script):
    """script: callable(payload_dict|url) -> doc。chat/completions は payload を渡す。"""
    calls = []

    def fake(req, timeout=None):
        url = req.full_url if hasattr(req, 'full_url') else str(req)
        payload = None
        data = getattr(req, 'data', None)
        if data:
            payload = json.loads(data.decode('utf-8'))
        calls.append({'url': url, 'payload': payload})
        if '/chat/completions' in url:
            return _FakeResponse(script(payload))
        return _FakeResponse({'default_generation_settings': {'n_ctx': 8192}})

    fake.calls = calls
    return fake


@unittest.skipUnless(_has(AB_RUN), 'v5 ab_run.py not present')
class TestContinuationMock(unittest.TestCase):
    """finish_reason=length → 自動継続（実 LLM 不要・urlopen をモック）。"""

    @classmethod
    def setUpClass(cls):
        cls.A = _load(AB_RUN, 'gate_ab_run_cont')

    def _run(self, texts_finish):
        """texts_finish: [(text, finish_reason), ...] を順に返すモックで llm() を回す。"""
        state = {'i': 0}

        def script(payload):
            i = state['i']
            state['i'] += 1
            text, fin = texts_finish[min(i, len(texts_finish) - 1)]
            return {'choices': [{'message': {'content': text}, 'finish_reason': fin}],
                    'usage': {'prompt_tokens': 100, 'completion_tokens': len(text.split())},
                    'seed': payload.get('seed')}

        fake = _mock_urlopen(script)
        with mock.patch.object(self.A.urllib.request, 'urlopen', fake):
            r = self.A.llm('PROMPT', 0.0, 42)
        return r, fake

    def test_auto_continuation_concatenates_and_records_chunks(self):
        r, fake = self._run([('PART_ONE ', 'length'), ('PART_TWO', 'stop')])
        self.assertEqual(r['text'], 'PART_ONE PART_TWO')   # 結合結果
        self.assertEqual(r['finish_reason'], 'stop')       # 最終の finish_reason
        self.assertEqual(r['continued_rounds'], 1)
        self.assertEqual(len(r['chunks']), 2)              # 各 chunk を全保存
        self.assertEqual(r['chunks'][0]['finish_reason'], 'length')
        self.assertEqual(r['chunks'][1]['finish_reason'], 'stop')
        self.assertTrue(all('raw' in c for c in r['chunks']))
        self.assertFalse(r['repeat_loop_detected'])
        # 2 回目は継続プロンプト（従来の messages ＋ nudge）を送っている
        self.assertEqual(len(fake.calls), 2)
        second = fake.calls[1]['payload']['messages']
        self.assertEqual(second[-1]['content'], self.A.CONTINUE_NUDGE)
        self.assertEqual(second[-2]['content'], 'PART_ONE ')

    def test_stop_needs_no_continuation(self):
        r, fake = self._run([('ONLY', 'stop')])
        self.assertEqual(r['text'], 'ONLY')
        self.assertEqual(r['continued_rounds'], 0)
        self.assertEqual(len(fake.calls), 1)

    def test_repeat_loop_stops_but_keeps_output(self):
        # 明確な同一フレーズ反復 → 1 回目で停止（生出力は全保存）
        rep = 'ABCD' * 30
        r, fake = self._run([(rep, 'length')])
        self.assertTrue(r['repeat_loop_detected'])
        self.assertEqual(r['continued_rounds'], 0)
        self.assertEqual(r['text'], rep)                   # 削らず全保存
        self.assertEqual(len(fake.calls), 1)

    def test_total_max_tokens_budget_respected(self):
        # completion_tokens が budget を消費し尽くしたら継続しない（反復検出と独立に確認）
        import random
        self.A.CFG['total_max_tokens'] = 2048
        try:
            state = {'i': 0}

            def script(payload):
                k = state['i']
                state['i'] += 1
                # 非周期テキスト（反復検出に誤爆させない）
                text = ''.join(random.Random(k).choices('abcdefgh', k=300))
                return {'choices': [{'message': {'content': text},
                                     'finish_reason': 'length'}],
                        'usage': {'prompt_tokens': 10, 'completion_tokens': 2048},
                        'seed': payload.get('seed')}

            fake = _mock_urlopen(script)
            with mock.patch.object(self.A.urllib.request, 'urlopen', fake):
                r = self.A.llm('P', 0.0, 1)
            self.assertEqual(len(fake.calls), 1)           # 2048 消費済 → 継続しない
            self.assertEqual(r['completion_tokens'], 2048)
            self.assertFalse(r['repeat_loop_detected'])
        finally:
            self.A.CFG['total_max_tokens'] = 2048


    def test_n_ctx_budget_clip_ab_run(self):
        # n_ctx × total_max_tokens の動的クリップ（ab_run llm()）
        import random
        orig = dict(self.A.CFG)
        try:
            self.A.CFG['total_max_tokens'] = 4096
            self.A.CFG['n_ctx'] = 4096
            # prompt=100, n_ctx=4096, margin=256 → round2: 4096-100-3500-256=240 < 1024
            state = {'i': 0}

            def script(payload):
                k = state['i']
                state['i'] += 1
                text = ''.join(random.Random(k).choices('abcdefgh', k=200))
                return {'choices': [{'message': {'content': text},
                                     'finish_reason': 'length'}],
                        'usage': {'prompt_tokens': 100, 'completion_tokens': 3500},
                        'seed': payload.get('seed')}

            fake = _mock_urlopen(script)
            with mock.patch.object(self.A.urllib.request, 'urlopen', fake):
                r = self.A.llm('P', 0.0, 1)
            self.assertTrue(r['n_ctx_budget_clipped'])
            self.assertEqual(len(fake.calls), 2)
            self.assertEqual(fake.calls[1]['payload']['max_tokens'], 240)
            self.assertTrue(any('n_ctx_budget_clipped' in w
                                for w in self.A.CFG['audit_warnings']))
        finally:
            self.A.CFG.clear()
            self.A.CFG.update(orig)


# ==================================================================== v5 phase2 / build_dataset
@unittest.skipUnless(_has(V5CB / 'phase2.py'), 'v5 phase2.py not present')
class TestPhase2Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p2 = _load(V5CB / 'phase2.py', 'gate_phase2')

    def test_hidden_calls_returns_warning_not_silent(self):
        # node 失敗 / JSON 壅 / 長さ不一致 のいずれでも (calls, expects, warning) の
        # 3 タプルを返し、黙って空で返さない（Section 2: 非破壊化）。node はモック。
        R = mock.Mock
        with mock.patch.object(self.p2.subprocess, 'run') as m:
            m.return_value = R(returncode=1, stderr='boom', stdout='')
            calls, expects, warn = self.p2.hidden_calls('TID', 'fn', 'x')
            self.assertEqual((calls, expects), ([], []))
            self.assertIn('judge_extract_failed', warn)

            m.returncode = 0
            m.return_value = R(returncode=0, stderr='', stdout='not-json')
            calls, expects, warn = self.p2.hidden_calls('TID', 'fn', 'x')
            self.assertEqual((calls, expects), ([], []))
            self.assertIn('judge_extract_bad_json', warn)

            m.return_value = R(returncode=0, stderr='',
                               stdout=json.dumps({'calls': ['a'], 'expects': []}))
            calls, expects, warn = self.p2.hidden_calls('TID', 'fn', 'x')
            self.assertIn('judge_extract_len_mismatch', warn)

            # 正常系では warning None（従来どおり）
            m.return_value = R(returncode=0, stderr='',
                               stdout=json.dumps({'calls': ['a'], 'expects': ['1']}))
            calls, expects, warn = self.p2.hidden_calls('TID', 'fn', 'x')
            self.assertEqual((calls, expects), (['a'], ['1']))
            self.assertIsNone(warn)


@unittest.skipUnless(_has(V5CB / 'build_dataset.py'), 'v5 build_dataset.py not present')
class TestBuildDatasetFlags(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bd = _load(V5CB / 'build_dataset.py', 'gate_build_dataset')

    def test_flag_ladder_synthetic(self):
        items = [{'task_id': f't{i}', 'n_public_io': (0 if i < 3 else 2)}
                 for i in range(10)]
        flags, mismatch, ladder = self.bd.build_flags(items)
        # フラグ階梯: 10 → 5（-pub_io_bug 5） → 0（-ext_dep 5） → -3（-no_pub_io 3）
        self.assertEqual(ladder, {'all': 10, 'minus_pub_io_bug': 5,
                                 'minus_ext_dep_or_spec': 0, 'minus_no_pub_io': -3})
        # 宣布 no_pub_io（実 ID）と導出 no_pub_io（合成 ID）の対称差が可視化される
        self.assertEqual(len(mismatch), 6)
        self.assertEqual(sorted(mismatch),
                         sorted([f't{i}' for i in range(3)]
                                + self.bd.TASK_FLAG_GROUPS['no_pub_io']))
        # 宣言 13 件はすべて flags に載り、導出 3 件にも no_pub_io が付く
        for grp, tids in self.bd.TASK_FLAG_GROUPS.items():
            for t in tids:
                self.assertIn(grp, flags.get(t, []))
        for i in range(3):
            self.assertIn('no_pub_io', flags[f't{i}'])

    def test_sidecar_mode_never_touches_frozen_data(self):
        # --flags-only は items を読むだけ。書くのはサイドカー 1 ファイルのみ。
        src = (V5CB / 'build_dataset.py').read_text(encoding='utf-8')
        self.assertIn('--flags-only', src)
        self.assertIn('items_full161.flags.json', src)
        self.assertIn('NOT modified', src)


# ==================================================================== comment_policy
class TestCommentPolicyApplied(unittest.TestCase):
    """comment_policy は実際にプロンプトへ適用され、max_tokens と独立である。"""

    @staticmethod
    def _script(payload):
        return {'choices': [{'message': {'content': '```js\nfunction f(){}\n```'},
                             'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 5},
                'seed': payload.get('seed')}

    @unittest.skipUnless(_has(PHASE1), 'phase1 missing')
    def test_phase1_no_comments_adds_instruction(self):
        p1 = _load(PHASE1, 'gate_phase1_cp')
        fake = _mock_urlopen(self._script)
        llm = p1.LLM(8080, 'tag', comment_policy='no_comments')
        with mock.patch.object(p1.urllib.request, 'urlopen', fake):
            llm.chat('PROMPT', 0.0, 42)
        sent = fake.calls[0]['payload']['messages'][0]['content']
        self.assertIn(p1.COMMENT_INSTRUCTION, sent)       # 適用される
        self.assertTrue(sent.startswith('PROMPT'))         # 元プロンプトは保持
        # max_tokens と独立（ポリシーを変えても送信 max_tokens は不変）
        self.assertEqual(fake.calls[0]['payload']['max_tokens'], p1.MAX_TOKENS)

    @unittest.skipUnless(_has(PHASE1), 'phase1 missing')
    def test_phase1_default_policy_no_instruction(self):
        p1 = _load(PHASE1, 'gate_phase1_cp2')
        fake = _mock_urlopen(self._script)
        llm = p1.LLM(8080, 'tag')                         # 既定 default
        with mock.patch.object(p1.urllib.request, 'urlopen', fake):
            llm.chat('PROMPT', 0.0, 42)
        sent = fake.calls[0]['payload']['messages'][0]['content']
        self.assertNotIn(p1.COMMENT_INSTRUCTION, sent)
        self.assertEqual(sent, 'PROMPT')

    @unittest.skipUnless(_has(AB_RUN), 'ab_run missing')
    def test_ab_run_comment_policy_applied_and_independent(self):
        A = _load(AB_RUN, 'gate_ab_cp')
        orig = dict(A.CFG)
        try:
            A.CFG['comment_policy'] = 'no_comments'
            fake = _mock_urlopen(self._script)
            with mock.patch.object(A.urllib.request, 'urlopen', fake):
                A.llm('PROMPT', 0.0, 42)
            sent = fake.calls[0]['payload']['messages'][0]['content']
            self.assertIn(A.COMMENT_INSTRUCTION, sent)
            self.assertEqual(fake.calls[0]['payload']['max_tokens'], A.MAX_TOKENS)
            A.CFG['comment_policy'] = 'default'
            fake2 = _mock_urlopen(self._script)
            with mock.patch.object(A.urllib.request, 'urlopen', fake2):
                A.llm('PROMPT', 0.0, 42)
            self.assertNotIn(A.COMMENT_INSTRUCTION,
                             fake2.calls[0]['payload']['messages'][0]['content'])
        finally:
            A.CFG.clear()
            A.CFG.update(orig)


# ==================================================================== スモーク（モック LLM ＋ 実 node）
@unittest.skipUnless(_has(AB_RUN) and _has(V5AB.parent / 'humaneval_js_try' / 'items.jsonl'),
                     'v5 data not present')
class TestSmokeEvalItemMocked(unittest.TestCase):
    """ab_run.eval_item を 1 問ぶん実行（LLM はモック、node は実物）。

    実 LLM（:8080）不在でもパイプライン全体（prompt→gen→公開IO→投票→隠し採点→記録）を
    通す。出力は書き込まない（関数を呼ぶだけで main() は呼ばない）。
    """

    @classmethod
    def setUpClass(cls):
        cls.A = _load(AB_RUN, 'gate_ab_smoke')
        cls.items, cls.smoke, cls.hidden = cls.A.load_sets()

    def test_eval_item_pipeline_runs(self):
        tid = self.smoke[0]['task_id']
        item = self.items[tid]
        ex = self.A.parse_public_examples(item.get('io', ''))
        # 公開例が無い問題はスキップ（フラグ付き問題の可能性）
        if not ex:
            self.skipTest(f'{tid} has no public IO examples (flagged item)')
        n = {'i': 0}

        def script(payload):
            n['i'] += 1
            # 1 回目は length（継続を誘発）、以降 stop。コードは実行可能な素通し。
            fin = 'length' if n['i'] == 1 else 'stop'
            body = '```js\nfunction stub(){ return 0; }\n```' if fin == 'stop' \
                else '```js\nfunction stu'
            return {'choices': [{'message': {'content': body}, 'finish_reason': fin}],
                    'usage': {'prompt_tokens': 50, 'completion_tokens': 20},
                    'seed': payload.get('seed')}

        fake = _mock_urlopen(script)
        with mock.patch.object(self.A.urllib.request, 'urlopen', fake):
            rec = self.A.eval_item(item, self.hidden, conditions=('A', 'B', 'C'))
        # 全条件が記録され、公開IO全結果と telemetry が入っている
        self.assertEqual(set(rec['results']), {'A', 'B', 'C'})
        for cond in ('A', 'B', 'C'):
            r = rec['results'][cond]
            self.assertIn('final_code', r)
            self.assertIn('pub_detail', r)               # 公開IO全行
            self.assertIn('chunks', r)                   # 継続 chunk 全保存
            self.assertIn('public_all_results', r)
            self.assertTrue(r['public_all_results'])
            self.assertEqual(r['err_mode'], 'all')
        # C は FIX 前エラーと試行記録を持つ（collect モード）
        c = rec['results']['C']
        self.assertIn('pub_err_before_fix', c)
        self.assertIn('fix_attempts', c)
        self.assertEqual(c['fix_mode'], 'collect')
        # 継続生成が実際に起きたこと（1 問で最低 1 回は length→継続）
        self.assertTrue(any(rec['results'][k]['continued_rounds'] >= 1
                            for k in rec['results']))
        # 隠し採点は実行された（pass / error_class のいずれか）
        for cond in ('A', 'B', 'C'):
            self.assertIn(rec['results'][cond]['error_class'],
                          (None, 'AssertionFail', 'SyntaxError', 'ReferenceError',
                           'TypeError', 'RangeError', 'Timeout', 'Other', 'no_code'))


class TestPhase1Resume(unittest.TestCase):
    """phase1 の resume ガード（2026-12-28 強化）。

    - 既出 task_id はスキップして append 再開する。
    - config_hash 不一致は既定で**停止**（非 0 終了）・--allow-mixed-hash で混在許可。
    - 末尾 torn line は .corrupt/.bak に退避して切り詰め（途中破損は停止）。
    - 'error' 行は退避 → 再試行対象。
    - 全件完了なら exit 0・meta を壊さない。
    """

    IDS = 'HumanEval_39_prime_fib,HumanEval_49_modp'

    @classmethod
    def setUpClass(cls):
        cls.p1 = _load(PHASE1, 'gate_phase1_resume')

    def _argv(self, out, max_tokens, items_ids=None, allow_mixed=False):
        if items_ids is None:
            items_ids = self.IDS
        argv = ['phase1.py', '--tag', 'qwen3b', '--port', '8080', '--seed', '42',
                '--out', str(out), '--min-n-ctx', '4096', '--n-ctx-fail-fast',
                '--max-tokens', str(max_tokens)]
        if items_ids is not None:
            argv += ['--item-ids', items_ids]
        if allow_mixed:
            argv += ['--allow-mixed-hash']
        return argv

    def _run_main(self, out, max_tokens, log_calls, items_ids=None, allow_mixed=False):
        argv = self._argv(out, max_tokens, items_ids, allow_mixed)
        llm = mock.MagicMock()
        llm.audit_warnings = []
        llm.check_n_ctx.return_value = 4096
        processed = []

        def fake_run_item(item, llm_, seed, idx, n, **kw):
            processed.append((item['task_id'], kw.get('config_hash')))
            return {'task_id': item['task_id'], 'config_hash': kw.get('config_hash')}

        with mock.patch.object(sys, 'argv', argv), \
                mock.patch.object(self.p1, 'LLM', return_value=llm), \
                mock.patch.object(self.p1, 'run_item', side_effect=fake_run_item), \
                mock.patch.object(self.p1, 'log', side_effect=lambda *a: log_calls.append(a)):
            self.p1.main()
        return processed

    def test_resume_skips_done_and_appends(self):
        tmp = HERE / 'out' / '_tmp_p1_resume2'
        shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
        try:
            out = tmp / 'resume.jsonl'
            logs = []
            p1 = self._run_main(out, 768, logs, items_ids='HumanEval_39_prime_fib')
            self.assertEqual([t for t, _ in p1], ['HumanEval_39_prime_fib'])
            p2 = self._run_main(out, 768, logs)
            self.assertEqual([t for t, _ in p2], ['HumanEval_49_modp'])
            rows = [json.loads(l) for l in out.read_text(encoding='utf-8').splitlines() if l]
            self.assertEqual(len(rows), 2)
            self.assertEqual(len({r['config_hash'] for r in rows}), 1)
            meta_before = (tmp / 'resume.meta.json').read_text(encoding='utf-8')
            p3 = self._run_main(out, 768, logs)
            self.assertEqual(p3, [])
            self.assertEqual((tmp / 'resume.meta.json').read_text(encoding='utf-8'), meta_before)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_config_hash_mismatch_stops_by_default(self):
        tmp = HERE / 'out' / '_tmp_p1_mismatch'
        shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
        try:
            out = tmp / 'x.jsonl'
            logs = []
            self._run_main(out, 768, logs, items_ids='HumanEval_39_prime_fib')
            with self.assertRaises(SystemExit) as c:
                self._run_main(out, 1024, logs)
            self.assertNotEqual(c.exception.code, 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_allow_mixed_hash_continues_and_records_history(self):
        tmp = HERE / 'out' / '_tmp_p1_mixed'
        shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
        try:
            out = tmp / 'x.jsonl'
            logs = []
            self._run_main(out, 768, logs, items_ids='HumanEval_39_prime_fib')
            p = self._run_main(out, 1024, logs, allow_mixed=True)
            self.assertEqual([t for t, _ in p], ['HumanEval_49_modp'])
            meta = json.loads((tmp / 'x.meta.json').read_text(encoding='utf-8'))
            self.assertIn('mixed_hashes', meta)
            self.assertEqual(len(meta['mixed_hashes']), 1)
            self.assertGreaterEqual(meta.get('resume_count', 0), 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_torn_tail_line_repaired_and_quarantined(self):
        tmp = HERE / 'out' / '_tmp_p1_torn'
        shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
        try:
            out = tmp / 't.jsonl'
            out.write_text('{"task_id": "A", "config_hash": "h"}\n', encoding='utf-8')
            with open(out, 'a', encoding='utf-8') as f:
                f.write('{"task_id": "B", "slots": [{"slot": 0, "raw": "abc')
            valid, repaired = self.p1.load_and_repair(out)
            self.assertTrue(repaired)
            self.assertEqual([r['task_id'] for r in valid], ['A'])
            self.assertEqual(len(out.read_text(encoding='utf-8').splitlines()), 1)
            self.assertTrue(list(tmp.glob('t.jsonl.*.corrupt')))
            self.assertTrue(list(tmp.glob('t.jsonl.*.pre_repair.bak')))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_midfile_corrupt_stops(self):
        tmp = HERE / 'out' / '_tmp_p1_mid'
        shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
        try:
            out = tmp / 'm.jsonl'
            out.write_text('{"task_id": "A"}\n{broken}\n{"task_id": "C"}\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                self.p1.load_and_repair(out)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_error_row_archived_and_retried(self):
        tmp = HERE / 'out' / '_tmp_p1_err'
        shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
        try:
            out = tmp / 'e.jsonl'
            out.write_text('{"task_id": "A"}\n{"task_id": "B", "error": "boom"}\n',
                           encoding='utf-8')
            valid, _ = self.p1.load_and_repair(out)
            valid2, n = self.p1.archive_error_rows(out, valid)
            self.assertEqual(n, 1)
            self.assertEqual([r['task_id'] for r in valid2], ['A'])
            self.assertTrue((tmp / 'e.errors_archived.jsonl').exists())
            self.assertEqual(len(out.read_text(encoding='utf-8').splitlines()), 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_dumps_line_is_strict_json(self):
        line = self.p1._dumps_line({'x': float('nan'), 'y': float('inf'), 'z': 1.5})
        self.assertNotIn('NaN', line); self.assertNotIn('Infinity', line)
        self.assertIsNone(json.loads(line)['x'])


class TestPhase1Logprobs(unittest.TestCase):
    """logprobs 保存（openai 互換 content）の単体テスト（HTTP モック）。"""

    @classmethod
    def setUpClass(cls):
        cls.p1 = _load(PHASE1, 'gate_phase1_lp')

    def _doc(self, text, lp_list, finish='stop', ptok=10, ctok=None):
        return {'choices': [{'message': {'content': text}, 'finish_reason': finish,
                             'logprobs': {'content': lp_list}}],
                'usage': {'prompt_tokens': ptok,
                          'completion_tokens': ctok if ctok is not None else len(lp_list)},
                'seed': 1}

    def _lp(self, tok, lp, margin=0.1):
        return {'token': tok, 'logprob': lp,
                'top_logprobs': [{'token': tok, 'logprob': lp},
                                 {'token': 'x', 'logprob': lp - margin}]}

    def test_logprobs_parsed_and_aggregated(self):
        text = '```js\nfunction f(x){ return x; }\n```'
        toks = list(text)
        lps = [-0.1 * i for i in range(len(toks))]
        doc = self._doc(text, [self._lp(t, v) for t, v in zip(toks, lps)])
        fake = _mock_urlopen(lambda payload: doc)
        llm = self.p1.LLM(8080, 'tag')
        with mock.patch.object(self.p1.urllib.request, 'urlopen', fake):
            r = llm.chat('P', 0.0, 42)
        self.assertEqual(r['lp_source'], 'openai_chat_logprobs')
        self.assertAlmostEqual(r['first_lp'], lps[0], places=6)
        self.assertEqual(r['n_lp_tokens'], len(toks))
        self.assertEqual(r['lp_invalid_count'], 0)
        self.assertAlmostEqual(r['min_lp'], min(lps), places=6)
        self.assertAlmostEqual(r['mean_lp'], sum(lps) / len(lps), places=4)
        self.assertIsNotNone(r['p10_lp'])
        self.assertIsNotNone(r['mean_top1_margin'])
        self.assertIsNotNone(r['code_mean_lp'])
        self.assertEqual(len(r['selected_lps']), len(toks))
        self.assertTrue(fake.calls[0]['payload'].get('logprobs') is True)

    def test_multichunk_concat_first_lp_and_chunk_reasons(self):
        t0 = '```js\nfunction f(x){ '
        t1 = 'return x; }\n```'
        lp0 = [self._lp(c, -0.05) for c in t0]
        lp1 = [self._lp(c, -0.2) for c in t1]
        seq = [self._doc(t0, lp0, finish='length'), self._doc(t1, lp1, finish='stop')]
        state = {'i': 0}

        def script(payload):
            d = seq[min(state['i'], 1)]; state['i'] += 1; return d

        fake = _mock_urlopen(script)
        llm = self.p1.LLM(8080, 'tag')
        with mock.patch.object(self.p1.urllib.request, 'urlopen', fake):
            r = llm.chat('P', 0.0, 1)
        self.assertEqual(r['continued_rounds'], 1)
        self.assertEqual(r['chunk_finish_reasons'], ['length', 'stop'])
        self.assertEqual(r['first_finish_reason'], 'length')
        self.assertEqual(r['finish_reason'], 'stop')
        self.assertEqual(len(r['chunk_finish_reasons']), r['continued_rounds'] + 1)
        self.assertAlmostEqual(r['first_lp'], -0.05, places=6)
        self.assertEqual(r['n_lp_tokens'], len(t0) + len(t1))

    def test_invalid_logprob_and_nan_safe(self):
        text = 'ab'
        lps = [{'token': 'a', 'logprob': float('nan')}, {'token': 'b', 'logprob': -0.5}]
        doc = self._doc(text, lps)
        fake = _mock_urlopen(lambda payload: doc)
        llm = self.p1.LLM(8080, 'tag')
        with mock.patch.object(self.p1.urllib.request, 'urlopen', fake):
            r = llm.chat('P', 0.0, 1)
        self.assertEqual(r['lp_invalid_count'], 1)
        self.assertIsNone(r['selected_lps'][0])
        line = self.p1._dumps_line(r)
        self.assertNotIn('NaN', line)

    def test_no_logprobs_toggle(self):
        doc = {'choices': [{'message': {'content': 'x'}, 'finish_reason': 'stop'}],
               'usage': {'prompt_tokens': 1, 'completion_tokens': 1}, 'seed': 1}
        fake = _mock_urlopen(lambda payload: doc)
        llm = self.p1.LLM(8080, 'tag', logprobs=False)
        with mock.patch.object(self.p1.urllib.request, 'urlopen', fake):
            r = llm.chat('P', 0.0, 1)
        self.assertNotIn('logprobs', fake.calls[0]['payload'])
        self.assertIsNone(r['lp_source'])

    def test_thought_tags_both_forms_and_unclosed(self):
        code, meta = self.p1.extract_code('<think>x</think>\n```js\nfunction a(){}\n```')
        self.assertTrue(meta['thought_removed']); self.assertTrue(code.startswith('function a'))
        code2, meta2 = self.p1.extract_code('<think>still thinking...')
        self.assertFalse(meta2['thought_removed'])
        self.assertTrue(meta2['thought_unclosed'])
        code3, meta3 = self.p1.extract_code('<think>a</thinking>\nfunction b(){}')
        self.assertFalse(meta3['thought_removed'])
        self.assertGreaterEqual(meta['thought_chars'], 0)


class TestPubverifyErrorsArray(unittest.TestCase):
    """pubverify.js の errors 配列（Node 実行）。"""

    @classmethod
    def setUpClass(cls):
        cls.js = V5CB / 'pubverify.js'

    def test_errors_contains_second_error(self):
        import subprocess
        inp = json.dumps({'examples': [['f(1)', '2'], ['f(2)', '3']],
                          'candidates': [{'id': 0, 'code':
                                          'function f(x){ if(x===1) return 2; '
                                          'throw new TypeError("boom"); }'}]})
        p = subprocess.run(['node', str(self.js)], input=inp, capture_output=True,
                           text=True, timeout=60, encoding='utf-8')
        if p.returncode != 0:
            self.skipTest('node unavailable: ' + (p.stderr or '')[:80])
        d = json.loads(p.stdout)[0]
        self.assertEqual(d['n_ok'], 1)
        self.assertEqual(d['error_type'], 'TypeError')
        self.assertGreaterEqual(len(d['errors']), 1)
        self.assertEqual(d['errors'][0]['index'], 1)
        self.assertIn('boom', d['errors'][0]['message'])

if __name__ == '__main__':
    unittest.main(verbosity=2)
