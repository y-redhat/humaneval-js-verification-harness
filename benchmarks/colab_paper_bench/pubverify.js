// pubverify.js — 公開 IO 例（docstring 由来）だけで候補コードを検証する（隠しテストは触らない）。
// 入力(stdin JSON): {"examples": [[call, expect_literal], ...],
//                    "candidates": [{"id": 0, "code": "..."}, ...]}
// 出力(stdout JSON): [{"id":0,"n_ok":N,"n_tot":M,"error":str|null,"error_type":str|null,
//                      "values":[...],"compiled":bool,
//                      "errors":[{"index":i,"type":"TypeError","message":"..."}...],
//                      "error_truncated":bool,"timeout_aborted":bool,"n_aborted":int}]
// 2026-12-28: errors 配列を追加（1件目=firstErr と同内容・2件目以降の例外全文を含む）。
//             既存キー(n_ok/n_tot/error/error_type/values/compiled)は一切変更しない。
const vm = require('node:vm');

const MAX_ERR_CHARS = 20000;   // 巨大文字列での JSONL 爆発防止（truncated フラグを付ける）

function safeStr(e) {
  if (e && typeof e === 'object' && (e.name || e.message)) {
    return (e.name ? e.name + ': ' : '') + String(e.message !== undefined ? e.message : e);
  }
  try { return String(e); } catch (x) { return '<unstringifiable>'; }
}
function errType(e) {
  if (e && typeof e === 'object' && e.name) return String(e.name);
  if (e === null) return 'null';
  return typeof e;
}
function capMsg(m, rec) {
  const s = String(m);
  if (s.length > MAX_ERR_CHARS) { rec.error_truncated = true; return s.slice(0, MAX_ERR_CHARS) + ' ...<truncated>'; }
  return s;
}
function isTimeout(e) {
  const s = safeStr(e);
  return /timed out|timeout/i.test(s);
}

let buf = '';
process.stdin.on('data', d => buf += d);
process.stdin.on('end', () => {
  const req = JSON.parse(buf);
  const ex = req.examples || [];
  const out = [];
  for (const c of req.candidates) {
    const r = {id: c.id, n_ok: 0, n_tot: ex.length, error: null, error_type: null,
               values: [], compiled: false, errors: [], error_truncated: false,
               timeout_aborted: false, n_aborted: 0};
    let sb;
    try {
      sb = {console: {log() {}, error() {}, warn() {}}};
      vm.createContext(sb);
      vm.runInContext(c.code + '\n;globalThis.__ok=true;', sb, {timeout: 2000});
      r.compiled = true;
    } catch (e) {
      const msg = capMsg(safeStr(e), r);
      r.error = msg;
      r.error_type = errType(e);
      r.errors.push({index: -1, type: r.error_type, message: msg});
      out.push(r); continue;
    }
    let okn = 0, firstErr = null, firstType = null, aborted = false;
    for (let i = 0; i < ex.length; i++) {
      const call = ex[i][0], lit = ex[i][1];
      try {
        const got = vm.runInContext(call, sb, {timeout: 2000});
        const exp = vm.runInContext('(' + lit + ')', sb, {timeout: 2000});
        const g = JSON.stringify(got), e = JSON.stringify(exp);
        const ok = (got === undefined && exp === undefined) || g === e;
        r.values.push(g === undefined ? 'null' : g);
        if (ok) okn += 1;
        else {
          const msg = capMsg('Mismatch: ' + call + ' expected ' + e + ' got ' + g, r);
          r.errors.push({index: i, type: 'AssertionFail', message: msg});
          if (!firstErr) { firstErr = msg; firstType = 'AssertionFail'; }
        }
      } catch (e2) {
        const msg = capMsg(safeStr(e2), r);
        const tp = errType(e2);
        r.values.push('ERR');
        r.errors.push({index: i, type: tp, message: msg});
        if (!firstErr) { firstErr = msg; firstType = tp; }
        if (isTimeout(e2)) {
          // 無限ループ/タイムアウトは残りテストを打ち切る（161問の実行時間が跳ねるのを防ぐ）
          r.timeout_aborted = true;
          r.n_aborted = ex.length - (i + 1);
          for (let j = i + 1; j < ex.length; j++) r.values.push('ABORTED');
          break;
        }
      }
    }
    r.n_ok = okn; r.error = firstErr; r.error_type = firstType;
    out.push(r);
  }
  process.stdout.write(JSON.stringify(out));
});
