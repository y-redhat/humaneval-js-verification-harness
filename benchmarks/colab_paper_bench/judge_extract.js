// judge_extract.js — HumanEval-JS 隠しテストから (call, expected) 対を抽出する。
// 入力(stdin JSON): {code, fn, tests}   tests = HumanEval-JS の tests 列（隠しテスト全文）
// 出力(stdout JSON): {calls:[...], expects:[...], n_asserts, error, error_class}
//
// 方針（リーク防止）:
//   - tests は判定専用。code(生成物)と一緒に Node で実行して呼び出し実引数と期待値を記録する。
//   - `require('node:assert')` を自前の記録シムに置換、`let candidate = FN;` を
//     引数記録ラッパーに置換して test() を実行する。
//   - 記録された実引数は JSON 文字列化して 'fn(<json>)' の呼び出し元テキストを再構成。
const vm = require('node:vm'), util = require('node:util');

let buf = '';
process.stdin.on('data', d => buf += d);
process.stdin.on('end', () => {
  const req = JSON.parse(buf);
  const out = {calls: [], expects: [], n_asserts: 0, error: null, error_class: null};
  try {
    const fn = req.fn, tests = String(req.tests || '');
    if (!fn) throw new Error('no fn');
    // assert シム: deepEqual/equal/strictEqual を記録
    let prelude = 'globalThis.__args=[];globalThis.__exp=[];\n';
    prelude += 'const assert={deepEqual:(a,b)=>{globalThis.__exp.push([a,b]);},'
      + 'equal:(a,b)=>{globalThis.__exp.push([a,b]);},'
      + 'strictEqual:(a,b)=>{globalThis.__exp.push([a,b]);}};\n';
    // require('node:assert') 行を除去（シムで置換済み）
    let t = tests.replace(/const\s+assert\s*=\s*require\((['"])(?:node:)?assert\1\);?/g, '');
    // candidate バインディングを記録ラッパーに置換
    t = t.replace(new RegExp('let\\s+candidate\\s*=\\s*' + fn + '\\s*;'),
      'let candidate = function(...a){ globalThis.__args.push(a.map(v=>JSON.stringify(v))); return ' + fn + '(...a); };');
    t = t.replace(new RegExp('const\\s+candidate\\s*=\\s*' + fn + '\\s*;'),
      'const candidate = function(...a){ globalThis.__args.push(a.map(v=>JSON.stringify(v))); return ' + fn + '(...a); };');
    const code = req.code + '\n' + prelude + t + '\n;globalThis.__done=true;';
    const sb = {console: {log() {}, error() {}, warn() {}, info() {}},
      require: (n) => { throw new Error('Module not allowed: ' + n); }};
    vm.createContext(sb);
    vm.runInContext(code, sb, {timeout: 5000});
    const args = sb.__args || [], exp = sb.__exp || [];
    out.n_asserts = exp.length;
    for (let i = 0; i < exp.length; i++) {
      const a = args[Math.min(i, args.length - 1)] || [];
      out.calls.push(fn + '(' + a.join(',') + ')');
      out.expects.push(JSON.stringify(exp[i][1]));
    }
    if (exp.length === 0) out.error = 'no_assert_extracted';
  } catch (e) {
    out.error = (e && e.name ? e.name + ': ' : '') + String(e && e.message ? e.message : e);
    out.error_class = classify(out.error);
  }
  process.stdout.write(JSON.stringify(out));
});

function classify(err) {
  if (!err) return null;
  if (/SyntaxError/.test(err)) return 'SyntaxError';
  if (/ReferenceError/.test(err)) return 'ReferenceError';
  if (/TypeError/.test(err)) return 'TypeError';
  if (/RangeError|timed out|timeout/i.test(err)) return 'Timeout';
  return 'Other';
}
