/* Unit tests for the per-conversation workspace path mapping.
 * Run: node tests/web/ws_tools_test.mjs
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const here = path.dirname(fileURLToPath(import.meta.url));
const src = readFileSync(path.join(here, '..', '..', 'web', 'ws_sandbox.js'), 'utf8');
const ctx = vm.createContext({});
vm.runInContext(src, ctx);
const AulWs = ctx.AulWs;

let pass = 0, fail = 0;
function ok(cond, name) {
  if (cond) { pass++; console.log('[ OK ] ' + name); }
  else { fail++; console.log('[FAIL] ' + name); }
}
function throws(fn, name) {
  try { fn(); ok(false, name); } catch { ok(true, name); }
}

// conversation folder: <chats root>/<date-time id>/workspace
ok(AulWs.convDir('abc123') === 'abc123/workspace', 'convDir');
ok(AulWs.convDir('2026-12-24_06-15-42') === '2026-12-24_06-15-42/workspace', 'convDir date-time id');
throws(() => AulWs.convDir(''), 'reject empty conversation id');
throws(() => AulWs.convDir('../x'), 'reject conversation id traversal');
throws(() => AulWs.convDir('a/b'), 'reject conversation id separator');

// normalisation
ok(AulWs.resolve('abc', '') === 'abc/workspace', 'empty path is the workspace folder');
ok(AulWs.resolve('abc', './a.txt') === 'abc/workspace/a.txt', 'strip leading ./');
ok(AulWs.resolve('abc', 'sub/./x.txt') === 'abc/workspace/sub/x.txt', 'drop . segments');
ok(AulWs.resolve('abc', '/a.txt') === 'abc/workspace/a.txt', 'leading / stays inside');
ok(AulWs.resolve('abc', 'a\\b.txt') === 'abc/workspace/a/b.txt', 'backslashes normalised');

// traversal / absolute / prefixed paths are sanitised, never rejected and
// never allowed to escape the conversation workspace folder.
ok(AulWs.resolve('abc', '..') === 'abc/workspace', 'drop bare ..');
ok(AulWs.resolve('abc', '../x') === 'abc/workspace/x', 'drop ../ prefix');
ok(AulWs.resolve('abc', 'a/../../b') === 'abc/workspace/a/b', 'drop nested ..');
ok(AulWs.resolve('abc', 'a\\..\\b') === 'abc/workspace/a/b', 'drop backslash ..');
ok(AulWs.resolve('abc', 'C:/x') === 'abc/workspace/x', 'strip drive path');
ok(AulWs.resolve('abc', 'C:\\x') === 'abc/workspace/x', 'strip drive path with backslash');
ok(AulWs.resolve('abc', 'C:\\proj\\index.html') === 'abc/workspace/proj/index.html', 'strip drive + backslash path');
ok(AulWs.resolve('abc', '..\\..\\evil.txt') === 'abc/workspace/evil.txt', 'drop windows .. prefix');
ok(AulWs.resolve('abc', '/abs/a.js') === 'abc/workspace/abs/a.js', 'leading / abs stays inside');
ok(AulWs.resolve('abc', '//abs/a.js') === 'abc/workspace/abs/a.js', 'repeated leading slashes stay inside');

// a path that repeats the sandbox prefix is not nested twice
ok(AulWs.resolve('abc', 'abc/workspace/a.txt') === 'abc/workspace/a.txt', 'strip own <id>/workspace/ prefix');
ok(AulWs.resolve('abc', 'workspace/x.css') === 'abc/workspace/x.css', 'strip workspace/ prefix');
ok(AulWs.resolve('abc', 'workspace/workspace/x.css') === 'abc/workspace/x.css', 'collapse repeated workspace/ prefix');
ok(AulWs.resolve('abc', 'chats/abc/a.txt') === 'abc/workspace/a.txt', 'strip legacy chats/<id>/ prefix');
ok(AulWs.resolve('abc', 'chats/abc/chats/abc/index.html') === 'abc/workspace/index.html', 'collapse repeated chats/<id>/ prefix');
ok(AulWs.resolve('abc', 'chats/abc/workspace/app.js') === 'abc/workspace/app.js', 'collapse chats+workspace prefixes');

// the sanitised result can never leave the conversation workspace folder
for (const p of ['C:\\proj\\index.html', '..\\..\\evil.txt', '/abs/a.js',
                 'chats/abc/index.html', 'workspace/x.css', 'a/../../b']) {
  ok(AulWs.resolve('abc', p).startsWith('abc/workspace/') || AulWs.resolve('abc', p) === 'abc/workspace',
     'stays inside sandbox: ' + p);
}

// another conversation's prefix can never address that conversation
ok(AulWs.resolve('abc', 'chats/def/a.txt') === 'abc/workspace/chats/def/a.txt',
   'foreign chats/<id>/ prefix stays inside own folder');

// stale pre-workspace conversation id still resolves into its own folder
ok(AulWs.resolve('mxk3credvukwk', 'index.html') === 'mxk3credvukwk/workspace/index.html', 'stale conversation id resolves');
ok(AulWs.resolve('mxk3credvukwk', '') === 'mxk3credvukwk/workspace', 'stale conversation root folder');

// isolation between conversations
ok(AulWs.resolve('aaa', 'x') !== AulWs.resolve('bbb', 'x'), 'conversations map to different paths');
ok(AulWs.resolve('aaa', 'x').startsWith('aaa/workspace/') &&
   AulWs.resolve('bbb', 'x').startsWith('bbb/workspace/'), 'each path stays under its own folder');

// preview routing
ok(AulWs.kind('a/workspace/index.html') === 'html', 'kind html');
ok(AulWs.kind('a/game.HTM') === 'html', 'kind html is case-insensitive');
ok(AulWs.kind('a/logo.svg') === 'image', 'kind image');
ok(AulWs.kind('a/game.js') === 'text', 'kind text');
ok(AulWs.kind('a/blob.bin') === 'binary', 'kind binary');

console.log('\n' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);
