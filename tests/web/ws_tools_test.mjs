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

// conversation folder
ok(AulWs.convDir('abc123') === 'chats/abc123', 'convDir');
throws(() => AulWs.convDir(''), 'reject empty conversation id');
throws(() => AulWs.convDir('../x'), 'reject conversation id traversal');
throws(() => AulWs.convDir('a/b'), 'reject conversation id separator');

// normalisation
ok(AulWs.resolve('abc', '') === 'chats/abc', 'empty path is the conversation folder');
ok(AulWs.resolve('abc', './a.txt') === 'chats/abc/a.txt', 'strip leading ./');
ok(AulWs.resolve('abc', 'sub/./x.txt') === 'chats/abc/sub/x.txt', 'drop . segments');
ok(AulWs.resolve('abc', '/a.txt') === 'chats/abc/a.txt', 'leading / stays inside');
ok(AulWs.resolve('abc', 'a\\b.txt') === 'chats/abc/a/b.txt', 'backslashes normalised');

// traversal / absolute
throws(() => AulWs.resolve('abc', '..'), 'reject ..');
throws(() => AulWs.resolve('abc', '../x'), 'reject ../x');
throws(() => AulWs.resolve('abc', 'a/../../b'), 'reject nested ..');
throws(() => AulWs.resolve('abc', 'a\\..\\b'), 'reject backslash ..');
throws(() => AulWs.resolve('abc', 'C:/x'), 'reject drive path');
throws(() => AulWs.resolve('abc', 'C:\\x'), 'reject drive path with backslash');

// a path that repeats the sandbox prefix is not nested twice
ok(AulWs.resolve('abc', 'chats/abc/a.txt') === 'chats/abc/a.txt', 'strip own chats/<id>/ prefix');

// another conversation's prefix can never address that conversation
ok(AulWs.resolve('abc', 'chats/def/a.txt') === 'chats/abc/chats/def/a.txt',
   'foreign chats/<id>/ prefix stays inside own folder');

// stale pre-workspace conversation id still resolves into its own folder
ok(AulWs.resolve('mxk3credvukwk', 'index.html') === 'chats/mxk3credvukwk/index.html', 'stale conversation id resolves');
ok(AulWs.resolve('mxk3credvukwk', '') === 'chats/mxk3credvukwk', 'stale conversation root folder');

// isolation between conversations
ok(AulWs.resolve('aaa', 'x') !== AulWs.resolve('bbb', 'x'), 'conversations map to different paths');
ok(AulWs.resolve('aaa', 'x').startsWith('chats/aaa/') &&
   AulWs.resolve('bbb', 'x').startsWith('chats/bbb/'), 'each path stays under its own folder');

// preview routing
ok(AulWs.kind('chats/a/index.html') === 'html', 'kind html');
ok(AulWs.kind('a/game.HTM') === 'html', 'kind html is case-insensitive');
ok(AulWs.kind('a/logo.svg') === 'image', 'kind image');
ok(AulWs.kind('a/game.js') === 'text', 'kind text');
ok(AulWs.kind('a/blob.bin') === 'binary', 'kind binary');

console.log('\n' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);
