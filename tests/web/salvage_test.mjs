/* Prose-salvage contract: fenced code blocks from a prose reply become real
 * workspace files, with filename hints and language defaults.
 * Run: node tests/web/salvage_test.mjs
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const here = path.dirname(fileURLToPath(import.meta.url));
const app = readFileSync(path.join(here, '..', '..', 'web', 'app.js'), 'utf8');

const b = app.indexOf('// SALVAGE-BEGIN');
const e = app.indexOf('// SALVAGE-END');
if (b < 0 || e < b) {
  console.log('[FAIL] app.js is missing the SALVAGE block');
  process.exit(1);
}
const ctx = vm.createContext({});
vm.runInContext(app.slice(b, e) + '\nglobalThis.salvage = { extractCodeFiles, FENCE_LANG_DEFAULT };', ctx);
const X = ctx.salvage;

let pass = 0, fail = 0;
function ok(cond, name, detail) {
  if (cond) { pass++; console.log('[ OK ] ' + name); }
  else { fail++; console.log('[FAIL] ' + name + (detail ? ' — ' + detail : '')); }
}
const fence = (info, body) => '```' + info + '\n' + body + '```';

// path= hint in the info string.
let files = X.extractCodeFiles(fence('html path=index.html', '<h1>hi</h1>\n'));
ok(files.length === 1 && files[0].path === 'index.html', 'info path= hint');
ok(files[0].content === '<h1>hi</h1>\n', 'content preserved exactly');

// // file: first line.
files = X.extractCodeFiles(fence('js', '// file: game.js\nconsole.log(1);\n'));
ok(files.length === 1 && files[0].path === 'game.js', 'first-line // file: hint');

// /* file: first line.
files = X.extractCodeFiles(fence('css', '/* file: app.css */\nbody{}\n'));
ok(files.length === 1 && files[0].path === 'app.css', 'first-line /* file: hint');

// <!-- index.html --> first line.
files = X.extractCodeFiles(fence('html', '<!-- index.html -->\n<p>x</p>'));
ok(files.length === 1 && files[0].path === 'index.html', 'HTML comment filename hint');

// A nearby "filename:" line before the fence.
files = X.extractCodeFiles('Vytvor subory.\nfilename: style.css\n\n' + fence('css', 'body{}\n'));
ok(files.length === 1 && files[0].path === 'style.css', 'nearby filename: hint');

// No hint: infer from the fence language.
ok(X.extractCodeFiles(fence('html', '<p>x</p>'))[0].path === 'index.html', 'html default index.html');
ok(X.extractCodeFiles(fence('javascript', '1;'))[0].path === 'game.js', 'javascript default game.js');
ok(X.extractCodeFiles(fence('js', '1;'))[0].path === 'game.js', 'js default game.js');
ok(X.extractCodeFiles(fence('css', 'body{}'))[0].path === 'style.css', 'css default style.css');

// Ambiguous duplicate defaults are skipped, not overwritten.
files = X.extractCodeFiles(fence('html', '<p>a</p>') + '\n' + fence('html', '<p>b</p>'));
ok(files.length === 1, 'duplicate lang without hint writes one file');

// Unknown language / no hint is not guessed.
ok(X.extractCodeFiles(fence('brainfuck', '+++')).length === 0, 'unknown language is skipped');

// Multiple hinted fences all survive.
files = X.extractCodeFiles(
  fence('html path=index.html', '<link rel="stylesheet" href="style.css">') + '\n' +
  fence('css path=style.css', 'body{}') + '\n' +
  fence('js path=game.js', '1;'));
ok(files.length === 3, 'three hinted files recovered', String(files.length));
ok(files.map(f => f.path).join(',') === 'index.html,style.css,game.js', 'hinted paths in order');

// Wiring: the shell writes recovered files through the same ws route, keeps
// the chat text, records trace/note and never salvages after a real write.
ok(app.includes("'/api/ws/file?path=' + encodeURIComponent(full)"), 'salvage uses the ws file route');
ok(app.includes('body: f.content'), 'salvage PUTs the exact fence content');
ok(app.includes("name: 'ws_write (salvaged)'"), 'salvage records a toolTrace entry');
ok(/salvaged into chats\/'.*convIdOf\(c\)/.test(app) || app.includes("salvaged into chats/'"), 'salvage sets assistant.wsNote');
ok(app.includes('notifyWsChanged(full)'), 'salvage notifies the workspace pane');
ok(app.includes('const fileReq = hasWs && wantsFiles(lastUser) && !(assistant.wsWrites > 0)'),
   'salvage is skipped when ws_write already wrote files');
ok(app.includes('!salvageTried'), 'salvage runs at most once per turn');

console.log('\n' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);
