/* Attachment planning (web/app.js ATTACH block) + wiring checks.
 * Run: node tests/web/attach_test.mjs
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const here = path.dirname(fileURLToPath(import.meta.url));
const src = readFileSync(path.join(here, '..', '..', 'web', 'app.js'), 'utf8');
const b = src.indexOf('// ATTACH-BEGIN');
const e = src.indexOf('// ATTACH-END');
if (b < 0 || e < b) { console.log('[FAIL] app.js is missing the ATTACH block'); process.exit(1); }
const ctx = vm.createContext({});
vm.runInContext(src.slice(b, e) + '\nglobalThis.att = { classifyAttach, planAttachments, ATTACH_MAX_FILE, ATTACH_MAX_TOTAL };', ctx);
const A = ctx.att;

let pass = 0, fail = 0;
function ok(cond, name, detail) {
  if (cond) { pass++; console.log('[ OK ] ' + name); }
  else { fail++; console.log('[FAIL] ' + name + (detail ? ' — ' + detail : '')); }
}

// classification
ok(A.classifyAttach('notes.txt', '') === 'text', 'txt is text');
ok(A.classifyAttach('README.md', 'text/markdown') === 'text', 'md is text');
ok(A.classifyAttach('data.json', 'application/json') === 'text', 'json is text');
ok(A.classifyAttach('main.py', '') === 'text', 'code ext is text');
ok(A.classifyAttach('noext', 'text/plain') === 'text', 'text/* type is text');
ok(A.classifyAttach('photo.png', 'image/png') === 'image', 'png is image');
ok(A.classifyAttach('blob.bin', 'application/octet-stream') === 'other', 'binary is other');

// text is actually included, fenced, with its filename
const p1 = A.planAttachments([{ name: 'hello.txt', type: 'text/plain', size: 5, text: 'hello world' }], false);
ok(p1.blocks.length === 1 && p1.blocks[0].includes('[attached file: hello.txt]'), 'text block header carries filename');
ok(p1.blocks[0].includes('```\nhello world\n```'), 'text content is fenced and included');
ok(p1.statuses[0] === 'text', 'text status');

// per-file cap: 128 KB, header says truncated
const big = 'x'.repeat(A.ATTACH_MAX_FILE + 5000);
const p2 = A.planAttachments([{ name: 'big.log', type: 'text/plain', size: big.length, text: big }], false);
ok(p2.blocks[0].includes('truncated to first ' + A.ATTACH_MAX_FILE + ' of ' + big.length), 'truncation stated in block header');
ok(p2.statuses[0] === 'text-truncated', 'truncated status for chip');

// total cap: 256 KB across files
const f1 = 'a'.repeat(200000), f2 = 'b'.repeat(200000);
const p3 = A.planAttachments([
  { name: 'a.txt', type: 'text/plain', size: f1.length, text: f1 },
  { name: 'b.txt', type: 'text/plain', size: f2.length, text: f2 }
], false);
const total = p3.blocks.join('').length;
ok(p3.statuses[1] === 'text-truncated', 'second file truncated at total cap', p3.statuses.join(','));
const fenced2 = p3.blocks[1].split('```\n')[1].split('\n```')[0];
ok(fenced2.length === A.ATTACH_MAX_TOTAL - A.ATTACH_MAX_FILE, 'total cap stops at 256 KB', String(fenced2.length));

// image without vision: NOT sent, no image part, honest label
const p4 = A.planAttachments([{ name: 'cat.png', type: 'image/png', size: 2048, dataUrl: 'data:image/png;base64,AAAA' }], false);
ok(p4.imageParts.length === 0, 'image-not-sent has no image_url part');
ok(p4.statuses[0] === 'image-not-sent', 'image-not-sent status');
ok(p4.blocks[0].includes('not sent - no vision tower (mmproj)'), 'image-not-sent label text');

// image with vision: base64 image_url part
const p5 = A.planAttachments([{ name: 'cat.png', type: 'image/png', size: 2048, dataUrl: 'data:image/png;base64,AAAA' }], true);
ok(p5.imageParts.length === 1 && p5.imageParts[0].type === 'image_url' &&
   p5.imageParts[0].image_url.url.startsWith('data:image/png;base64,'), 'vision image becomes image_url part');
ok(p5.statuses[0] === 'image', 'image sent status');

// other/binary: name+size only, labelled, content never included
const p6 = A.planAttachments([{ name: 'blob.bin', type: 'application/octet-stream', size: 4096, text: 'SECRET' }], false);
ok(p6.blocks[0].includes('blob.bin') && p6.blocks[0].includes('4.0 KB') && p6.blocks[0].includes('name and size only'), 'other file is name+size only');
ok(!p6.blocks[0].includes('SECRET'), 'other file content not included');

// wiring: browser reads text via FileReader UTF-8, vision from /v1/models
ok(src.includes('readAsText(f, \'UTF-8\')'), 'text read via FileReader UTF-8');
ok(src.includes("'/v1/models'") && src.includes('capabilities.vision'), 'vision capability checked on /v1/models');
ok(!src.includes("$('#attach').disabled"), 'attach button is never disabled');

console.log('\n' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);
