/* Owner UI fixes: workspace pane default-open, folder+MCP icons at the far
 * right of the app bar, live header stats during generation, and the
 * toolLoop prose-retry for file-creation requests.
 * Run: node tests/web/ui_fix_test.mjs
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const web = (n) => readFileSync(path.join(here, '..', '..', 'web', n), 'utf8');
const app = web('app.js'), ws = web('ws_panel.js'), ext = web('ext.js');

let pass = 0, fail = 0;
function ok(cond, name, detail) {
  if (cond) { pass++; console.log('[ OK ] ' + name); }
  else { fail++; console.log('[FAIL] ' + name + (detail ? ' - ' + detail : '')); }
}

// Workspace pane: NEW conversation states default to open; a stored boolean
// choice (user closed it there) is preserved, only a missing flag defaults open.
ok(/s = \{ open: true, width: 340/.test(ws), 'ws_panel: new state defaults open:true');
ok(ws.includes("if (typeof s.open !== 'boolean') s.open = true;"), 'ws_panel: missing open flag defaults true');
ok(!ws.includes('open: false'), 'ws_panel: no closed-by-default state remains');

// App-bar icons: folder + MCP moved into the far-right cluster after the
// language switch (before the spacer), not after the Models button.
ok(ext.includes("bar.insertBefore(lang, spacer)"), 'ext: language switch moved into right cluster');
ok(ext.includes('bar.insertBefore(wsBtn, spacer)') && ext.includes('bar.insertBefore(mcpBtn, spacer)'),
  'ext: wsBtn+mcpBtn inserted in the right cluster');
ok(ext.indexOf('insertBefore(wsBtn, spacer)') < ext.indexOf('insertBefore(mcpBtn, spacer)'),
  'ext: order is folder then MCP');
ok(ext.includes("document.getElementById('lang')"), 'ext: anchored on the language switch');

// Header stats: while busy, a completed-requests count of zero reads
// "generating…", not "no requests yet"; each tool round also refreshes now.
ok(app.includes("tr.generating || tr.noReq"), 'app: pollMetrics shows generating while busy');
ok(app.includes("generating: 'generating…'"), 'app: EN generating string');
ok(app.includes("pollMetrics(); // refresh the app-bar stats"), 'app: tool round refreshes header stats');

// Tool loop: stronger ws instruction + one prose retry for file requests,
// then an honest nothing-was-written note (prose must not pretend success).
ok(app.includes('you MUST create each file with the ws_write tool'), 'app: wsRule is a MUST (EN)');
ok(app.includes('MUSIS kazdy subor vytvorit nastrojom ws_write'), 'app: wsRule is a MUST (SK)');
ok(app.includes('wantsFiles(lastUser)'), 'app: prose retry gated on wantsFiles');
ok(app.includes('Now use the ws_write tool: for every requested file call ws_write'), 'app: prose retry instruction');
ok(app.includes('The model answered in prose instead of calling ws_write; nothing was written'),
  'app: honest nothing-written note after failed retry');
ok(app.includes('The ws_write call failed:') && app.includes('Nothing was written. Call ws_write again'),
  'app: existing failed-write retry kept');

console.log('\n' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);
