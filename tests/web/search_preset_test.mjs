/* Search-engine preset contract (server validation + UI pass-through).
 * Run: node tests/web/search_preset_test.mjs
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const app = readFileSync(path.join(here, '..', '..', 'web', 'app.js'), 'utf8');
const srv = readFileSync(path.join(here, '..', '..', 'src', 'server.cpp'), 'utf8');

let pass = 0, fail = 0;
function ok(cond, name, detail) {
  if (cond) { pass++; console.log('[ OK ] ' + name); }
  else { fail++; console.log('[FAIL] ' + name + (detail ? ' — ' + detail : '')); }
}

const allowed = ['ddg', 'mojeek', 'searxng', 'custom'];
for (const e of allowed) ok(srv.includes('"' + e + '"') || srv.includes("'" + e + "'") || app.includes("'" + e + "'"), 'engine listed: ' + e);
// No forbidden presets anywhere in the search wiring.
for (const bad of ['google', 'bing', 'startpage']) {
  const re = new RegExp('\\b' + bad + '\\b', 'i');
  ok(!re.test(app) && !re.test(srv), 'no ' + bad + ' preset');
}
// Server-side validation of unknown engines (incl. forbidden ones).
ok(srv.includes('allowed engines: ddg, mojeek, searxng, custom'), 'server 400 lists allowed engines');
ok(srv.includes('searxng base URL is not set'), 'server searxng missing-base error');
ok(srv.includes('{query}'), 'server custom {query} template handling');
// UI passes engine + per-engine settings through, behind tools.search.
ok(app.includes('&engine='), 'UI passes engine param');
ok(app.includes('searxng_url=') && app.includes('custom_url='), 'UI passes searxng/custom params');
ok(app.includes("t.search &&") && app.includes("name: 'web_search'"), 'web_search stays behind tools.search');

console.log('\n' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);
