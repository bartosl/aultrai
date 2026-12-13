/* Tool-round sampling policy (web/app.js TOOL-POLICY block).
 * Run: node tests/web/tool_policy_test.mjs
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const here = path.dirname(fileURLToPath(import.meta.url));
const src = readFileSync(path.join(here, '..', '..', 'web', 'app.js'), 'utf8');
const b = src.indexOf('// TOOL-POLICY-BEGIN');
const e = src.indexOf('// TOOL-POLICY-END');
if (b < 0 || e < b) {
  console.log('[FAIL] app.js is missing the TOOL-POLICY block');
  process.exit(1);
}
const ctx = vm.createContext({});
vm.runInContext(src.slice(b, e) + '\nglobalThis.policy = { requestTemperature, answerTemperature, toolMaxTokens, wantsWebTools, wantsFiles, accumulateTurnMetrics };', ctx);
const p = ctx.policy;

let pass = 0, fail = 0;
function ok(cond, name, detail) {
  if (cond) { pass++; console.log('[ OK ] ' + name); }
  else { fail++; console.log('[FAIL] ' + name + (detail ? ' — ' + detail : '')); }
}

// A tool-carrying request must carry <= 0.3 even when the setting is 0.7.
const toolBody = {
  tools: [{ type: 'function', function: { name: 'ws_write' } }],
  temperature: p.requestTemperature(0.7, true),
  max_tokens: p.toolMaxTokens(50000)
};
ok(toolBody.temperature <= 0.3, 'tool request temperature <= 0.3', String(toolBody.temperature));
ok(toolBody.temperature === 0.3, 'tool request clamps 0.7 to 0.3', String(toolBody.temperature));
ok(toolBody.max_tokens === 50000, 'tool request max_tokens uses the user setting (server clamps to ctx)', String(toolBody.max_tokens));
ok(p.toolMaxTokens() === 50000, 'toolMaxTokens defaults to 50000');
ok(p.toolMaxTokens(250000) === 100000, 'toolMaxTokens caps at 100000');
ok(p.requestTemperature(0.2, true) === 0.2, 'tool request keeps a lower user temperature');

// The final answer (request without tools) uses the user's own setting.
const finalBody = { temperature: p.answerTemperature(0.7) };
ok(finalBody.temperature === 0.7, 'final answer uses the user temperature', String(finalBody.temperature));
ok(p.requestTemperature(0.55, false) === 0.55, 'non-tool request uses the setting');

// Web tools are sent only when the last user message plausibly needs them.
ok(p.wantsWebTools('open https://example.com and summarize') === true, 'web: URL');
ok(p.wantsWebTools('search for the latest Aultrai release') === true, 'web: search/latest');
ok(p.wantsWebTools('what time is it today?') === true, 'web: time/date');
ok(p.wantsWebTools('write a 3D snake game in one HTML file') === false, 'web: coding request stays local');
ok(p.wantsWebTools('build me a portfolio page') === false, 'web: app request stays local');
ok(p.wantsWebTools('dnes je aky datum?') === true, 'web: Slovak date words');

// File-creation requests (prose-retry gate in toolLoop): verb + artifact.
ok(p.wantsFiles('Hi pleas create me 3d snake game with modularity and nice looking stored in separate files in html format pleas') === true, "files: owner's snake prompt");
ok(p.wantsFiles('create a small HTML snake game in a single file game.html') === true, 'files: create + html/file');
ok(p.wantsFiles('Build me a portfolio page') === true, 'files: build + page');
ok(p.wantsFiles('vytvor mi hru v subore hra.html') === true, 'files: Slovak create + file');
ok(p.wantsFiles('what is html?') === false, 'files: plain question stays local');
ok(p.wantsFiles('write a poem about the sea') === false, 'files: write without artifact');
ok(p.wantsFiles('explain how a file system works') === false, 'files: no creation verb');
ok(p.wantsFiles('make me a sandwich') === false, 'files: make without artifact');
ok(p.wantsFiles('what is a file?') === false, 'files: file question stays local');
ok(p.wantsFiles('vysvetli mi ako funguju subory') === false, 'files: SK explain without verb');
ok(p.wantsFiles('kalkulacka je fajn') === false, 'files: SK noun without verb');

// Slovak diacritics are folded and common synonyms are recognised.
ok(p.wantsFiles('napíš mi hru v html') === true, 'files: SK napíš + artifact');
ok(p.wantsFiles('napíš báseň o mori') === false, 'files: SK napíš without artifact');
ok(p.wantsFiles('sprav mi kalkulačku') === true, 'files: SK sprav + kalkulacka');
ok(p.wantsFiles('spravíš mi hru?') === true, 'files: SK spravíš + hra');
ok(p.wantsFiles('pridaj súbor style.css') === true, 'files: SK pridaj + filename');
ok(p.wantsFiles('nakóduj hadíka v html') === true, 'files: SK nakóduj + hadik');
ok(p.wantsFiles('urob mi kalkulačku v html') === true, 'files: SK urob + kalkulacka');
ok(p.wantsFiles('postav mi webstránku') === true, 'files: SK postav + webstranka');
ok(p.wantsFiles('vyrob hadíka') === true, 'files: SK vyrob + hadik');
ok(p.wantsFiles('vytvor index.html a style.css') === true, 'files: explicit filenames');
ok(p.wantsFiles('create a small game in game.js') === true, 'files: explicit js filename');
ok(p.wantsFiles('pridaj tlačidlo') === false, 'files: SK add without artifact');

// Per-turn metrics accumulate across tool rounds (regression: bubble showed
// "2 tok" while the server generated 1558 tokens over the rounds).
let agg = null;
agg = p.accumulateTurnMetrics(agg, { prompt_tokens: 1200, gen_tokens: 1000 });
agg = p.accumulateTurnMetrics(agg, { prompt_tokens: 1400, gen_tokens: 558 });
ok(agg.gen_tokens === 1558, 'turn gen tokens sum across rounds', String(agg.gen_tokens));
ok(agg.prompt_tokens === 2600, 'turn prompt tokens sum across rounds', String(agg.prompt_tokens));
ok(agg.rounds === 2, 'round count accumulates', String(agg.rounds));
ok(p.accumulateTurnMetrics(null, { prompt_tokens: 10, gen_tokens: 2 }).gen_tokens === 2, 'fresh accumulator starts at zero');

console.log('\n' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);
