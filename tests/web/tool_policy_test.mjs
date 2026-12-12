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
vm.runInContext(src.slice(b, e) + '\nglobalThis.policy = { requestTemperature, answerTemperature, toolMaxTokens, wantsWebTools };', ctx);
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

console.log('\n' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);
