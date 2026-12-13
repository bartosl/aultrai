/* Agent-loop policy contract: round budget, no-progress guard, retry/dedupe,
 * workspace verification, context trimming and the scratchpad helpers.
 * Run: node tests/web/agent_loop_test.mjs
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const here = path.dirname(fileURLToPath(import.meta.url));
const src = readFileSync(path.join(here, '..', '..', 'web', 'agent_loop.js'), 'utf8');
const ctx = vm.createContext({});
vm.runInContext(src, ctx);
const A = ctx.AulAgent;

let pass = 0, fail = 0;
function ok(cond, name, detail) {
  if (cond) { pass++; console.log('[ OK ] ' + name); }
  else { fail++; console.log('[FAIL] ' + name + (detail ? ' — ' + detail : '')); }
}

// --- round budget ---------------------------------------------------------
ok(A.ROUND_BUDGET === 12, 'round budget is 12');
ok(A.agentNextAction({ round: 11, budget: 12 }) === 'continue', 'round 11 of 12 continues');
ok(A.agentNextAction({ round: 12, budget: 12 }) === 'finish', 'round budget exhausted finishes');

// --- no-progress guard ----------------------------------------------------
const fp = A.fingerprint('ws_write', '{"path":"a.html","content":"x"}', 'error');
ok(A.agentNextAction({ fingerprint: fp, lastFingerprint: fp, status: 'error', lastStatus: 'error' })
   === 'stop-no-progress', 'same call failing twice stops the loop');
ok(A.agentNextAction({ fingerprint: fp, lastFingerprint: fp, status: 'ok', lastStatus: 'ok' })
   !== 'stop-no-progress', 'a success never triggers the no-progress stop');
ok(A.agentNextAction({ fingerprint: fp, lastFingerprint: 'other', status: 'error', lastStatus: 'error' })
   === 'retry', 'a different failing call is retried');
// Success resets the fingerprint in the caller: after a reset, the next
// failure is a fresh first failure.
ok(A.agentNextAction({ fingerprint: fp, lastFingerprint: null, status: 'error', lastStatus: 'ok' })
   === 'retry', 'success reset gives the failure a fresh attempt');

// --- error retry vs success dedupe ----------------------------------------
// Fingerprints ignore JSON key order and whitespace, so a retried call is
// recognised as identical (and allowed after an error, blocked after success).
const f1 = A.fingerprint('ws_write', '{"path":"a.html","content":"x"}', 'error');
const f2 = A.fingerprint('ws_write', '{ "content":"x", "path":"a.html" }', 'error');
ok(f1 === f2, 'fingerprint normalises argument order');
ok(A.fingerprint('ws_write', '{"path":"a.html"}', 'error') !==
   A.fingerprint('ws_write', '{"path":"a.html"}', 'ok'), 'fingerprint includes the result status');
ok(A.normArgs('not json  at all') === 'not json at all', 'non-JSON arguments are whitespace-collapsed');

// --- workspace verification ----------------------------------------------
ok(A.agentNextAction({ noCall: true, wantsFiles: true, wroteThisTurn: false,
  workspaceHasFile: false, verifyRounds: 0 }) === 'verify',
  'empty workspace pushes a verification round');
ok(A.agentNextAction({ noCall: true, wantsFiles: true, wroteThisTurn: false,
  workspaceHasFile: true, verifyRounds: 0 }) === 'finish',
  'existing output finishes');
ok(A.agentNextAction({ noCall: true, wantsFiles: true, wroteThisTurn: true,
  workspaceHasFile: false, verifyRounds: 0 }) === 'finish',
  'a write this turn finishes');
ok(A.agentNextAction({ noCall: true, wantsFiles: true, wroteThisTurn: false,
  workspaceHasFile: false, verifyRounds: 2, maxVerify: 2 }) === 'finish',
  'verification is capped');
ok(A.agentNextAction({ noCall: true, wantsFiles: false }) === 'finish',
  'a plain question finishes without verification');

const conv = 'chats/abc';
ok(A.verifyWorkspace({ convDir: conv, entries: [], requested: [], wroteThisTurn: true }).ok === true,
  'verify: a write this turn passes');
ok(A.verifyWorkspace({ convDir: conv, requested: ['index.html'],
  entries: [{ path: 'chats/abc/index.html', dir: false }] }).ok === true,
  'verify: requested file found');
ok(A.verifyWorkspace({ convDir: conv, requested: ['index.html'],
  entries: [{ path: 'chats/abc/style.css', dir: false }] }).ok === false,
  'verify: only a different file fails');
const v = A.verifyWorkspace({ convDir: conv, requested: ['index.html', 'style.css'],
  entries: [{ path: 'chats/abc/index.html', dir: false }] });
ok(v.ok === false && v.missing.join(',') === 'style.css', 'verify: missing files are listed', JSON.stringify(v));
ok(A.verifyWorkspace({ convDir: conv, requested: [],
  entries: [{ path: 'chats/abc/.agent/PLAN.md', dir: false }] }).ok === false,
  'verify: the scratchpad alone is not output');
ok(A.verifyWorkspace({ convDir: conv, requested: ['index.html'],
  entries: [{ path: 'chats/abc/sub/index.html', dir: false }] }).ok === true,
  'verify: requested file found in a subfolder');

const req = A.requestedFiles('Create index.html and style.css, then a game in game.js');
ok(req.join(',') === 'index.html,style.css,game.js', 'requested filenames extracted', req.join(','));
ok(A.requestedFiles('index.html index.html').length === 1, 'requested filenames deduped');
ok(A.requestedFiles('make me a sandwich').length === 0, 'no filenames without extensions');

// --- context trimming -----------------------------------------------------
function toolMsg(text, condensed) {
  const m = { role: 'tool', tool_call_id: 't', content: text };
  Object.defineProperty(m, 'condensed', { value: condensed, enumerable: false });
  return m;
}
const long = 'x'.repeat(4000);
const msgs = [
  { role: 'system', content: 'system prompt' },
  { role: 'user', content: 'build the game' },
  toolMsg(long + '1', 'summary 1'),
  toolMsg(long + '2', 'summary 2'),
  toolMsg(long + '3', 'summary 3')
];
const replaced = A.trimMessages(msgs, { budget: 1024, ratio: 0.6, keepToolResults: 2 });
ok(replaced === 1, 'trim: only old tool results are condensed', String(replaced));
ok(msgs[0].content === 'system prompt', 'trim: system message kept');
ok(msgs[1].content === 'build the game', 'trim: last user message kept');
ok(msgs[2].content === 'summary 1', 'trim: oldest tool result condensed');
ok(msgs[3].content === long + '2' && msgs[4].content === long + '3', 'trim: last 2 tool results kept');
const noTrim = [{ role: 'system', content: 's' }, toolMsg(long, 'sum')];
ok(A.trimMessages(noTrim, { budget: 100000 }) === 0, 'trim: no-op under the budget');
ok(noTrim[1].content === long, 'trim: content untouched under the budget');
const noSummary = [{ role: 'system', content: 's' }, { role: 'tool', content: long },
                   toolMsg(long, 's2'), toolMsg(long, 's3')];
A.trimMessages(noSummary, { budget: 1024 });
ok(noSummary[1].content === long, 'trim: tool result without a stored summary is untouched');

// --- scratchpad -----------------------------------------------------------
ok(A.PLAN_ENABLED === true, 'scratchpad is on behind a single switch');
const header = A.planHeader('build a snake game');
ok(header.includes('build a snake game'), 'plan header records the request');
ok(A.planLine(3, ['ws_write', 'ws_list'], 'error') === 'round 3: tool ws_write, ws_list -> error',
  'plan line format', A.planLine(3, ['ws_write'], 'error'));
const plan = A.planHeader('r') + Array.from({ length: 20 }, (_, i) => 'line ' + i).join('\n');
const tail = A.planTail(plan, 15).split('\n');
ok(tail.length === 15 && tail[14] === 'line 19', 'plan tail keeps the last 15 lines');

// --- wiring in app.js -----------------------------------------------------
const app = readFileSync(path.join(here, '..', '..', 'web', 'app.js'), 'utf8');
ok(app.includes('const BUDGET = A ? A.ROUND_BUDGET : 12;'), 'app: round budget comes from the policy module');
ok(app.includes("seenTools.get(callKey) === 'ok'"), 'app: only successful calls are deduped');
ok(app.includes('stop-no-progress'), 'app: no-progress decision wired');
ok(app.includes("'/api/ws/list?path=' + encodeURIComponent(wsResolve(c, ''))"), 'app: verification lists the workspace');
ok(app.includes("wsResolve(c, '.agent/PLAN.md')"), 'app: scratchpad path wired');
ok(app.includes('agent round '), 'app: hint shows the agent round');
ok(app.includes('A.trimMessages(msgs'), 'app: context trimming wired');
ok(app.includes('lengthContinuationSent'), 'app: truncated ws_write continuation wired');

console.log('\n' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);
