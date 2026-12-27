/* Agent-loop policy for the web UI tool loop.
 *
 * The decisions (round budget, no-progress guard, retry/dedupe, workspace
 * verification, context trimming, scratchpad formatting) live here as pure
 * functions so they can be tested with node (tests/web/agent_loop_test.mjs).
 * app.js wires them to the network and the DOM.
 */
(function (root) {
  'use strict';

  // Fixed safety cap, deliberately not a user setting.
  const ROUND_BUDGET = 12;
  // How many times an empty workspace may push the loop back to the model.
  const VERIFY_ROUNDS = 2;
  // Agent scratchpad (chats/<id>/.agent/PLAN.md). One switch to disable it.
  const PLAN_ENABLED = true;
  const PLAN_TAIL = 15;
  // Context assembly: trim old tool results once msgs exceed this share of ctx.
  // Keeping the full prefix below this watermark preserves server-side prefix reuse.
  const CONTEXT_TRIM_RATIO = 0.8;
  const KEEP_TOOL_RESULTS = 2;
  // Rough browser-side estimate; no tokenizer is shipped with the UI.
  const CHARS_PER_TOKEN = 4;

  // Canonical argument text: JSON is key-sorted and whitespace collapsed so
  // semantically identical calls share one fingerprint.
  function normArgs(args) {
    let v = args;
    if (typeof v === 'string') {
      try { v = JSON.parse(v); } catch { return String(args).replace(/\s+/g, ' ').trim(); }
    }
    const walk = (x) => {
      if (Array.isArray(x)) return x.map(walk);
      if (x && typeof x === 'object') {
        const o = {};
        for (const k of Object.keys(x).sort()) o[k] = walk(x[k]);
        return o;
      }
      return x;
    };
    try { return JSON.stringify(walk(v)); } catch { return String(args); }
  }

  function fingerprint(name, args, status) {
    return String(name || 'tool') + '|' + normArgs(args) + '|' + (status === 'error' ? 'error' : 'ok');
  }

  // One decision point of the tool loop.
  // state: { noCall, round, budget, wantsFiles, wroteThisTurn, workspaceHasFile,
  //          verifyRounds, maxVerify, fingerprint, lastFingerprint, status, lastStatus }
  // -> 'continue' | 'retry' | 'verify' | 'finish' | 'stop-no-progress'
  function agentNextAction(state) {
    const s = state || {};
    const budget = s.budget == null ? ROUND_BUDGET : s.budget;
    const round = Number(s.round) || 0;
    const verifyRounds = Number(s.verifyRounds) || 0;
    const maxVerify = s.maxVerify == null ? VERIFY_ROUNDS : s.maxVerify;
    const status = s.status === 'error' ? 'error' : 'ok';
    const lastStatus = s.lastStatus === 'error' ? 'error' : 'ok';
    // Same call, same failure, twice in a row: a third attempt cannot help.
    if (s.fingerprint && s.fingerprint === s.lastFingerprint && status === 'error' && lastStatus === 'error')
      return 'stop-no-progress';
    if (s.noCall) {
      // A file request is not done until the workspace actually holds output.
      if (s.wantsFiles && !s.wroteThisTurn && !s.workspaceHasFile && verifyRounds < maxVerify)
        return 'verify';
      return 'finish';
    }
    if (round >= budget) return 'finish';
    if (status === 'error') return 'retry';
    return 'continue';
  }

  // Token estimate of the request messages (content only, chars/4).
  function estimateTokens(msgs) {
    let n = 0;
    for (const m of msgs || []) {
      const c = m && m.content;
      if (typeof c === 'string') n += c.length;
      else if (Array.isArray(c)) for (const p of c) n += (p && p.text ? p.text.length : 0);
    }
    return Math.ceil(n / CHARS_PER_TOKEN);
  }

  // Context assembly: when the transcript exceeds ~60% of the budget, replace
  // old tool results with the condensed summary stored on the message object
  // (never a new model call). System messages, the last user message and the
  // last 2 tool results are never touched; nothing is dropped.
  function trimMessages(msgs, opts) {
    const o = opts || {};
    const budget = Number(o.budget) > 0 ? Number(o.budget) : 32768;
    const ratio = Number(o.ratio) > 0 ? Number(o.ratio) : CONTEXT_TRIM_RATIO;
    const keep = o.keepToolResults == null ? KEEP_TOOL_RESULTS : Number(o.keepToolResults);
    const list = msgs || [];
    if (estimateTokens(list) <= budget * ratio) return 0;
    const toolIdx = [];
    for (let i = 0; i < list.length; i++) if (list[i] && list[i].role === 'tool') toolIdx.push(i);
    const protectedIdx = new Set(toolIdx.slice(-keep));
    let replaced = 0;
    for (const i of toolIdx) {
      if (protectedIdx.has(i)) continue;
      const m = list[i];
      if (typeof m.condensed !== 'string' || !m.condensed || m.condensed === m.content) continue;
      if (m.condensed.length < String(m.content || '').length) { m.content = m.condensed; replaced++; }
    }
    return replaced;
  }

  // Scratchpad -------------------------------------------------------------
  function planHeader(request) {
    return '# Agent plan\n\nRequest:\n' + String(request || '').slice(0, 2000) + '\n\nRounds:\n';
  }
  function planLine(round, tools, status) {
    const names = Array.isArray(tools) ? tools.join(', ') : String(tools || 'tool');
    return 'round ' + (Number(round) || 0) + ': tool ' + names + ' -> ' + (status === 'error' ? 'error' : 'ok');
  }
  function planTail(text, lines) {
    const n = Number(lines) > 0 ? Number(lines) : PLAN_TAIL;
    const all = String(text || '').replace(/\r\n/g, '\n').split('\n').filter(l => l.length > 0);
    return all.slice(-n).join('\n');
  }

  // Workspace verification -------------------------------------------------
  const FILE_RE = /[\w./\\-]+\.(?:html?|css|js|mjs|ts|tsx|jsx|py|json|md|txt|c|cc|cpp|h|hpp|cs|rs|go|sh|bat|ps1|xml|yaml|yml|svg|sql|lua|rb|php|vue)/gi;
  function requestedFiles(text) {
    const out = [];
    const seen = new Set();
    for (const f of String(text || '').match(FILE_RE) || []) {
      const p = f.replace(/\\/g, '/').replace(/^\.\//, '');
      const k = p.toLowerCase();
      if (seen.has(k)) continue;
      seen.add(k);
      out.push(p);
    }
    return out;
  }
  // entries: [{path, dir}] from /api/ws/list (relative to the workspace root).
  // convDir is chats/<id>; .agent/ holds the agent's own scratchpad and never
  // counts as the requested output.
  function verifyWorkspace(opts) {
    const o = opts || {};
    const convDir = String(o.convDir || '');
    const requested = Array.isArray(o.requested) ? o.requested : [];
    const entries = Array.isArray(o.entries) ? o.entries : [];
    const files = entries
      .filter(e => e && !e.dir && typeof e.path === 'string')
      .map(e => e.path)
      .filter(p => !(convDir && p.startsWith(convDir + '/.agent/')));
    if (o.wroteThisTurn) return { ok: true, written: true, found: requested.slice(), missing: [] };
    const found = [], missing = [];
    for (const r of requested) {
      const want = (convDir ? convDir + '/' + r : r).toLowerCase();
      const base = r.toLowerCase().split('/').pop();
      const hit = files.find(f => f.toLowerCase() === want || f.toLowerCase().split('/').pop() === base);
      if (hit) found.push(r); else missing.push(r);
    }
    if (requested.length && !missing.length) return { ok: true, written: false, found, missing };
    if (!requested.length && files.length) return { ok: true, written: false, found, missing };
    return { ok: false, written: false, found, missing };
  }

  root.AulAgent = {
    ROUND_BUDGET, VERIFY_ROUNDS, PLAN_ENABLED, PLAN_TAIL, CONTEXT_TRIM_RATIO, KEEP_TOOL_RESULTS,
    normArgs, fingerprint, agentNextAction, estimateTokens, trimMessages,
    planHeader, planLine, planTail, requestedFiles, verifyWorkspace
  };
})(typeof window !== 'undefined' ? window : globalThis);
