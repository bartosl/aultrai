/* Aultrai tools panel: server profile sync, workspace files and MCP servers.
 * Loaded after app.js. Vanilla JS; all UI is built here so no CSS/HTML edits
 * are needed beyond the single script tag.
 */
(() => {
  'use strict';
  // Conversations live in <exe_dir>/chats/<date-time>/ on the server now;
  // the profile only syncs preferences.
  const PROFILE_KEYS = ['aultrai_web_settings_v1', 'aultrai_web_paths_v1', 'aultrai_reason_v1', 'aultrai_side_collapsed_v1'];
  const APPLIED = 'aultrai_profile_applied';
  const TEXT_EXT = /\.(txt|md|markdown|json|jsonc|js|mjs|cjs|ts|tsx|jsx|css|scss|html?|xml|svg|ya?ml|toml|ini|cfg|conf|c|cc|cpp|cxx|h|hpp|cs|rs|go|py|sh|bash|bat|ps1|log|csv|sql|vue|lua|rb|php|swift|kt)$/i;
  const $ = (s, r) => (r || document).querySelector(s);
  const esc = (window.AulRender && window.AulRender.esc) || ((s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])));
  const enc = encodeURIComponent;
  let profile = null, profileBad = false, lastPushed = null, chain = Promise.resolve();
  let wsPath = '', wsRoot = '', wsUsage = 0, wsTrash = false;
  let mcpTools = [], editingId = null;

  function enqueue(fn) { const p = chain.then(fn, () => fn()); chain = p.catch(() => {}); return p; }
  function unsupported(e) { return !!(e && e.unsupported); }
  function mcpError(e) {
    if (e && e.status === 403) return 'MCP is disabled for this bind; restart with --allow-mcp or use localhost';
    return unsupported(e) ? 'server build does not support this yet' : ((e && e.message) || String(e));
  }
  function has(o, k) { return Object.prototype.hasOwnProperty.call(o, k); }
  function apiRoot() {
    let s = {};
    try { s = JSON.parse(localStorage.getItem('aultrai_web_settings_v1') || '{}') || {}; } catch (e) {}
    let raw = s.api || ((location.protocol === 'http:' || location.protocol === 'https:') ? location.origin : 'http://127.0.0.1:8080');
    raw = String(raw).replace(/\/+$/, '');
    if (/\/v1$/.test(raw)) raw = raw.slice(0, -3);
    return raw;
  }
  async function req(path, opts) {
    let r;
    try { r = await fetch(apiRoot() + path, opts || {}); } catch (e) { throw new Error('Waiting for server…'); }
    if (r.status === 404 || r.status === 405) { const e = new Error('server build does not support this yet'); e.unsupported = true; throw e; }
    return r;
  }
  async function errText(r) {
    try {
      const t = await r.text();
      try { const j = JSON.parse(t); if (j && j.error) return j.error; } catch (e) {}
      return t || ('HTTP ' + r.status);
    } catch (e) { return 'HTTP ' + r.status; }
  }
  async function getJSON(path, opts) {
    const r = await req(path, Object.assign({ cache: 'no-store' }, opts || {}));
    if (!r.ok) { const e = new Error(await errText(r)); e.status = r.status; throw e; }
    return r.json();
  }
  function toast(msg, bad) {
    const el = $('#toast');
    if (!el) return;
    el.textContent = msg; el.classList.toggle('bad', !!bad); el.classList.add('show');
    clearTimeout(toast._t); toast._t = setTimeout(() => el.classList.remove('show'), 2800);
  }

  /* ------------------------------------------------------------- profile */
  function status(mode, note) {
    const el = $('#extProfile');
    if (!el) return;
    const labels = { saved: 'Profile: saved', syncing: 'Profile: syncing…', offline: 'Profile: offline', off: 'Profile: not available' };
    el.textContent = labels[mode] || ('Profile: ' + mode); el.dataset.mode = mode; el.title = note || '';
  }
  function snapshot() {
    const o = {};
    for (const k of PROFILE_KEYS) {
      const raw = localStorage.getItem(k);
      if (raw == null) continue;
      try { o[k] = JSON.parse(raw); } catch (e) {}
    }
    return o;
  }
  function subset(j) { const p = {}; for (const k of PROFILE_KEYS) if (has(j, k)) p[k] = j[k]; return p; }
  function applyProfile(j) {
    let changed = false;
    for (const k of PROFILE_KEYS) if (has(j, k) && localStorage.getItem(k) !== JSON.stringify(j[k])) changed = true;
    if (!changed) return false;
    for (const k of PROFILE_KEYS) if (has(j, k)) localStorage.setItem(k, JSON.stringify(j[k]));
    if (!sessionStorage.getItem(APPLIED)) { sessionStorage.setItem(APPLIED, '1'); location.reload(); return true; }
    return false;
  }
  async function ensureProfile(force) {
    if (profile && !force) return profile;
    const r = await req('/api/profile', { cache: 'no-store' });
    if (!r.ok) throw new Error(await errText(r));
    const j = await r.json();
    if (!j || typeof j !== 'object') throw new Error('bad profile');
    profile = j; profileBad = false;
    return j;
  }
  async function initProfile() {
    try {
      const j = await ensureProfile();
      if (applyProfile(j)) return;
      lastPushed = JSON.stringify(subset(j)); status('saved');
      if (JSON.stringify(snapshot()) !== lastPushed) push();
    } catch (e) { status(unsupported(e) ? 'off' : 'offline', e.message); }
    setInterval(() => push(), 5000);
    document.addEventListener('visibilitychange', () => push());
    window.addEventListener('beforeunload', () => push(true));
  }
  async function push(keepalive) {
    if (profileBad) return;
    const snap = snapshot(), str = JSON.stringify(snap);
    if (str === lastPushed) return;
    status('syncing');
    try {
      await enqueue(async () => {
        if (!profile) await ensureProfile();
        for (let attempt = 0; attempt < 2; attempt++) {
          const doc = Object.assign({}, profile, snap);
          const r = await req('/api/profile', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(doc), keepalive: !!keepalive });
          if (r.status === 409) { await ensureProfile(true); continue; }
          if (!r.ok) throw new Error(await errText(r));
          const j = await r.json().catch(() => ({}));
          doc.rev = (j && j.rev != null) ? j.rev : ((Number(doc.rev) || 0) + 1);
          profile = doc; lastPushed = str; status('saved'); return;
        }
        throw new Error('profile revision conflict');
      });
    } catch (e) {
      if (unsupported(e)) { profileBad = true; status('off', e.message); } else status('offline', e.message);
    }
  }
  function mutateProfile(fn) {
    return enqueue(async () => {
      for (let attempt = 0; attempt < 2; attempt++) {
        await ensureProfile(true);
        const doc = JSON.parse(JSON.stringify(profile));
        fn(doc);
        const r = await req('/api/profile', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(doc) });
        if (r.status === 409) continue;
        if (!r.ok) throw new Error(await errText(r));
        const j = await r.json().catch(() => ({}));
        doc.rev = (j && j.rev != null) ? j.rev : ((Number(doc.rev) || 0) + 1);
        profile = doc;
        return doc;
      }
      throw new Error('profile revision conflict — try again');
    });
  }

  /* ----------------------------------------------------------------- CSS */
  function injectCSS() {
    if ($('#extStyle')) return;
    const s = document.createElement('style');
    s.id = 'extStyle';
    s.textContent = `
#toolsBtn{display:inline-flex;align-items:center;justify-content:center;padding:5px 8px} #toolsBtn svg{display:block}
.ext-modal{position:fixed;inset:0;z-index:70;background:rgba(9,14,20,.38);backdrop-filter:blur(6px);display:none;place-items:center;padding:20px;opacity:0;transition:opacity .18s ease,display .18s allow-discrete} .ext-modal.open{display:grid;opacity:1} @starting-style{.ext-modal.open{opacity:0}} .ext-modal.open .ext-sheet{opacity:1;transform:none} @starting-style{.ext-modal.open .ext-sheet{opacity:0;transform:translateY(10px) scale(.985)}} .ext-on-top{z-index:80}
.ext-sheet{width:min(920px,97vw);max-height:92vh;display:flex;flex-direction:column;background:var(--panel);color:var(--ink);border-radius:20px;box-shadow:0 30px 80px rgba(9,14,20,.3);padding:18px 20px;overflow:hidden;opacity:0;transform:translateY(10px) scale(.985);transition:opacity .18s ease,transform .2s cubic-bezier(.2,.8,.2,1)}
.ext-head{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;margin-bottom:12px} .ext-head h2{margin:0;font-size:19px;letter-spacing:-.02em} .ext-head p{margin:4px 0 0;color:var(--muted);font-size:12px}
.ext-head-right{display:flex;align-items:center;gap:10px;flex:none} .ext-x{border:0;background:transparent;color:var(--muted);font-size:24px;line-height:1;cursor:pointer;padding:0 4px}
.ext-tabs{display:flex;gap:6px;border-bottom:1px solid var(--line);margin-bottom:12px} .ext-tab{border:0;background:transparent;color:var(--muted);font-weight:700;font-size:13px;padding:9px 12px;cursor:pointer;border-bottom:2px solid transparent;margin-bottom:-1px} .ext-tab.active{color:var(--accent);border-bottom-color:var(--accent)}
.ext-body{overflow:auto;min-height:0} .ext-profile{font-size:11.5px;font-weight:700;color:var(--muted);white-space:nowrap} .ext-profile[data-mode=saved]{color:var(--ok)} .ext-profile[data-mode=offline],.ext-profile[data-mode=off]{color:var(--danger)}
.ext-row{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px} .ext-grow{flex:1}
.ext-btn{border:1px solid var(--line-2);border-radius:10px;padding:7px 11px;background:var(--panel-2);color:var(--ink-2);font-weight:600;font-size:12px;cursor:pointer;white-space:nowrap} .ext-btn:hover{border-color:var(--accent);color:var(--accent)} .ext-primary{border:0;background:var(--accent);color:#fff} .ext-primary:hover{color:#fff;filter:brightness(1.08)}
.ext-usage{font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums} .ext-crumbs{display:flex;align-items:center;gap:5px;flex-wrap:wrap;margin-bottom:10px;font-size:12.5px} .ext-crumbs button{border:0;background:transparent;color:var(--accent);cursor:pointer;padding:2px 3px;font:inherit} .ext-crumbs span{color:var(--muted)}
.ext-table-wrap{border:1px solid var(--line);border-radius:12px;overflow:auto;max-height:48vh;background:var(--panel-2)} .ext-table{width:100%;border-collapse:collapse;font-size:12.5px} .ext-table th{position:sticky;top:0;background:var(--panel-2);text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.04em} .ext-table td{padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top} .ext-table tr:last-child td{border-bottom:0}
.ext-link{border:0;background:transparent;color:var(--accent);cursor:pointer;padding:0;font:inherit;text-align:left} .ext-link:hover{text-decoration:underline} .ext-ops{white-space:nowrap;text-align:right} .ext-ops .ext-link{margin-left:8px;color:var(--muted);font-size:11.5px} .ext-ops .ext-link:hover{color:var(--accent)}
.ext-size{color:var(--muted);white-space:nowrap;font-variant-numeric:tabular-nums} .ext-sub{font-size:10.5px;color:var(--muted)} .ext-badge{display:inline-block;font-size:10px;padding:2px 6px;border-radius:10px;background:var(--danger);color:#fff;margin-left:4px} .ext-mono{font-family:var(--mono);font-size:11.5px;word-break:break-all} .ext-err{color:var(--danger);font-size:11px;margin-top:2px}
.ext-empty,.ext-note{padding:12px;color:var(--muted);font-size:12.5px} .ext-note.bad{color:var(--danger)} .ext-note[hidden]{display:none}
.ext-form{border:1px solid var(--line);border-radius:12px;padding:12px;margin-bottom:12px;background:var(--panel-2)} .ext-form-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.ext-field{display:flex;flex-direction:column;gap:4px;font-size:11px;color:var(--muted)} .ext-field input,.ext-field textarea,.ext-field select{border:1px solid var(--line-2);border-radius:9px;padding:7px 9px;background:var(--panel);color:var(--ink);font:12.5px var(--mono)} .ext-field textarea{resize:vertical;min-height:38px}
.ext-switch{display:flex;align-items:center;gap:7px;font-size:12px;color:var(--ink-2);padding:7px 0} .ext-actions{display:flex;justify-content:flex-end;gap:8px;margin-top:10px}
.ext-section{border:1px solid var(--line);border-radius:12px;padding:10px 12px;margin-top:12px} .ext-section-head{display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:8px}
.ext-tool{font-size:12px;padding:5px 0;border-bottom:1px solid var(--line)} .ext-tool:last-child{border-bottom:0} .ext-tool details{margin-top:2px} .ext-tool summary{cursor:pointer;color:var(--muted);font-size:11px}
.ext-pre{margin:6px 0 0;padding:8px;border-radius:8px;background:var(--code-bg);border:1px solid var(--code-border);font:11px/1.45 var(--mono);white-space:pre-wrap;word-break:break-word;max-height:34vh;overflow:auto}
.ext-call-form{margin-top:10px;display:flex;flex-direction:column;gap:8px} .ext-file{height:86vh} .ext-file textarea{flex:1;width:100%;margin-top:6px;border:1px solid var(--line-2);border-radius:10px;padding:10px;background:var(--panel-2);color:var(--ink);font:12.5px/1.5 var(--mono);resize:none;min-height:0}
`;
    document.head.appendChild(s);
  }

  /* ------------------------------------------------------------- shell UI */
  function toolButton(id, labelKey, en, sk, svg, onClick) {
    const b = document.createElement('button');
    b.id = id; b.type = 'button'; b.className = 'icon-btn appbar-tool';
    b.setAttribute('aria-pressed', 'false');
    const label = readSettings().lang === 'sk' ? sk : en;
    b.title = label; b.setAttribute('aria-label', label);
    b.dataset.i18nTitle = labelKey; b.dataset.i18nAria = labelKey;
    b.innerHTML = svg;
    b.onclick = onClick;
    return b;
  }
  const FOLDER_SVG = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<path d="M3.5 7.5h5.8l1.7 2h9.5v9.1a1.6 1.6 0 0 1-1.6 1.6H5.1a1.6 1.6 0 0 1-1.6-1.6z"/></svg>';
  const MCP_SVG = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<rect x="4" y="4" width="16" height="5" rx="1.6"/><rect x="4" y="10.5" width="16" height="5" rx="1.6"/>' +
    '<rect x="4" y="17" width="16" height="3.5" rx="1.6"/><path d="M7.2 6.5h.01M7.2 13h.01"/></svg>';
  function syncMcpPressed() {
    const b = document.getElementById('mcpBtn'); if (!b) return;
    const m = $('#extModal');
    const tab = document.querySelector('#extModal .ext-tab.active');
    b.setAttribute('aria-pressed', m && m.classList.contains('open') && tab && tab.dataset.tab === 'mcp' ? 'true' : 'false');
  }
  function buildUI() {
    if ($('#toolsBtn') || $('#wsBtn')) return;
    injectCSS();
    const bar = $('.appbar');
    const models = document.getElementById('modelsBtn');
    const wsBtn = toolButton('wsBtn', 'workspace', 'Workspace', 'Pracovný priestor', FOLDER_SVG,
      () => { try { window.dispatchEvent(new CustomEvent('aultrai:ws-toggle')); } catch (e) {} });
    const mcpBtn = toolButton('mcpBtn', 'mcp', 'MCP', 'MCP', MCP_SVG, () => {
      const m = $('#extModal');
      const tab = document.querySelector('#extModal .ext-tab.active');
      if (m && m.classList.contains('open') && tab && tab.dataset.tab === 'mcp') closePanel();
      else openPanel('mcp');
    });
    // Far right of the app bar, after the language switch (owner request):
    // ... language, folder (workspace), MCP -- not next to Models. Move the
    // language switch into the right-hand cluster (before the flex spacer)
    // so the whole group sits at the edge; its buttons keep their handlers.
    const lang = document.getElementById('lang');
    const theme = document.getElementById('theme');
    const spacer = bar ? bar.querySelector('.spacer') : null;
    if (lang && spacer && lang.parentNode === bar) {
      bar.insertBefore(lang, spacer);
      if (theme && theme.parentNode === bar) bar.insertBefore(theme, spacer);
      bar.insertBefore(wsBtn, spacer);
      bar.insertBefore(mcpBtn, spacer);
    } else if (lang && lang.parentNode) {
      lang.parentNode.insertBefore(wsBtn, lang.nextSibling);
      lang.parentNode.insertBefore(mcpBtn, wsBtn.nextSibling);
      if (theme && theme.parentNode) theme.parentNode.insertBefore(theme, lang.nextSibling);
    } else if (models && models.parentNode) {
      models.parentNode.insertBefore(wsBtn, models.nextSibling);
      models.parentNode.insertBefore(mcpBtn, wsBtn.nextSibling);
    } else if (bar) { bar.appendChild(wsBtn); bar.appendChild(mcpBtn); }
    const modal = document.createElement('div'); modal.id = 'extModal'; modal.className = 'ext-modal';
    modal.innerHTML =
      '<div class="ext-sheet" role="dialog" aria-modal="true" aria-label="Workspace and MCP tools">' +
      '<div class="ext-head"><div><h2>Tools</h2><p>Workspace files and MCP servers. The server profile is the source of truth; MCP servers live in mcp.json on the server.</p></div>' +
      '<div class="ext-head-right"><span id="extProfile" class="ext-profile">Profile: …</span><button type="button" class="ext-x" id="extClose" aria-label="Close">×</button></div></div>' +
      '<div class="ext-tabs"><button type="button" class="ext-tab active" data-tab="workspace">Workspace</button><button type="button" class="ext-tab" data-tab="mcp">MCP</button></div>' +
      '<div class="ext-body" id="extBody"></div></div>';
    document.body.appendChild(modal);
    $('#extClose').onclick = closePanel;
    modal.addEventListener('click', (e) => { if (e.target === modal) closePanel(); });
    modal.querySelectorAll('.ext-tab').forEach((b) => { b.onclick = () => setTab(b.dataset.tab); });
    document.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape') return;
      const file = $('#extFileModal');
      if (file && file.classList.contains('open')) { closeFile(); return; }
      if (modal.classList.contains('open')) closePanel();
    });
  }
  function openPanel(tab) { $('#extModal').classList.add('open'); setTab(tab || 'workspace'); }
  function closePanel() { const m = $('#extModal'); if (m) m.classList.remove('open'); syncMcpPressed(); }
  function setTab(name) {
    document.querySelectorAll('#extModal .ext-tab').forEach((b) => b.classList.toggle('active', b.dataset.tab === name));
    if (name === 'mcp') renderMcp(); else renderWorkspace();
    syncMcpPressed();
  }

  /* ------------------------------------------------------------ workspace */
  function fmtBytes(n) {
    n = Number(n) || 0;
    const u = ['B', 'KB', 'MB', 'GB', 'TB'];
    let i = 0;
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return (i ? n.toFixed(1) : Math.round(n)) + ' ' + u[i];
  }
  function wsJoin(p, name) { return p ? p + '/' + name : name; }
  function baseName(p) { return String(p || '').replace(/[\\/]+$/, '').split(/[\\/]/).pop(); }
  function wsNote(msg, bad) {
    const n = $('#wsNote'); if (!n) return;
    n.hidden = !msg; n.textContent = msg || ''; n.classList.toggle('bad', !!bad);
  }
  function readSettings() {
    try { return JSON.parse(localStorage.getItem('aultrai_web_settings_v1') || '{}') || {}; }
    catch (e) { return {}; }
  }
  function setFilesTool(on) {
    // Same key app.js saves; the event keeps the in-memory settings live.
    const s = readSettings();
    s.tools = Object.assign({}, s.tools || {}, { files: !!on });
    localStorage.setItem('aultrai_web_settings_v1', JSON.stringify(s));
    try { window.dispatchEvent(new CustomEvent('aultrai:settings-changed')); } catch (e) {}
    toast(on ? 'Model file tools on' : 'Model file tools off');
  }
  function renderWorkspace() {
    const b = $('#extBody');
    const st = readSettings();
    const filesOn = !(st.tools && st.tools.files === false);
    b.innerHTML =
      '<label class="ext-switch"><input type="checkbox" id="wsToolFiles"' + (filesOn ? ' checked' : '') + '> Files (workspace) - the model can list, read and write inside the conversation workspace folder only</label>' +
      '<div class="ext-row"><span class="ext-usage" id="wsUsage">Usage: …</span><span class="ext-grow"></span>' +
      '<button class="ext-btn" id="wsMkdir">New folder</button><button class="ext-btn" id="wsUploadBtn">Upload</button>' +
      '<button class="ext-btn" id="wsZip">Download ZIP</button><button class="ext-btn" id="wsTrash">Trash</button>' +
      '<input type="file" id="wsFile" hidden></div>' +
      '<div class="ext-crumbs" id="wsCrumbs"></div><div class="ext-note" id="wsNote" hidden></div>' +
      '<div class="ext-table-wrap" id="wsTable"></div>';
    $('#wsToolFiles').onchange = (e) => setFilesTool(e.target.checked);
    $('#wsMkdir').onclick = wsMkdir; $('#wsUploadBtn').onclick = () => $('#wsFile').click();
    $('#wsFile').onchange = (e) => wsUpload(e.target.files && e.target.files[0]);
    $('#wsZip').onclick = wsZip;
    $('#wsTrash').onclick = () => { wsTrash = !wsTrash; if (wsTrash) loadTrash(); else wsLoad(wsPath); };
    wsTrash = false; wsLoad(wsPath || '');
  }
  async function wsLoad(path) {
    wsNote('');
    try {
      const j = await getJSON('/api/ws/list?path=' + enc(path || ''));
      wsPath = path || ''; wsRoot = j.root || wsRoot; wsUsage = j.usage || 0; wsTrash = false;
      const u = $('#wsUsage'); if (u) u.textContent = 'Usage: ' + fmtBytes(wsUsage);
      renderCrumbs(); renderEntries(j.entries || []);
    } catch (e) {
      wsNote(unsupported(e) ? 'server build does not support this yet' : e.message, true);
      const t = $('#wsTable'); if (t) t.innerHTML = '';
    }
  }
  function renderCrumbs() {
    const c = $('#wsCrumbs'); if (!c) return;
    const parts = (wsPath || '').split('/').filter(Boolean);
    let html = '<button data-p="">' + esc(baseName(wsRoot) || 'workspace') + '</button>', acc = '';
    parts.forEach((p) => { acc = acc ? acc + '/' + p : p; html += '<span>/</span><button data-p="' + esc(acc) + '">' + esc(p) + '</button>'; });
    c.innerHTML = html;
    c.querySelectorAll('button').forEach((b) => { b.onclick = () => wsLoad(b.dataset.p || ''); });
  }
  function renderEntries(entries) {
    const t = $('#wsTable'); if (!t) return;
    if (!entries.length) { t.innerHTML = '<div class="ext-empty">This folder is empty.</div>'; return; }
    const rows = entries.slice().sort((a, b) => (a.dir !== b.dir) ? (a.dir ? -1 : 1) : String(a.path).localeCompare(String(b.path)));
    t.innerHTML = '<table class="ext-table"><thead><tr><th></th><th>Path</th><th>Size</th><th></th></tr></thead><tbody>' +
      rows.map((e) => {
        const rel = wsPath && String(e.path).startsWith(wsPath + '/') ? e.path.slice(wsPath.length + 1) : e.path;
        return '<tr><td>' + (e.dir ? '📁' : '📄') + '</td><td><button class="ext-link" data-open="' + esc(e.path) + '" data-dir="' + (e.dir ? '1' : '0') + '">' + esc(rel) + '</button></td>' +
          '<td class="ext-size">' + (e.dir ? '—' : fmtBytes(e.size)) + '</td><td class="ext-ops"><button class="ext-link" data-del="' + esc(e.path) + '">Delete</button></td></tr>';
      }).join('') + '</tbody></table>';
    t.querySelectorAll('[data-open]').forEach((b) => { b.onclick = () => (b.dataset.dir === '1' ? wsLoad(b.dataset.open) : openFile(b.dataset.open)); });
    t.querySelectorAll('[data-del]').forEach((b) => { b.onclick = () => wsDelete(b.dataset.del); });
  }
  async function wsMkdir() {
    const name = prompt('New folder name:', 'folder');
    if (!name || !name.trim()) return;
    try {
      const r = await req('/api/ws/mkdir?path=' + enc(wsJoin(wsPath, name.trim())), { method: 'POST' });
      if (!r.ok) throw new Error(await errText(r));
      toast('Folder created'); wsLoad(wsPath);
    } catch (e) { toast(e.message, true); }
  }
  async function wsDelete(path) {
    if (!confirm('Delete "' + path + '"? It moves to Trash.')) return;
    try {
      const r = await req('/api/ws/entry?path=' + enc(path), { method: 'DELETE' });
      if (!r.ok) throw new Error(await errText(r));
      toast('Moved to Trash'); wsLoad(wsPath);
    } catch (e) { toast(e.message, true); }
  }
  async function wsUpload(file) {
    if (!file) return;
    try {
      const text = TEXT_EXT.test(file.name), body = text ? await file.text() : await file.arrayBuffer();
      const r = await req('/api/ws/file?path=' + enc(wsJoin(wsPath, file.name)), { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: body });
      if (!r.ok) throw new Error(await errText(r));
      toast('Uploaded ' + file.name); wsLoad(wsPath);
    } catch (e) { toast(e.message, true); }
    const inp = $('#wsFile'); if (inp) inp.value = '';
  }
  function wsZip() {
    const a = document.createElement('a');
    a.href = apiRoot() + '/api/ws/zip?path=' + enc(wsPath || ''); a.download = 'workspace.zip'; a.rel = 'noopener'; a.style.display = 'none';
    document.body.appendChild(a); a.click(); a.remove();
  }
  async function loadTrash() {
    wsTrash = true; wsNote('');
    const u = $('#wsUsage'); if (u) u.textContent = 'Trash';
    const c = $('#wsCrumbs');
    if (c) { c.innerHTML = '<button type="button">← Files</button>'; c.querySelector('button').onclick = () => { wsTrash = false; wsLoad(wsPath); }; }
    const t = $('#wsTable');
    try {
      const j = await getJSON('/api/ws/trash'), parts = j.entries || [];
      if (!parts.length) { t.innerHTML = '<div class="ext-empty">Trash is empty.</div>'; return; }
      t.innerHTML = '<table class="ext-table"><thead><tr><th>Name</th><th>Type</th><th></th></tr></thead><tbody>' +
        parts.map((e) => '<tr><td>' + (e.dir ? '📁 ' : '📄 ') + esc(e.path) + '</td><td class="ext-size">' + (e.dir ? 'folder' : 'file') + '</td>' +
          '<td class="ext-ops"><button class="ext-link" data-restore="' + esc(e.path) + '">Restore</button></td></tr>').join('') + '</tbody></table>';
      t.querySelectorAll('[data-restore]').forEach((b) => { b.onclick = () => restore(b.dataset.restore); });
    } catch (e) { t.innerHTML = ''; wsNote(unsupported(e) ? 'server build does not support this yet' : e.message, true); }
  }
  async function restore(name) {
    try {
      const r = await req('/api/ws/restore?name=' + enc(name), { method: 'POST' });
      if (!r.ok) throw new Error(await errText(r));
      toast('Restored ' + name); loadTrash();
    } catch (e) { toast(e.message, true); }
  }
  function closeFile() { const m = $('#extFileModal'); if (!m) return; m.classList.remove('open'); m.innerHTML = ''; }
  async function openFile(path) {
    try {
      const r = await req('/api/ws/file?path=' + enc(path), { cache: 'no-store' });
      if (!r.ok) throw new Error(await errText(r));
      if (r.headers.get('X-Aultrai-Binary') === '1') { toast('Binary file — open it locally or download the ZIP.', true); return; }
      showEditor(path, await r.text());
    } catch (e) { wsNote(unsupported(e) ? 'server build does not support this yet' : e.message, true); }
  }
  function showEditor(path, text) {
    let m = $('#extFileModal');
    if (!m) {
      m = document.createElement('div'); m.id = 'extFileModal'; m.className = 'ext-modal ext-on-top';
      document.body.appendChild(m); m.addEventListener('click', (e) => { if (e.target === m) closeFile(); });
    }
    m.innerHTML = '<div class="ext-sheet ext-file"><div class="ext-head"><div><h2>' + esc(path) + '</h2><p>' +
      fmtBytes(text.length) + ' · saved to the workspace</p></div><button type="button" class="ext-x" id="extFileX" aria-label="Close">×</button></div>' +
      '<textarea id="extFileText" spellcheck="false"></textarea>' +
      '<div class="ext-actions"><button class="ext-btn" id="extFileClose">Close</button><button class="ext-btn ext-primary" id="extFileSave">Save</button></div></div>';
    m.classList.add('open');
    const ta = $('#extFileText'); ta.value = text;
    $('#extFileX').onclick = closeFile; $('#extFileClose').onclick = closeFile;
    $('#extFileSave').onclick = async () => {
      try {
        const r = await req('/api/ws/file?path=' + enc(path), { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: ta.value });
        if (!r.ok) throw new Error(await errText(r));
        toast('Saved ' + path); closeFile();
      } catch (e) { toast(e.message, true); }
    };
    ta.focus();
  }

  /* ----------------------------------------------------------------- MCP */
  function mcpNote(msg, bad, pre) {
    const n = $('#mcpNote'); if (!n) return;
    n.hidden = !msg; n.textContent = msg || ''; n.classList.toggle('bad', !!bad); n.classList.toggle('ext-pre', !!pre);
  }
  function formNote(msg, bad) {
    const n = $('#mcpFormNote'); if (!n) return;
    n.hidden = !msg; n.textContent = msg || ''; n.classList.toggle('bad', !!bad);
  }
  function renderMcp() {
    const b = $('#extBody');
    b.innerHTML =
      '<div class="ext-bad" id="mcpWarningBanner">' +
      'MCP servers run outside the workspace sandbox with your user permissions. A server can read and write any file you can, use the network, and run commands.' +
      '</div>' +
      '<div class="ext-row"><button class="ext-btn ext-primary" id="mcpAdd">Add server</button>' +
      '<button class="ext-btn" id="mcpDiscover">Discover tools</button><span class="ext-grow"></span></div>' +
      '<div id="mcpCatalog"></div>' +
      '<div id="mcpForm"></div><div class="ext-table-wrap" id="mcpTable"></div>' +
      '<div class="ext-section" id="mcpToolsBox"><div class="ext-note">Press "Discover tools" to list tools.</div></div>' +
      '<div class="ext-note" id="mcpNote" hidden></div>';
    $('#mcpAdd').onclick = () => mcpForm(null); $('#mcpDiscover').onclick = discover; mcpNote(''); loadMcp();
  }
  async function loadMcp() {
    const table = $('#mcpTable'); if (!table) return;
    const cat = $('#mcpCatalog'); if (cat) cat.innerHTML = '';
    let cfg = [], live = {};
    try {
      const j = await getJSON('/api/mcp/servers');
      cfg = Array.isArray(j.servers) ? j.servers : [];
      cfg.forEach((s) => { live[s.id] = s; });
    } catch (e) {
      mcpNote(mcpError(e), true);
      if (!cfg.length) { table.innerHTML = '<div class="ext-empty">MCP is not available.</div>'; return; }
    }
    // Load catalog (always attempt, even when cfg is empty — that's the point of discovery)
    let catalog = [];
    try {
      const j = await getJSON('/api/mcp/catalog');
      catalog = Array.isArray(j) ? j : [];
    } catch (e) {
      // catalog optional; continue without it, show note below
      catalog = [];
    }
    // Render catalog cards (always render, even if cfg empty)
    if (catalog && catalog.length) {
      const cardHtml = catalog.map((s) => {
        const isNew = !cfg.some((c) => c.id === s.id);
        const badge = isNew ? ' <span class="ext-badge">full</span>' : '';
        return '<div class="ext-tool"><div>' + (isNew ? '<b>[new]</b> ' : '') + '</div>' +
          '<span>' + esc(s.name || s.id) + '</span>' +
          '<div class="ext-sub">' + esc(s.command || '') + '</div>' +
          '<div>' + esc(s.args?.join(' ') || '') + '</div>' +
          badge +
          '<button class="ext-btn ext-small ext-primary" data-id="' + esc(s.id) + '">Add</button>' +
          '</div>';
      }).join(' ');
      cat.innerHTML = '<div class="ext-section-head"><b>MCP Catalog</b> <span class="ext-sub" id="mcpCatalogLabel">runs outside the sandbox</span></div>' + cardHtml;
      // Add click handlers for Add buttons
      cat.querySelectorAll('[data-id]').forEach((b) => {
        b.onclick = () => {
          const id = b.dataset.id;
          if (!confirm('Add MCP server "' + id + '" from catalog?')) return;
          const entry = catalog.find((c) => c.id === id);
          if (entry) mcpForm(entry);
        };
      });
    } else if (!cfg.length) {
      // No servers configured AND no catalog entries: modest note, not a silent empty section
      cat.innerHTML = '<div class="ext-note">Add servers from the catalog to enable MCP tools.</div>';
    } else {
      // Servers configured but no catalog entries matching: note
      cat.innerHTML = '<div class="ext-note">Catalog has no entries matching your current servers.</div>';
    }
    // Render server table
    table.innerHTML = '<table class="ext-table"><thead><tr><th>Name</th><th>Command</th><th>Enabled</th><th>Status</th><th>Tools</th><th></th></tr></thead><tbody>' +
      cfg.map((s) => {
        const l = (live && live[s.id]) || {}, args = Array.isArray(s.args) ? s.args.join(' ') : '';
        return '<tr><td>' + esc(s.name || s.id) + '<div class="ext-sub">' + esc(s.id) + '</div></td><td class="ext-mono">' + esc(s.command || '') + (args ? ' ' + esc(args) : '') + '</td>' +
          '<td>' + (s.enabled ? 'yes' : 'no') + '</td><td>' + esc(l.status || '—') + (l.error ? '<div class="ext-err">' + esc(l.error) + '</div>' : '') + '</td>' +
          '<td>' + (l.tools != null ? l.tools : '—') + '</td><td class="ext-ops"><button class="ext-link" data-test="' + esc(s.id) + '">Test</button>' +
          '<button class="ext-link" data-edit="' + esc(s.id) + '">Edit</button><button class="ext-link" data-del="' + esc(s.id) + '">Delete</button></td></tr>';
      }).join('') + '</tbody></table>';
    table.querySelectorAll('[data-test]').forEach((b) => { b.onclick = () => testServer(b.dataset.test); });
    table.querySelectorAll('[data-edit]').forEach((b) => { b.onclick = () => mcpForm(cfg.find((x) => x && x.id === b.dataset.edit)); });
    table.querySelectorAll('[data-del]').forEach((b) => { b.onclick = () => deleteServer(b.dataset.del); });
  }
  function mcpForm(s) {
    editingId = s ? s.id : null;
    const f = $('#mcpForm'); if (!f) return;
    const args = s && Array.isArray(s.args) ? JSON.stringify(s.args) : '[]';
    const env = s && s.env && typeof s.env === 'object' ? JSON.stringify(s.env) : '{}';
    f.innerHTML = '<div class="ext-form"><div class="ext-form-grid">' +
      '<label class="ext-field"><span>id</span><input id="mcpId" spellcheck="false" value="' + esc(s ? s.id : '') + '"></label>' +
      '<label class="ext-field"><span>name</span><input id="mcpName" spellcheck="false" value="' + esc(s ? (s.name || '') : '') + '"></label>' +
      '<label class="ext-field"><span>command</span><input id="mcpCommand" spellcheck="false" value="' + esc(s ? (s.command || '') : '') + '"></label>' +
      '<label class="ext-field"><span>enabled</span><span class="ext-switch"><input type="checkbox" id="mcpEnabled"' + (s && s.enabled ? ' checked' : '') + '> enabled</span></label>' +
      '<label class="ext-field"><span>args (JSON array)</span><input id="mcpArgs" spellcheck="false" value="' + esc(args) + '"></label>' +
      '<label class="ext-field"><span>env ({"NAME":{"from_env":"ENV_VAR"}})</span><input id="mcpEnv" spellcheck="false" value="' + esc(env) + '"></label>' +
      '</div><div class="ext-note">Env values are references only: {"NAME":{"from_env":"ENV_VAR"}}. Literal values are rejected by the server.</div>' +
      '<div class="ext-actions"><button class="ext-btn" id="mcpCancel">Cancel</button>' +
      '<button class="ext-btn ext-primary" id="mcpSave">Save</button></div><div class="ext-note" id="mcpFormNote" hidden></div></div>';
    f.scrollIntoView({ block: 'nearest' });
    $('#mcpCancel').onclick = () => { f.innerHTML = ''; editingId = null; }; $('#mcpSave').onclick = saveServer;
  }
  function envRefError(env) {
    for (const k of Object.keys(env)) {
      const v = env[k];
      if (!v || typeof v !== 'object' || Array.isArray(v) || Object.keys(v).length !== 1 ||
          typeof v.from_env !== 'string' || !v.from_env)
        return k;
    }
    return null;
  }
  async function saveServer() {
    const id = ($('#mcpId').value || '').trim(), name = ($('#mcpName').value || '').trim() || id, command = ($('#mcpCommand').value || '').trim();
    if (!id || !command) { formNote('id and command are required', true); return; }
    let args, env;
    try { args = JSON.parse($('#mcpArgs').value || '[]'); if (!Array.isArray(args)) throw new Error('must be a JSON array'); }
    catch (e) { formNote('args: ' + e.message, true); return; }
    try { env = JSON.parse($('#mcpEnv').value || '{}'); if (!env || typeof env !== 'object' || Array.isArray(env)) throw new Error('must be a JSON object'); }
    catch (e) { formNote('env: ' + e.message, true); return; }
    const bad = envRefError(env);
    if (bad) { formNote('env.' + bad + ' must be {"from_env":"ENV_VAR"}; literal values are not allowed', true); return; }
    const entry = { id: id, name: name, command: command, args: args, env: env, enabled: $('#mcpEnabled').checked };
    const old = editingId;
    try {
      if (old && old !== id) {
        const r = await req('/api/mcp/servers?id=' + enc(old), { method: 'DELETE' });
        if (!r.ok && r.status !== 404) { const e = new Error(await errText(r)); e.status = r.status; throw e; }
      }
      const r = await req('/api/mcp/servers?id=' + enc(id), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(entry) });
      if (!r.ok) { const e = new Error(await errText(r)); e.status = r.status; throw e; }
      toast('MCP server saved'); const f = $('#mcpForm'); if (f) f.innerHTML = ''; editingId = null; loadMcp();
    } catch (e) { formNote(mcpError(e), true); }
  }
  async function deleteServer(id) {
    if (!confirm('Delete MCP server "' + id + '"?')) return;
    try {
      const r = await req('/api/mcp/servers?id=' + enc(id), { method: 'DELETE' });
      if (!r.ok) { const e = new Error(await errText(r)); e.status = r.status; throw e; }
      toast('MCP server deleted');
      if (editingId === id) { const f = $('#mcpForm'); if (f) f.innerHTML = ''; editingId = null; }
      loadMcp();
    } catch (e) { mcpNote(mcpError(e), true); }
  }
  async function testServer(id) {
    mcpNote('Testing ' + id + '…', false, true);
    try {
      const j = await getJSON('/api/mcp/test?id=' + enc(id), { method: 'POST' });
      mcpNote(JSON.stringify(j, null, 2), false, true);
      const n = (j.tools || []).length;
      toast('MCP test ok · ' + n + ' tool' + (n === 1 ? '' : 's')); loadMcp();
    } catch (e) { mcpNote(mcpError(e), true, true); }
  }
  async function discover() {
    const box = $('#mcpToolsBox'); if (!box) return;
    box.innerHTML = '<div class="ext-note">Discovering…</div>';
    try {
      const j = await getJSON('/api/mcp/tools');
      mcpTools = Array.isArray(j.tools) ? j.tools : [];
      const list = mcpTools.length ? mcpTools.map((t) => {
        let schema = 'null';
        try { schema = JSON.stringify(t.schema || null, null, 2); } catch (e) {}
        return '<div class="ext-tool"><b>' + esc(t.server) + '</b> · ' + esc(t.name) + '<details><summary>schema</summary><pre class="ext-pre">' + esc(schema) + '</pre></details></div>';
      }).join('') : '<div class="ext-empty">No tools discovered. Enable a server and test it first.</div>';
      const opts = mcpTools.map((t, i) => '<option value="' + i + '">' + esc(t.server) + ' · ' + esc(t.name) + '</option>').join('');
      box.innerHTML = '<div class="ext-section-head"><b>Discovered tools</b><span>' + mcpTools.length + '</span></div>' + list +
        '<div class="ext-call-form"><label class="ext-field"><span>Tool</span><select id="mcpToolSel">' + opts + '</select></label>' +
        '<label class="ext-field"><span>Arguments (JSON object)</span><textarea id="mcpCallArgs" rows="3" spellcheck="false">{}</textarea></label>' +
        '<button class="ext-btn ext-primary" id="mcpCallBtn"' + (mcpTools.length ? '' : ' disabled') + '>Call</button><pre class="ext-pre" id="mcpCallOut" hidden></pre></div>';
      $('#mcpCallBtn').onclick = callTool;
    } catch (e) {
      box.innerHTML = '<div class="ext-note' + (unsupported(e) ? '' : ' bad') + '">' + esc(mcpError(e)) + '</div>';
    }
  }
  async function callTool() {
    const sel = $('#mcpToolSel'), out = $('#mcpCallOut');
    if (!sel || !out) return;
    const t = mcpTools[Number(sel.value)]; if (!t) return;
    let args;
    try { args = JSON.parse($('#mcpCallArgs').value || '{}'); if (!args || typeof args !== 'object' || Array.isArray(args)) throw new Error('must be a JSON object'); }
    catch (e) { out.hidden = false; out.textContent = 'Arguments: ' + e.message; return; }
    out.hidden = false; out.textContent = 'Calling ' + t.server + ' · ' + t.name + '…';
    try {
      const j = await getJSON('/api/mcp/call', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ server: t.server, tool: t.name, arguments: args }) });
      out.textContent = JSON.stringify(j, null, 2);
    } catch (e) { out.textContent = mcpError(e); }
  }

  function init() {
    buildUI(); initProfile();
    // A model ws_write/ws_mkdir refreshes the open workspace listing.
    window.addEventListener('aultrai:ws-changed', () => {
      const m = $('#extModal');
      if (!m || !m.classList.contains('open') || wsTrash || !$('#wsToolFiles')) return;
      wsLoad(wsPath);
    });
    // Both app bar entry points need the local server; disable them while it
    // is unreachable (the status dot already shows the same state).
    window.addEventListener('aultrai:server-state', (e) => {
      const on = !!(e.detail && e.detail.online);
      const w = $('#wsBtn'), m = $('#mcpBtn');
      if (w) w.disabled = !on;
      if (m) m.disabled = !on;
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
