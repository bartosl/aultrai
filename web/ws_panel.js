/* Right-hand workspace pane: file tree, tabs and a sandboxed preview.
 *
 * One responsibility: browsing <conversation>/workspace/ and previewing files.
 * The server's workspace root is <exe_dir>/chats, so this is the concrete
 * workspace folder of the active conversation. Paths are resolved with AulWs
 * (web/ws_sandbox.js); the server validates with ws_abs() and serves HTML under
 * a CSP sandbox. The iframe here never gets allow-same-origin, so a generated
 * page cannot touch the UI or /api/*.
 */
(() => {
  'use strict';
  const $ = (s, r) => (r || document).querySelector(s);
  const esc = (window.AulRender && window.AulRender.esc) ||
    ((s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])));
  const enc = encodeURIComponent;
  const LS = 'aultrai_ws_ui_v1';
  const MINW = 280, MAXW = 620, CHAT_MIN = 480;

  const TEXT = {
    en: {
      workspace: 'Workspace', newFile: '+ File', newFolder: '+ Folder', upload: 'Upload',
      zip: 'ZIP', trash: 'Trash', refresh: 'Refresh', filter: 'Filter files',
      selectFile: 'Select a file', emptyFolder: 'This folder is empty', noMatch: 'No matching files',
      offline: 'Waiting for server…', run: 'Run', reload: 'Reload', openTab: 'Open in new tab',
      inspect3d: '🔬 3D X-Ray', close: 'Close tab', binary: 'Binary file', truncated: 'truncated at 64 KB',
      restore: 'Restore', back: 'Back to files', noConv: 'No conversation', openFolder: 'Open folder in file manager',
      collapse: 'Slide panel right (hide)',
      newFileName: 'New file name:', newFolderName: 'New folder name:', trashEmpty: 'Trash is empty.'
    },
    sk: {
      workspace: 'Pracovný priestor', newFile: '+ Súbor', newFolder: '+ Zložka', upload: 'Nahrať',
      zip: 'ZIP', trash: 'Kôš', refresh: 'Obnoviť', filter: 'Filtrovať súbory',
      selectFile: 'Vyber súbor', emptyFolder: 'Táto zložka je prázdna', noMatch: 'Žiadne zodpovedajúce súbory',
      offline: 'Čakám na server…', run: 'Spustiť', reload: 'Obnoviť', openTab: 'Otvoriť v novej karte',
      inspect3d: '🔬 3D X-Ray', close: 'Zavrieť kartu', binary: 'Binárny súbor', truncated: 'skrátené na 64 KB',
      restore: 'Obnoviť', back: 'Späť na súbory', noConv: 'Žiadna konverzácia', openFolder: 'Otvoriť zložku v správcovi súborov',
      collapse: 'Zasunúť panel doprava (skryť)',
      newFileName: 'Názov nového súboru:', newFolderName: 'Názov novej zložky:', trashEmpty: 'Kôš je prázdny.'
    }
  };

  let lang = 'en', convId = '', state = null, entries = [], filter = '', trash = false;
  let online = true, dragging = false, dragX = 0, dragW = 0, pvSeq = 0;
  let pane = null, splitter = null;

  const settings = () => { try { return JSON.parse(localStorage.getItem('aultrai_web_settings_v1') || '{}') || {}; } catch { return {}; } };
  const t = (k) => (TEXT[lang] || TEXT.en)[k] || k;
  const apiRoot = () => String(settings().api || location.origin).replace(/\/+$/, '');
  const root = () => convId + '/workspace';
  const joinRoot = (rel) => root() + '/' + rel;
  const relOf = (full) => full.startsWith(root() + '/') ? full.slice(root().length + 1) : '';
  const isOverlay = () => window.matchMedia('(max-width:1100px)').matches;

  function toast(msg, bad) {
    const el = $('#toast'); if (!el) return;
    el.textContent = msg; el.classList.toggle('bad', !!bad); el.classList.add('show');
    clearTimeout(toast._t); toast._t = setTimeout(() => el.classList.remove('show'), 2800);
  }
  async function errText(r) {
    try {
      const s = await r.text();
      try { const j = JSON.parse(s); if (j && j.error) return j.error; } catch {}
      return s || ('HTTP ' + r.status);
    } catch { return 'HTTP ' + r.status; }
  }
  function req(path, opts) {
    return fetch(apiRoot() + path, Object.assign({ cache: 'no-store' }, opts || {}));
  }
  function notifyChanged(full) {
    try { window.dispatchEvent(new CustomEvent('aultrai:ws-changed', { detail: { path: full } })); } catch {}
  }
  function fmtBytes(n) {
    n = Number(n) || 0;
    const u = ['B', 'KB', 'MB', 'GB'];
    let i = 0;
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return (i ? n.toFixed(1) : Math.round(n)) + ' ' + u[i];
  }

  /* --------------------------------------------------------------- state */
  function loadStates() {
    try { const j = JSON.parse(localStorage.getItem(LS) || '{}'); return j && typeof j === 'object' ? j : {}; }
    catch { return {}; }
  }
  function stateFor(id, create) {
    const all = loadStates();
    let s = all[id];
    if ((!s || typeof s !== 'object') && create) {
      // New conversations start with the workspace pane OPEN; a stored state
      // (user closed it there) is never overwritten by this default.
      s = { open: true, width: 340, tabs: [], active: '', expanded: [], folder: '' };
      all[id] = s;
      try { localStorage.setItem(LS, JSON.stringify(all)); } catch {}
    }
    if (!s) return null;
    if (typeof s.open !== 'boolean') s.open = true;
    s.tabs = Array.isArray(s.tabs) ? s.tabs : [];
    s.expanded = Array.isArray(s.expanded) ? s.expanded : [];
    s.width = Number(s.width) || 340;
    s.active = typeof s.active === 'string' ? s.active : '';
    s.folder = typeof s.folder === 'string' ? s.folder : '';
    return s;
  }
  function saveState() {
    if (!convId || !state) return;
    const all = loadStates(); all[convId] = state;
    try { localStorage.setItem(LS, JSON.stringify(all)); } catch {}
  }
  function pressed(on) {
    const b = document.getElementById('wsBtn');
    if (b) b.setAttribute('aria-pressed', on ? 'true' : 'false');
  }

  /* ----------------------------------------------------------------- UI */
  function build() {
    if ($('#wsPane')) return;
    const app = $('.app'); if (!app) return;
    splitter = document.createElement('div');
    splitter.id = 'wsSplitter'; splitter.className = 'ws-splitter'; splitter.hidden = true;
    pane = document.createElement('aside');
    pane.id = 'wsPane'; pane.className = 'ws-pane'; pane.hidden = true;
    pane.setAttribute('aria-label', t('workspace'));
    pane.innerHTML =
      '<button type="button" class="ws-toggle" id="wsToggle" data-ws-title="collapse" data-ws-aria="collapse" aria-controls="wsPane" aria-label="Slide panel right (hide)">' +
      '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 6 6 6-6 6"/></svg></button>' +
      '<div class="ws-head"><div class="ws-head-main"><span class="ws-title" data-ws-label="workspace">Workspace</span>' +
      '<span class="ws-folder" id="wsFolder"></span></div>' +
      '<div class="ws-head-actions">' +
      '<button type="button" class="ws-btn" id="wsRefresh" data-ws-title="refresh">↻</button>' +
      '<button type="button" class="ws-btn" id="wsReveal" data-ws-title="openFolder"><svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M1.5 3.5h4l1.4 1.7h7.6v7.3H1.5z" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></svg></button>' +
      '<button type="button" class="ws-btn ws-collapse" id="wsCollapse" data-ws-title="collapse" aria-label="Slide panel right (hide)"><svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 6 6 6-6 6"/></svg></button>' +
      '</div></div>' +
      '<div class="ws-actions">' +
      '<button type="button" class="ws-btn" id="wsNewFile" data-ws-label="newFile">+ File</button>' +
      '<button type="button" class="ws-btn" id="wsNewFolder" data-ws-label="newFolder">+ Folder</button>' +
      '<button type="button" class="ws-btn" id="wsUploadBtn" data-ws-label="upload">Upload</button>' +
      '<button type="button" class="ws-btn" id="wsZip" data-ws-label="zip">ZIP</button>' +
      '<button type="button" class="ws-btn" id="wsTrash" data-ws-label="trash">Trash</button>' +
      '<input type="file" id="wsUpload" hidden></div>' +
      '<div class="ws-tabs" id="wsTabs"></div>' +
      '<div class="ws-filter"><svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="4.2" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M10.4 10.4L14 14" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>' +
      '<input id="wsFilter" type="search" autocomplete="off" spellcheck="false"></div>' +
      '<div class="ws-tree" id="wsTree"></div>' +
      '<div class="ws-preview" id="wsPreview"></div>';
    app.appendChild(splitter);
    app.appendChild(pane);

    $('#wsRefresh').onclick = () => { trash = false; refresh(); };
    $('#wsCollapse').onclick = () => setOpen(false);
    $('#wsToggle').onclick = () => setOpen(false);
    $('#wsReveal').onclick = async () => {
      if (!convId) { toast(t('noConv'), true); return; }
      // Trash entries are server-managed: there the workspace root is shown.
      const path = trash ? '' : joinRoot(state && state.folder ? state.folder : '');
      try {
        const r = await req('/api/ws/reveal?path=' + enc(path), { method: 'POST' });
        if (!r.ok) throw new Error(await errText(r));
      } catch (e) { toast(String((e && e.message) || e), true); }
    };
    $('#wsNewFile').onclick = newFile;
    $('#wsNewFolder').onclick = newFolder;
    $('#wsUploadBtn').onclick = () => $('#wsUpload').click();
    $('#wsUpload').onchange = (e) => upload(e.target.files && e.target.files[0]);
    $('#wsZip').onclick = () => {
      if (!convId) return;
      const a = document.createElement('a');
      a.href = apiRoot() + '/api/ws/zip?path=' + enc(root()); a.download = 'workspace.zip';
      a.rel = 'noopener'; a.style.display = 'none';
      document.body.appendChild(a); a.click(); a.remove();
    };
    $('#wsTrash').onclick = () => {
      if (trash) { trash = false; refresh(); }
      else { trash = true; loadTrash(); }
    };
    $('#wsFilter').oninput = (e) => { filter = e.target.value || ''; renderTree(); };
    $('#wsTabs').onclick = (e) => {
      const tab = e.target.closest('[data-tab]');
      const add = e.target.closest('#wsTabAdd');
      if (add) return newFile();
      if (!tab) return;
      if (e.target.closest('[data-close]')) return closeTab(tab.dataset.tab);
      openTab(tab.dataset.tab);
    };
    splitter.addEventListener('pointerdown', (e) => {
      if (!state || !state.open || isOverlay()) return;
      dragging = true; dragX = e.clientX; dragW = pane.getBoundingClientRect().width;
      splitter.classList.add('drag'); splitter.setPointerCapture(e.pointerId);
      document.body.classList.add('ws-resizing');
    });
    splitter.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      const w = Math.max(MINW, Math.min(MAXW, dragW + dragX - e.clientX));
      state.width = w; applyWidth();
    });
    const endDrag = () => {
      if (!dragging) return;
      dragging = false; splitter.classList.remove('drag');
      document.body.classList.remove('ws-resizing'); saveState();
    };
    splitter.addEventListener('pointerup', endDrag);
    splitter.addEventListener('pointercancel', endDrag);
    applyLabels();
  }

  function applyLabels() {
    document.querySelectorAll('[data-ws-label]').forEach((el) => { el.textContent = t(el.dataset.wsLabel); });
    document.querySelectorAll('[data-ws-title]').forEach((el) => { el.title = t(el.dataset.wsTitle); });
    document.querySelectorAll('[data-ws-aria]').forEach((el) => { el.setAttribute('aria-label', t(el.dataset.wsAria)); });
    const f = $('#wsFilter');
    if (f) { f.placeholder = t('filter'); f.setAttribute('aria-label', t('filter')); }
  }

  function applyWidth() {
    if (!pane || !state) return;
    if (isOverlay()) { pane.style.flex = ''; pane.style.setProperty('--ws-w', '100%'); splitter.hidden = true; return; }
    const sideW = ($('.side') && $('.side').getBoundingClientRect().width) || 260;
    const avail = window.innerWidth - sideW - CHAT_MIN - 70;
    if (avail < MINW) { setOpen(false); return; }
    state.width = Math.max(MINW, Math.min(MAXW, Math.min(state.width || 340, avail)));
    pane.style.flex = '0 0 ' + state.width + 'px';
    pane.style.setProperty('--ws-w', state.width + 'px');
    splitter.hidden = !state.open || isOverlay();
  }

  let closeTimer = 0;
  function setOpen(on, instant) {
    if (!convId || !state) return;
    state.open = !!on; saveState();
    clearTimeout(closeTimer);
    if (on) {
      pane.hidden = false;
      splitter.hidden = isOverlay();
      applyWidth();
      pressed(true);
      refresh(); renderTabs(); renderPreview();
      if (!instant) {
        pane.classList.add('ws-collapsed');
        splitter.classList.add('ws-collapsed');
        void pane.offsetWidth; // start from the off-screen state
      }
      pane.classList.remove('ws-collapsed');
      splitter.classList.remove('ws-collapsed');
    } else {
      pressed(false);
      if (instant) {
        pane.hidden = true; splitter.hidden = true;
        pane.classList.remove('ws-collapsed');
        splitter.classList.remove('ws-collapsed');
        return;
      }
      pane.classList.add('ws-collapsed');
      splitter.classList.add('ws-collapsed');
      closeTimer = setTimeout(() => {
        if (state && !state.open) {
          pane.hidden = true; splitter.hidden = true;
          pane.classList.remove('ws-collapsed');
          splitter.classList.remove('ws-collapsed');
        }
      }, 320);
    }
  }

  function onConv(id) {
    if (id === convId) return;
    saveState();
    convId = id || '';
    state = convId ? stateFor(convId, true) : null;
    trash = false; entries = []; filter = '';
    const f = $('#wsFilter'); if (f) f.value = '';
    clearTimeout(closeTimer);
    if (!convId || !state) { if (pane) pane.hidden = true; if (splitter) splitter.hidden = true; pressed(false); return; }
    $('#wsFolder').textContent = root() + '/';
    if (state.open) setOpen(true, true); else { pane.hidden = true; splitter.hidden = true; pressed(false); }
  }

  /* ---------------------------------------------------------------- tree */
  function refresh() {
    if (!convId) return Promise.resolve();
    trash = false;
    return req('/api/ws/list?path=' + enc(root()))
      .then(async (r) => {
        if (!r.ok) {
          const msg = await errText(r);
          if (/not a directory/.test(msg)) { entries = []; online = true; renderTree(); return; }
          throw new Error(msg);
        }
        const j = await r.json();
        entries = Array.isArray(j.entries) ? j.entries : [];
        online = true;
        renderTree();
      })
      .catch((e) => {
        if (e && e.name === 'TypeError') { online = false; renderError(''); }
        else {
          const box = $('#wsTree');
          if (box) box.innerHTML = '<div class="ws-error">' + esc(e.message || String(e)) + '</div>';
        }
      });
  }

  function buildTree() {
    const top = { name: '', rel: '', dir: true, children: new Map() };
    for (const e of entries) {
      let rel = String(e.path || '');
      const base = root();
      if (rel === base) continue;
      if (!rel.startsWith(base + '/')) continue;
      rel = rel.slice(base.length + 1);
      const segs = rel.split('/').filter(Boolean);
      let node = top, acc = '';
      for (let i = 0; i < segs.length; i++) {
        acc = acc ? acc + '/' + segs[i] : segs[i];
        const last = i === segs.length - 1;
        let child = node.children.get(segs[i]);
        if (!child) {
          child = { name: segs[i], rel: acc, dir: last ? !!e.dir : true, children: new Map(), size: e.size || 0 };
          node.children.set(segs[i], child);
        }
        node = child;
      }
    }
    return top;
  }
  function glyph(name) {
    const k = AulWs.kind(name);
    return k === 'html' ? '<>' : k === 'text' ? '#' : k === 'image' ? '◫' : '·';
  }
  function hasMatch(node, q) {
    if (node.rel.toLowerCase().includes(q)) return true;
    for (const c of node.children.values()) if (hasMatch(c, q)) return true;
    return false;
  }
  function renderTree() {
    const box = $('#wsTree'); if (!box) return;
    if (trash) return;
    if (!convId) { box.innerHTML = '<div class="ws-empty">' + esc(t('noConv')) + '</div>'; return; }
    if (!online) { box.innerHTML = '<div class="ws-wait">' + esc(t('offline')) + '</div>'; return; }
    const q = filter.trim().toLowerCase();
    const top = buildTree();
    const out = [];
    const walk = (node, depth) => {
      const kids = [...node.children.values()].sort((a, b) => a.dir !== b.dir ? (a.dir ? -1 : 1) : a.name.localeCompare(b.name));
      for (const k of kids) {
        if (q && !hasMatch(k, q)) continue;
        const open = k.dir && (state.expanded.includes(k.rel) || !!q);
        out.push('<div class="ws-row' + (k.dir ? ' dir' : ' file') + '" data-rel="' + esc(k.rel) + '" data-dir="' + (k.dir ? '1' : '0') + '"' +
          ' style="padding-left:' + (7 + depth * 13) + 'px">' +
          '<span class="ws-chev">' + (k.dir ? (open ? '▾' : '▸') : '') + '</span>' +
          '<span class="ws-glyph">' + (k.dir ? '▭' : glyph(k.name)) + '</span>' +
          '<span class="ws-name">' + esc(k.name) + '</span>' +
          (k.dir ? '' : '<span class="ws-size">' + fmtBytes(k.size) + '</span>') + '</div>');
        if (open) walk(k, depth + 1);
      }
    };
    walk(top, 0);
    box.innerHTML = out.length ? out.join('') :
      '<div class="ws-empty">' + esc(t(q ? 'noMatch' : 'emptyFolder')) + '</div>';
    box.querySelectorAll('.ws-row').forEach((row) => {
      row.onclick = () => {
        const rel = row.dataset.rel;
        if (row.dataset.dir === '1') {
          const i = state.expanded.indexOf(rel);
          if (i >= 0) state.expanded.splice(i, 1); else state.expanded.push(rel);
          state.folder = rel; saveState(); renderTree();
        } else openTab(rel);
      };
    });
  }

  function renderError() {
    const box = $('#wsTree'); if (box) box.innerHTML = '<div class="ws-wait">' + esc(t('offline')) + '</div>';
    const pv = $('#wsPreview'); if (pv) pv.innerHTML = '<div class="ws-wait">' + esc(t('offline')) + '</div>';
  }

  /* ---------------------------------------------------------------- tabs */
  function renderTabs() {
    const box = $('#wsTabs'); if (!box || !state) return;
    box.innerHTML = state.tabs.map((rel) => {
      const name = rel.split('/').pop();
      return '<div class="ws-tab' + (rel === state.active ? ' active' : '') + '" data-tab="' + esc(rel) + '" title="' + esc(rel) + '">' +
        '<span class="ws-tab-name">' + esc(name) + '</span>' +
        '<button type="button" class="ws-tab-x" data-close="1" aria-label="' + esc(t('close')) + '">×</button></div>';
    }).join('') + '<button type="button" class="ws-tab-add" id="wsTabAdd" title="' + esc(t('newFile')) + '" aria-label="' + esc(t('newFile')) + '">+</button>';
  }
  function openTab(rel) {
    if (!state || !rel) return;
    if (!state.tabs.includes(rel)) state.tabs.push(rel);
    state.active = rel; saveState();
    renderTabs(); renderPreview();
  }
  function closeTab(rel) {
    if (!state) return;
    const i = state.tabs.indexOf(rel);
    if (i < 0) return;
    state.tabs.splice(i, 1);
    if (state.active === rel) state.active = state.tabs[Math.max(0, i - 1)] || state.tabs[0] || '';
    saveState(); renderTabs(); renderPreview();
  }

  /* ------------------------------------------------------------- preview */
  function wsUrl(rel) { return apiRoot() + '/ws/' + joinRoot(rel).split('/').map(enc).join('/'); }
  async function renderPreview() {
    const box = $('#wsPreview'); if (!box) return;
    const seq = ++pvSeq;
    const rel = state && state.active;
    if (!rel) { box.innerHTML = '<div class="ws-empty">' + esc(t('selectFile')) + '</div>'; return; }
    if (!online) { box.innerHTML = '<div class="ws-wait">' + esc(t('offline')) + '</div>'; return; }
    const kind = AulWs.kind(rel);
    const name = esc(rel.split('/').pop());
    if (kind === 'html') {
      const inspectorUrl = apiRoot().replace(/\/+$/, '') + '/aultrai_3d_silicon_hardware_x_ray_inspector.html?target=' + encodeURIComponent(wsUrl(rel));
      box.innerHTML = '<div class="ws-pv-bar"><button type="button" class="ws-btn" id="wsRun">' + esc(t('run')) + '</button>' +
        '<a class="ws-btn" id="wsOpen" target="_blank" rel="noopener" href="' + esc(wsUrl(rel)) + '">' + esc(t('openTab')) + '</a>' +
        '<button type="button" class="ws-btn" id="wsInspect3D" title="' + esc(t('inspect3d')) + '">' + esc(t('inspect3d')) + '</button>' +
        '<span class="ws-pv-name">' + name + '</span></div>' +
        '<iframe class="ws-frame" id="wsFrame" sandbox="allow-scripts allow-forms allow-modals" title="' + name + '" src="' + esc(wsUrl(rel)) + '"></iframe>';
      $('#wsRun').onclick = () => { $('#wsFrame').src = wsUrl(rel) + '?r=' + Date.now(); };
      $('#wsInspect3D').onclick = () => { window.open(inspectorUrl, '_blank', 'noopener'); };
      return;
    }
    if (kind === 'image') {
      box.innerHTML = '<div class="ws-pv-bar"><span class="ws-pv-name">' + name + '</span>' +
        '<a class="ws-btn" target="_blank" rel="noopener" href="' + esc(wsUrl(rel)) + '">' + esc(t('openTab')) + '</a></div>' +
        '<div class="ws-img-wrap"><img alt="' + name + '" src="' + esc(wsUrl(rel)) + '"></div>';
      return;
    }
    box.innerHTML = '<div class="ws-empty">…</div>';
    try {
      const r = await req('/api/ws/file?path=' + enc(joinRoot(rel)));
      if (seq !== pvSeq) return;
      if (!r.ok) throw new Error(await errText(r));
      if (r.headers.get('X-Aultrai-Binary') === '1') {
        box.innerHTML = '<div class="ws-empty">' + esc(t('binary')) + ' · <a href="' + esc(wsUrl(rel)) + '" download>' + esc(name) + '</a></div>';
        return;
      }
      let text = await r.text();
      if (seq !== pvSeq) return;
      const cut = text.length > 65536;
      if (cut) text = text.slice(0, 65536);
      const lines = text.split('\n');
      box.innerHTML = '<div class="ws-pv-bar"><span class="ws-pv-name">' + name + '</span>' +
        (cut ? '<span class="ws-trunc">' + esc(t('truncated')) + '</span>' : '') + '</div>' +
        '<pre class="ws-code">' + lines.map((l, i) => '<span class="ws-ln">' + (i + 1) + '</span>' + (esc(l) || ' ')).join('\n') + '</pre>';
    } catch (e) {
      if (seq === pvSeq) box.innerHTML = '<div class="ws-error">' + esc(e.message || String(e)) + '</div>';
    }
  }

  /* -------------------------------------------------------------- actions */
  async function writeFile(full, body) {
    const r = await req('/api/ws/file?path=' + enc(full), {
      method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: body
    });
    if (!r.ok) throw new Error(await errText(r));
  }
  async function newFile() {
    if (!convId) return;
    const name = prompt(t('newFileName'), 'index.html');
    if (!name || !name.trim()) return;
    let full;
    try { full = AulWs.resolve(convId, (state.folder ? state.folder + '/' : '') + name.trim()); }
    catch (e) { return toast(e.message, true); }
    try { await writeFile(full, ''); }
    catch (e) { return toast(e.message, true); }
    const rel = relOf(full);
    await refresh(); notifyChanged(full); openTab(rel);
  }
  async function newFolder() {
    if (!convId) return;
    const name = prompt(t('newFolderName'), 'folder');
    if (!name || !name.trim()) return;
    let full;
    try { full = AulWs.resolve(convId, (state.folder ? state.folder + '/' : '') + name.trim()); }
    catch (e) { return toast(e.message, true); }
    try {
      const r = await req('/api/ws/mkdir?path=' + enc(full), { method: 'POST' });
      if (!r.ok) throw new Error(await errText(r));
      state.folder = relOf(full); saveState();
      await refresh(); notifyChanged(full);
    } catch (e) { toast(e.message, true); }
  }
  async function upload(file) {
    if (!file || !convId) return;
    const full = AulWs.resolve(convId, (state.folder ? state.folder + '/' : '') + file.name);
    try { await writeFile(full, await file.arrayBuffer()); await refresh(); notifyChanged(full); }
    catch (e) { toast(e.message, true); }
    const inp = $('#wsUpload'); if (inp) inp.value = '';
  }
  async function loadTrash() {
    const box = $('#wsTree'); if (!box) return;
    try {
      const r = await req('/api/ws/trash');
      if (!r.ok) throw new Error(await errText(r));
      const j = await r.json();
      const items = Array.isArray(j.entries) ? j.entries : [];
      box.innerHTML = '<button type="button" class="ws-btn ws-back" id="wsBack">← ' + esc(t('back')) + '</button>' +
        (items.length ? items.map((e) => '<div class="ws-row"><span class="ws-glyph">' + (e.dir ? '▭' : '·') + '</span>' +
          '<span class="ws-name">' + esc(e.path) + '</span><button type="button" class="ws-btn ws-small" data-restore="' + esc(e.path) + '">' + esc(t('restore')) + '</button></div>').join('') :
          '<div class="ws-empty">' + esc(t('trashEmpty')) + '</div>');
      $('#wsBack').onclick = () => { trash = false; refresh(); };
      box.querySelectorAll('[data-restore]').forEach((b) => {
        b.onclick = async () => {
          try {
            const rr = await req('/api/ws/restore?name=' + enc(b.dataset.restore), { method: 'POST' });
            if (!rr.ok) throw new Error(await errText(rr));
            loadTrash(); refresh();
          } catch (e) { toast(e.message, true); }
        };
      });
    } catch (e) { box.innerHTML = '<div class="ws-error">' + esc(e.message || String(e)) + '</div>'; }
  }

  /* ----------------------------------------------------------------- wire */
  function init() {
    build();
    if (!pane) return;
    lang = settings().lang === 'sk' ? 'sk' : 'en';
    convId = (window.AultraiConv && window.AultraiConv.id()) || '';
    state = convId ? stateFor(convId, true) : null;
    if (state && convId) { $('#wsFolder').textContent = root() + '/'; }
    if (state && state.open && convId) setOpen(true);
    else pressed(false);

    window.addEventListener('aultrai:ws-toggle', () => {
      if (!state) return;
      setOpen(!state.open);
    });
    window.addEventListener('aultrai:conv-changed', (e) => onConv(e.detail && e.detail.id));
    window.addEventListener('aultrai:lang-changed', () => {
      lang = settings().lang === 'sk' ? 'sk' : 'en';
      pane.setAttribute('aria-label', t('workspace'));
      applyLabels(); renderTabs(); renderTree(); renderPreview();
    });
    window.addEventListener('aultrai:server-state', (e) => {
      const was = online;
      online = !!(e.detail && e.detail.online);
      if (!state || !state.open) return;
      if (!online) renderError('');
      else if (!was) refresh();
    });
    window.addEventListener('aultrai:ws-changed', (e) => {
      if (!state || !state.open || !convId) return;
      const rel = relOf((e.detail && e.detail.path) || '');
      refresh().then(() => { if (rel && state.tabs.includes(rel) && state.active === rel) renderPreview(); });
    });
    window.addEventListener('resize', () => { if (state && state.open) applyWidth(); });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
