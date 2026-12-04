/* aultrai web client — plain JS, no build step. */
(() => {
  'use strict';

  const $ = (s) => document.querySelector(s);
  const LS_CHATS = 'aultrai_web_chats_v1';
  const LS_SET = 'aultrai_web_settings_v1';

  const DEFAULTS = {
    api: (location.protocol === 'http:' || location.protocol === 'https:')
      ? location.origin
      : 'http://127.0.0.1:1234',
    temp: 0.7, topk: 40, topp: 0.9, maxtok: 5120,
    nothink: false, raw: false, lang: 'en', anim: true, theme: 'dark',
    tools: { fetch: true, search: true, time: true }
  };

  const I18N = {
    en: {
      new: 'New conversation', ph: 'Type a message…   Enter = send, Shift+Enter = new line',
      send: 'Send', stop: 'Stop', attach: 'Attach', thinking: 'Reasoning',
      emptyTitle: 'How can I help?', emptySub: 'The local model runs on this machine.<br>Type a task or attach an image.',
      settings: 'Settings', settingsNote: 'Everything is stored locally in this browser.',
      api: 'API server', model: 'model', load: 'Load model', reset: 'Reset defaults', save: 'Save',
      attachNote: 'text model – only the file name is sent', noReq: 'no requests yet',
      newTitle: 'New conversation', serverDown: 'server offline', loadError: 'Could not load the model:', anim: 'Animated background', dark: 'Dark theme',
      search: 'Search conversations…', pin: 'Pin to top', unpin: 'Unpin', del: 'Delete conversation',
      delConfirm: 'Click again to delete', noResults: 'No matching conversations'
    },
    sk: {
      new: 'Nová konverzácia', ph: 'Napíš správu…   Enter = odoslať, Shift+Enter = nový riadok',
      send: 'Poslať', stop: 'Stop', attach: 'Príloha', thinking: 'Rozmýšľanie',
      emptyTitle: 'Ako ti môžem pomôcť?', emptySub: 'Lokálny model beží priamo na tomto stroji.<br>Napíš zadanie alebo prilož obrázok.',
      settings: 'Nastavenia', settingsNote: 'Všetko sa ukladá lokálne v tomto prehliadači.',
      api: 'API server', model: 'model', load: 'Načítať model', reset: 'Obnoviť predvolené', save: 'Uložiť',
      attachNote: 'textový model – odošle sa len názov', noReq: 'zatiaľ 0 požiadaviek',
      newTitle: 'Nová konverzácia', serverDown: 'server nedostupný', loadError: 'Model sa nepodarilo načítať:', anim: 'Animované pozadie', dark: 'Tmavá téma',
      search: 'Hľadať v konverzáciách…', pin: 'Pripnúť na vrch', unpin: 'Odopnúť', del: 'Zmazať konverzáciu',
      delConfirm: 'Klikni znova pre zmazanie', noResults: 'Žiadne zodpovedajúce konverzácie'
    }
  };
  const L = () => I18N[settings.lang] || I18N.en;

  function applyI18n() {
    const t = L();
    $('#newchat').innerHTML = '<span class="plus">+</span> ' + t.new;
    $('#input').placeholder = t.ph;
    $('#send').innerHTML = t.send + ' <span class="arrow">↗</span>';
    $('#stop').textContent = t.stop;
    $('#attach').textContent = '📎 ' + t.attach;
    $('#lang').textContent = settings.lang === 'sk' ? 'SK' : 'EN';
    const search = $('#chatSearch');
    if (search) {
      search.placeholder = t.search;
      search.setAttribute('aria-label', t.search);
    }
    const note = document.querySelector('.attach-preview .meta span');
    if (note) note.textContent = t.attachNote;
    document.querySelectorAll('[data-i18n]').forEach(el => {
      const k = el.dataset.i18n;
      if (t[k]) el.textContent = t[k];
    });
  }

  // Settings migration: v6 gives the thinking model a 5k-token default output
  // budget (512 cut long answers mid-sentence; 8k wasted KV on typical chats).
  const SET_VER = 6;
  let storedSet = safeParse(localStorage.getItem(LS_SET), {});
  if ((storedSet.ver || 0) < SET_VER)
    storedSet = { ...storedSet, nothink: false, maxtok: 5120, ver: SET_VER };
  let settings = { ...DEFAULTS, ...storedSet, ver: SET_VER };

  // URL overrides for quick starts and screenshots:
  //   /?api=http://127.0.0.1:8080&lang=sk
  const qs = new URLSearchParams(location.search);
  if (qs.get('api')) settings.api = String(qs.get('api')).replace(/\/+$/, '');
  if (qs.get('lang') === 'sk' || qs.get('lang') === 'en') settings.lang = qs.get('lang');
  let chats = safeParse(localStorage.getItem(LS_CHATS), []);
  // The old embedded UI (served at "/") used aultrai_chats_v2. Import it once
  // so switching to this UI does not lose the conversation list.
  if (!Array.isArray(chats) || !chats.length) {
    const legacy = safeParse(localStorage.getItem('aultrai_chats_v2'), []);
    if (Array.isArray(legacy) && legacy.length) {
      const ok = legacy.filter(c => c && c.id && Array.isArray(c.msgs));
      if (ok.length) {
        chats = ok;
        localStorage.setItem(LS_CHATS, JSON.stringify(chats));
      }
    }
  }
  if (!Array.isArray(chats)) chats = [];
  let active = chats[0] ? chats[0].id : null;
  let attached = [], busy = false, ctrl = null;
  let ctxLimit = 8192, modelId = '';

  function safeParse(s, d) { try { return JSON.parse(s) || d; } catch { return d; } }
  function uid() { return Date.now().toString(36) + Math.random().toString(36).slice(2, 7); }
  function saveChats() { localStorage.setItem(LS_CHATS, JSON.stringify(chats)); }
  function saveSettings() { localStorage.setItem(LS_SET, JSON.stringify(settings)); }
  function current() { return chats.find(c => c.id === active) || null; }

  /* ---------------------------------------------------------------- markdown */
  function esc(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }
  function md(text) {
    const parts = String(text || '').split(/```/);
    let out = '';
    for (let i = 0; i < parts.length; i++) {
      if (i % 2 === 1) {
        const body = parts[i].replace(/^[a-zA-Z0-9_+-]*\n/, '');
        out += '<pre><code>' + esc(body.replace(/\n$/, '')) + '</code></pre>';
      } else {
        let t = esc(parts[i]);
        t = t.replace(/`([^`\n]+)`/g, '<code>$1</code>');
        t = t.replace(/\*\*([^*\n]+)\*\*/g, '<b>$1</b>');
        t = t.replace(/^### (.+)$/gm, '<h3>$1</h3>');
        t = t.replace(/^## (.+)$/gm, '<h2>$1</h2>');
        t = t.replace(/^# (.+)$/gm, '<h1>$1</h1>');
        out += t;
      }
    }
    return out;
  }

  /* ---------------------------------------------------------------- chats */
  let chatQuery = '';

  function titleOf(c) {
    const u = c.msgs.find(m => m.role === 'user');
    const t = u ? u.content.replace(/\s+/g, ' ').trim() : '';
    return t.slice(0, 42) || L().newTitle;
  }
  function chatLabel(c) {
    return c.msgs.some(m => m.role === 'user') ? (titleOf(c) || c.title || '') : L().newTitle;
  }
  function newChat() {
    const c = { id: uid(), msgs: [], updated: Date.now(), title: '' };
    chats.unshift(c);
    active = c.id;
    chatQuery = '';
    const search = $('#chatSearch');
    if (search) search.value = '';
    saveChats(); renderList(); renderChat(); $('#input').focus();
  }
  function deleteChat(c) {
    chats = chats.filter(k => k.id !== c.id);
    if (active === c.id) active = chats[0] ? chats[0].id : null;
    saveChats();
    if (!active) newChat(); else { renderList(); renderChat(); }
  }
  function renderList() {
    const box = $('#chats');
    box.innerHTML = '';
    const q = chatQuery.trim().toLowerCase();
    const sorted = [...chats].sort((a, b) => {
      const pa = a.pinned ? 1 : 0, pb = b.pinned ? 1 : 0;
      if (pa !== pb) return pb - pa;          // pinned always on top
      return (b.updated || 0) - (a.updated || 0);
    });
    const shown = q ? sorted.filter(c => chatLabel(c).toLowerCase().includes(q)) : sorted;

    if (!shown.length) {
      if (q) {
        const empty = document.createElement('div');
        empty.className = 'list-empty';
        empty.textContent = L().noResults;
        box.appendChild(empty);
      }
      return;
    }

    for (const c of shown) {
      const row = document.createElement('div');
      row.className = 'item' + (c.id === active ? ' active' : '') + (c.pinned ? ' pinned' : '');

      // Pin on the LEFT (deliberately away from the delete button).
      const pin = document.createElement('button');
      pin.type = 'button';
      pin.className = 'pin' + (c.pinned ? ' on' : '');
      pin.title = c.pinned ? L().unpin : L().pin;
      pin.setAttribute('aria-label', pin.title);
      pin.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 3h6l-1 6 3.5 3.5V15H6.5v-2.5L10 9 9 3z"/><path d="M12 15v6"/></svg>';
      pin.onclick = (e) => {
        e.stopPropagation();
        c.pinned = !c.pinned;
        saveChats();
        renderList();
      };

      const t = document.createElement('span');
      t.className = 't';
      t.textContent = chatLabel(c);

      // Delete on the RIGHT: two clicks, so one stray click cannot wipe a chat.
      const x = document.createElement('button');
      x.type = 'button';
      x.className = 'del';
      x.textContent = '×';
      x.title = L().del;
      x.setAttribute('aria-label', L().del);
      x.onclick = (e) => {
        e.stopPropagation();
        if (x.dataset.armed === '1') { deleteChat(c); return; }
        x.dataset.armed = '1';
        x.classList.add('armed');
        x.title = L().delConfirm;
        setTimeout(() => {
          if (!x.isConnected) return;
          x.dataset.armed = '';
          x.classList.remove('armed');
          x.title = L().del;
        }, 2500);
      };

      row.append(pin, t, x);
      row.onclick = () => { active = c.id; renderList(); renderChat(); };
      box.appendChild(row);
    }
  }

  function traceHtml(list) {
    if (!list || !list.length) return '';
    return '<details class="trace" open><summary>' + list.length + ' tool call' + (list.length > 1 ? 's' : '') + '</summary>' +
      list.map(t => '<div class="t-row"><code>' + esc(t.name) + '</code> <span class="args">' + esc(t.args || '') + '</span>' +
        (t.result !== null && t.result !== undefined ? '<pre>' + esc(String(t.result).slice(0, 1500)) + '</pre>' : '<pre>…</pre>') +
        '</div>').join('') + '</details>';
  }

  function turnEl(msg) {
    const turn = document.createElement('div');
    turn.className = 'turn ' + msg.role;
    turn.innerHTML = '<div class="avatar"></div><div class="bubble"><div class="think" style="display:none"><details><summary>' + L().thinking + '</summary><pre></pre></details></div><div class="trace"></div><div class="body"></div><div class="meta-line"></div></div>';
    turn.querySelector('.avatar').textContent = msg.role === 'user' ? 'Ty' : 'A';
    const body = turn.querySelector('.body');
    body.innerHTML = md(msg.display !== undefined ? msg.display : (msg.content || ''));
    if (msg.attach && msg.attach.length) {
      const wrap = document.createElement('div');
      wrap.className = 'msg-attach';
      wrap.innerHTML = msg.attach.map(a => a.thumb
        ? '<img src="' + a.thumb + '" alt="" title="' + esc(a.name) + '">'
        : '<span class="file">' + esc(a.name) + '</span>').join('');
      const bub = turn.querySelector('.bubble');
      bub.insertBefore(wrap, body);
    }
    if (msg.reasoning) {
      const wrap = turn.querySelector('.think');
      wrap.style.display = '';
      wrap.querySelector('pre').textContent = msg.reasoning;
    }
    turn.querySelector('.trace').innerHTML = traceHtml(msg.toolTrace);
    if (msg.metrics) turn.querySelector('.meta-line').textContent = metricsLine(msg.metrics);
    return turn;
  }
  function renderChat() {
    const c = current();
    const pane = $('#chat');
    pane.innerHTML = '';
    if (!c || !c.msgs.length) {
      pane.innerHTML = '<div class="empty"><div><img class="logo-lg" src="logo.svg"><div class="big">' + L().emptyTitle + '</div><div>' + L().emptySub + '</div></div></div>';
      return;
    }
    for (const m of c.msgs) pane.appendChild(turnEl(m));
    pane.scrollTop = pane.scrollHeight;
  }

  function updateTurn(el, msg) {
    const body = el.querySelector('.body');
    body.innerHTML = md(msg.display !== undefined ? msg.display : (msg.content || ''));
    if (msg.reasoning) {
      const wrap = el.querySelector('.think');
      wrap.style.display = '';
      wrap.querySelector('pre').textContent = msg.reasoning;
    }
    const tr = el.querySelector('.trace');
    if (tr) tr.innerHTML = traceHtml(msg.toolTrace);
    const ml = el.querySelector('.meta-line');
    if (ml && msg.metrics) ml.textContent = metricsLine(msg.metrics);
    const pane = $('#chat');
    pane.scrollTop = pane.scrollHeight;
  }

  /* ---------------------------------------------------------------- models */
  async function loadModels() {
    try {
      const r = await fetch(settings.api + '/api/models');
      const j = await r.json();
      modelId = j.current || '';
      if (j.ctx) ctxLimit = j.ctx;
      $('#modelName').textContent = j.current || 'no model';
      $('#ctxChip').textContent = 'ctx ' + (j.ctx || '-');
      $('#sideModel').textContent = j.current || 'no model';
      $('#dot').classList.remove('bad');
      const cur = (j.models || []).find(m => m.name === j.current);
      if (cur && cur.reason) $('#modelName').textContent += ' · ' + cur.reason;
    } catch (e) {
      $('#dot').classList.add('bad');
      $('#sideModel').textContent = L().serverDown;
      $('#modelName').textContent = '—';
    }
  }

  async function pollMetrics() {
    try {
      const j = await (await fetch(settings.api + '/metrics')).json();
      const last = j.last, tot = j.total;
      const tr = I18N[settings.lang] || I18N.en;
      if (!tot || !tot.requests) { $('#metrics').textContent = tr.noReq; return; }
      $('#metrics').textContent = `ttft ${last.ttft_ms.toFixed(0)} ms · prefill ${last.prefill_tps.toFixed(0)} t/s · decode ${last.decode_tps.toFixed(1)} t/s  ·  ${tot.requests} req / ${tot.tokens_out} tok`;
    } catch { $('#metrics').textContent = '—'; }
  }

  /* ---------------------------------------------------------------- attachment */
  // Files come from three places: the attach button, drag & drop anywhere in the
  // window, and Ctrl+V from the clipboard. They are kept in memory only (the
  // model is text-only, so just the file names go into the prompt).
  function renderAttach() {
    const p = $('#attachPreview');
    if (!attached.length) { p.style.display = 'none'; p.innerHTML = ''; return; }
    p.style.display = 'flex';
    p.innerHTML = attached.map((a, i) =>
      '<div class="attach-chip">' + (a.url ? '<img src="' + a.url + '" alt="">' : '<span class="doc"></span>') +
      '<span class="nm">' + esc(a.name) + '</span>' +
      '<button class="x" data-i="' + i + '" title="Odobrat">×</button></div>').join('');
    p.querySelectorAll('button.x').forEach(b => {
      b.onclick = () => {
        const i = +b.dataset.i;
        if (attached[i] && attached[i].url) URL.revokeObjectURL(attached[i].url);
        attached.splice(i, 1);
        renderAttach();
      };
    });
  }
  function addFiles(files) {
    for (const f of files) {
      if (!f) continue;
      const isImg = /^image\//.test(f.type || '');
      const name = f.name || ('clipboard-' + new Date().toISOString().replace(/[:.]/g, '-') + '.png');
      attached.push({ name, url: isImg ? URL.createObjectURL(f) : null });
    }
    renderAttach();
  }
  $('#attach').onclick = () => $('#file').click();
  $('#file').onchange = (e) => { addFiles([...e.target.files]); e.target.value = ''; };
  let dragDepth = 0;
  const dropOv = $('#dropOverlay');
  document.addEventListener('dragenter', (e) => { e.preventDefault(); dragDepth++; if (dropOv) dropOv.classList.add('on'); });
  document.addEventListener('dragover', (e) => { e.preventDefault(); });
  document.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; if (dropOv) dropOv.classList.remove('on'); } });
  document.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    if (dropOv) dropOv.classList.remove('on');
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) addFiles([...e.dataTransfer.files]);
  });
  document.addEventListener('paste', (e) => {
    if (!e.clipboardData) return;
    const files = [...e.clipboardData.items].filter(it => it.kind === 'file')
      .map(it => it.getAsFile()).filter(Boolean);
    if (files.length) { e.preventDefault(); addFiles(files); }
  });

  /* ---------------------------------------------------------------- context */
  function showCtxBar(on) {
    const b = $('#ctxBar');
    if (b) b.style.display = on ? 'flex' : 'none';
  }
  function updateCtx(m) {
    if (!m) return;
    const used = (m.prompt_tokens || 0) + (m.gen_tokens || 0);
    const chip = $('#ctxChip');
    if (chip) chip.textContent = 'ctx ' + (used / 1000).toFixed(1) + 'k / ' + (ctxLimit / 1000).toFixed(0) + 'k';
    showCtxBar(used > ctxLimit * 0.85);
  }
  function makeThumb(url) {
    return new Promise((res) => {
      const img = new Image();
      img.onload = () => {
        const max = 220;
        const s = Math.min(1, max / Math.max(img.width, img.height));
        const c = document.createElement('canvas');
        c.width = Math.max(1, Math.round(img.width * s));
        c.height = Math.max(1, Math.round(img.height * s));
        const g = c.getContext('2d');
        g.drawImage(img, 0, 0, c.width, c.height);
        try { res(c.toDataURL('image/jpeg', 0.72)); } catch { res(null); }
      };
      img.onerror = () => res(null);
      img.src = url;
    });
  }

  async function growCtx() {
    const next = Math.min(262144, Math.max(16384, ctxLimit * 2));
    const btn = $('#ctxGrow');
    const label = btn.textContent;
    btn.disabled = true;
    btn.textContent = 'nacitavam ' + Math.round(next / 1024) + 'k…';
    let ok = false;
    try {
      const r = await fetch(settings.api + '/api/load', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: modelId, ctx: next })
      });
      const j = await r.json();
      if (j.ok) {
        ctxLimit = j.ctx || next;
        ok = true;
        $('#ctxChip').textContent = 'ctx 0.0k / ' + (ctxLimit / 1000).toFixed(0) + 'k';
        showCtxBar(false);
      } else {
        btn.textContent = 'zlyhalo: ' + (j.error || '');
      }
    } catch (e) {
      btn.textContent = 'zlyhalo';
    }
    btn.disabled = false;
    if (ok) btn.textContent = label;
  }
  async function compactChat() {
    const c = current();
    if (!c || !c.msgs.length) return;
    const txt = c.msgs.map(m => (m.role === 'user' ? 'Pouzivatel: ' : 'Asistent: ') +
      ((m.content || '') + (m.reasoning ? ' (' + m.reasoning + ')' : ''))).join('\n').slice(-14000);
    const btn = $('#ctxCompact');
    btn.disabled = true;
    btn.textContent = 'zhrnujem…';
    try {
      const res = await fetch(settings.api + '/v1/chat/completions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: 'x', max_tokens: 400, temperature: 0.2, stream: false, no_think: true,
          messages: [
            { role: 'system', content: 'Zhrn obsah rozhovoru v slovencine. Zachovaj fakty, mena, cisla, rozhodnutia a otvorene ulohy. Max 12 odrazok.' },
            { role: 'user', content: txt }
          ]
        })
      });
      const j = await res.json();
      const sum = (j.choices && j.choices[0] && j.choices[0].message && j.choices[0].message.content) || '';
      if (sum) {
        c.msgs = [
          { role: 'user', content: '[Zhrnutie predchadzajuceho rozhovoru]\n' + sum },
          { role: 'assistant', content: 'Rozumiem. Pokracujeme so zhrnutim v kontexte.' }
        ];
        saveChats(); renderList(); renderChat();
        $('#ctxChip').textContent = 'ctx 0.0k / ' + (ctxLimit / 1000).toFixed(0) + 'k';
        showCtxBar(false);
      }
    } catch (e) { /* ignore */ }
    btn.disabled = false;
    btn.textContent = 'Kompaktovat kontext';
  }
  $('#ctxGrow').onclick = growCtx;
  $('#ctxCompact').onclick = compactChat;

  /* ---------------------------------------------------------------- send */
  function history(c, skip) {
    const sys = {
      role: 'system',
      content: settings.lang === 'sk'
        ? 'Odpovedaj v slovenčine, ak používateľ píše po slovensky. Buď stručný a konkrétny.'
        : 'Answer in English unless the user writes in another language. Be concise and concrete.'
    };
    const out = settings.raw ? [] : [sys];
    for (const m of c.msgs) {
      if (m === skip) continue;
      if (m.role === 'assistant' && m.reasoning) out.push({ role: 'assistant', content: m.reasoning + '</think>\n\n' + m.content });
      else out.push({ role: m.role, content: m.content });
    }
    return out;
  }

  function enabledTools() {
    const t = settings.tools || {};
    return [
      t.fetch && { type: 'function', function: { name: 'fetch_url', description: 'Fetch a URL from the internet and return its text content.', parameters: { type: 'object', properties: { url: { type: 'string', description: 'Full http(s) URL' } }, required: ['url'] } } },
      t.search && { type: 'function', function: { name: 'web_search', description: 'Search the web (DuckDuckGo) and return result snippets as text.', parameters: { type: 'object', properties: { query: { type: 'string' } }, required: ['query'] } } },
      t.time && { type: 'function', function: { name: 'get_time', description: 'Return the current local date and time.', parameters: { type: 'object', properties: {} } } }
    ].filter(Boolean);
  }

  async function runTool(tc) {
    const name = tc.function && tc.function.name;
    let args = {};
    try { args = JSON.parse((tc.function && tc.function.arguments) || '{}'); } catch {}
    const sig = (ctrl && ctrl.signal) ? ctrl.signal : undefined;
    const withTimeout = () => (typeof AbortSignal !== 'undefined' && AbortSignal.any && typeof AbortSignal.timeout === 'function')
      ? AbortSignal.any(sig ? [sig, AbortSignal.timeout(20000)] : [AbortSignal.timeout(20000)])
      : sig;
    if (name === 'get_time') return new Date().toString();
    if (name === 'fetch_url') {
      const r = await fetch(settings.api + '/api/fetch?url=' + encodeURIComponent(args.url || ''), { signal: withTimeout() });
      return (await r.text()).slice(0, 16000);
    }
    if (name === 'web_search') {
      const r = await fetch(settings.api + '/api/search?q=' + encodeURIComponent(args.query || ''), { signal: withTimeout() });
      return (await r.text()).slice(0, 16000);
    }
    return 'unknown tool';
  }

  function metricsLine(m) {
    if (!m) return '';
    const tps = (v) => (typeof v === 'number' ? v.toFixed(v < 10 ? 1 : 0) : '–');
    const sec = (v) => (typeof v === 'number' ? (v / 1000).toFixed(2) : '–');
    return '⚡ ' + tps(m.prefill_tps) + ' t/s prefill · ' + tps(m.decode_tps) + ' t/s decode · ttft ' + sec(m.ttft_ms) +
      ' s · ' + m.prompt_tokens + '+' + m.gen_tokens + ' tok';
  }

  // A tool result (a whole web page) must not be poured into the context: it is
  // condensed into a short summary first. The full text stays in the trace panel.
  async function condenseToolResult(name, text) {
    if (!text || text.length < 1200) return text;
    try {
      const res = await fetch(settings.api + '/v1/chat/completions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: 'x', max_tokens: 360, temperature: 0.2, stream: false, no_think: true,
          messages: [
            { role: 'system', content: 'Zhrň výsledok nástroja pre ďalšie použitie. Max 6 odrážok. Zachovaj čísla, mená, dátumy a URL. Nič si nevymýšľaj, iba zhrň.' },
            { role: 'user', content: 'Nástroj: ' + name + '\n\n' + text.slice(0, 12000) }
          ]
        }),
        signal: ctrl ? ctrl.signal : undefined
      });
      const j = await res.json();
      const s = (j.choices && j.choices[0] && j.choices[0].message && j.choices[0].message.content) || '';
      if (s.trim()) return s.trim() + '\n\n[plny vystup nastroja je v trace paneli]';
    } catch (e) { /* fall through */ }
    return text.slice(0, 4000);
  }

  async function toolLoop(c, assistant, el) {
    const tools = enabledTools();
    const sk = settings.lang === 'sk';
    const sysText = (sk
      ? 'Si slovensky asistent. Vzdy odpovedaj po slovensky, aj ked je kontext alebo historia v anglictine. ' +
        'Bud strucny a konkretny. Ak potrebujes aktualne informacie alebo internet, pouzi nastroje fetch_url a web_search.\n\n' +
        'Priklady:\nOtazka: Je jablko zelenina?\nOdpoved: Nie, jablko je ovocie - vyvija sa z kvetu a obsahuje semienka.\n\n' +
        'Otazka: Ake je hlavne mesto Slovenska?\nOdpoved: Hlavne mesto Slovenska je Bratislava.'
      : 'Answer in the language of the user\'s last message; if it is Slovak, answer in Slovak. Be concise and concrete. ' +
        'If you need current information or internet access, call fetch_url / web_search.\n\n' +
        'Examples:\nQ: Je jablko zelenina?\nA: Nie, jablko je ovocie - vyvija sa z kvetu a obsahuje semienka.\n\n' +
        'Q: What is the capital of Slovakia?\nA: Bratislava.');
    const msgs = [{ role: 'system', content: sysText }];
    for (const m of c.msgs) {
      if (m === assistant) continue;
      if (m.role === 'assistant' && m.reasoning) msgs.push({ role: 'assistant', content: m.reasoning + '</think>\n\n' + m.content });
      else msgs.push({ role: m.role, content: m.content });
    }
    const t0 = performance.now();
    let ntok = 0;
    let label = 'preparing…';
    const timer = setInterval(() => {
      if (!assistant.metrics)
        el.querySelector('.meta-line').textContent = label + ' · ' + ((performance.now() - t0) / 1000).toFixed(0) + ' s';
    }, 500);
    try {
    for (let round = 0; round < 4; round++) {
      label = round ? 'tool round ' + (round + 1) : 'preparing…';
      $('#hint').textContent = round ? 'tool round ' + (round + 1) + '…' : '…';
      const res = await fetch(settings.api + '/v1/chat/completions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: 'x', messages: msgs, tools, tool_choice: 'auto',
          max_tokens: settings.maxtok, temperature: settings.temp,
          top_p: settings.topp, top_k: settings.topk, stream: true,
          no_think: !!settings.nothink
        }),
        signal: ctrl ? ctrl.signal : undefined
      });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const reader = res.body.getReader(), dec = new TextDecoder();
      let buf = '', tcs = [], fin = null;
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf('\n\n')) >= 0) {
          const block = buf.slice(0, i); buf = buf.slice(i + 2);
          let data = '';
          for (const line of block.split('\n')) if (line.startsWith('data:')) data += line.slice(5).trim();
          if (!data || data === '[DONE]') continue;
          let j; try { j = JSON.parse(data); } catch { continue; }
          const ch = j.choices && j.choices[0];
          const met = j.aultrai || (ch && ch.delta && ch.delta.aultrai);
          if (met) { assistant.metrics = met; el.querySelector('.meta-line').textContent = metricsLine(met); updateCtx(met); }
          if (!ch) continue;
          const d = ch.delta || {};
          if (d.reasoning_content) { assistant.reasoning += d.reasoning_content; updateTurn(el, assistant); }
          if (d.content) {
            assistant.content += d.content; ntok++;
            const dt = (performance.now() - t0) / 1000;
            $('#hint').textContent = ntok + ' tok · ' + (ntok / dt).toFixed(1) + ' t/s';
            updateTurn(el, assistant);
          }
          if (d.tool_calls) for (const tc of d.tool_calls) {
            const k = tc.index || 0;
            const cur = tcs[k] || (tcs[k] = { id: '', type: 'function', function: { name: '', arguments: '' } });
            if (tc.id) cur.id = tc.id;
            if (tc.function) {
              if (tc.function.name) cur.function.name = tc.function.name;
              if (tc.function.arguments) cur.function.arguments += tc.function.arguments;
            }
          }
          if (ch.finish_reason) fin = ch.finish_reason;
        }
      }
      tcs = tcs.filter(Boolean);
      if (!tcs.length) return;
      msgs.push({ role: 'assistant', content: assistant.content || '', tool_calls: tcs });
      for (const tc of tcs) {
        const tname = (tc.function && tc.function.name) || 'tool';
        label = '🔧 ' + tname + '…';
        $('#hint').textContent = label;
        const entry = { name: tname, args: (tc.function && tc.function.arguments) || '', result: null };
        if (!assistant.toolTrace) assistant.toolTrace = [];
        assistant.toolTrace.push(entry);
        updateTurn(el, assistant);
        let out;
        try { out = await runTool(tc); } catch (e) { out = 'tool error: ' + e.message; }
        entry.result = out.slice(0, 4000);
        updateTurn(el, assistant);
        const forModel = await condenseToolResult(tname, out);
        msgs.push({ role: 'tool', tool_call_id: tc.id, content: forModel });
      }
      // next tool round streams a fresh answer into the same bubble
      assistant.content = '';
      assistant.reasoning = '';
      updateTurn(el, assistant);
    }
    } finally {
      clearInterval(timer);
      el.querySelector('.meta-line').textContent = metricsLine(assistant.metrics);
    }
  }

  async function streamOnce(c, assistant, el) {
    const t0 = performance.now();
    let ntok = 0;
    const res = await fetch(settings.api + '/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: history(c, assistant),
        n_predict: settings.maxtok, temp: settings.temp,
        top_k: settings.topk, top_p: settings.topp,
        no_think: settings.nothink, raw: settings.raw
      }),
      signal: ctrl.signal
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf('\n\n')) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        let ev = 'message', data = '';
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) ev = line.slice(6).trim();
          else if (line.startsWith('data:')) data += line.slice(5).trim();
        }
        if (!data) continue;
        let j; try { j = JSON.parse(data); } catch { continue; }
        if (ev === 'think') { assistant.reasoning += j.t; updateTurn(el, assistant); }
        else if (ev === 'tok') {
          assistant.content += j.t; ntok++; updateTurn(el, assistant);
          const dt = (performance.now() - t0) / 1000;
          $('#hint').textContent = ntok + ' tok · ' + (ntok / dt).toFixed(1) + ' t/s';
        } else if (ev === 'meta') {
          $('#hint').textContent = 'prefill ' + j.prompt_tokens + ' tok…';
        } else if (ev === 'done') {
          el.querySelector('.meta-line').textContent =
            `ttft ${j.ttft_ms.toFixed(0)} ms · prefill ${j.prefill_tps.toFixed(0)} t/s (${j.prompt_tokens} tok) · decode ${j.decode_tps.toFixed(1)} t/s (${j.gen_tokens} tok)`;
          updateCtx(j);
        } else if (ev === 'error') {
          assistant.content += '\n[error] ' + j.error; updateTurn(el, assistant);
        }
      }
    }
  }

  async function send() {
    const raw = $('#input').value.trim();
    const c = current();
    if ((!raw && !attached.length) || busy || !c) return;

    const names = attached.map(a => a.name);
    const text = raw + (names.length ? (raw ? '\n\n' : '') + '[prilozene subory: ' + names.join(', ') + ']' : '');
    const atts = [];
    for (const a of attached) atts.push({ name: a.name, thumb: a.url ? await makeThumb(a.url) : null });
    $('#input').value = '';
    autoGrow();
    for (const a of attached) if (a.url) URL.revokeObjectURL(a.url);
    attached = [];
    renderAttach();

    const user = { role: 'user', content: text, display: raw, attach: atts, reasoning: '' };
    c.msgs.push(user);
    c.title = titleOf(c);
    c.updated = Date.now();
    const assistant = { role: 'assistant', content: '', reasoning: '', toolTrace: [] };
    c.msgs.push(assistant);
    saveChats(); renderList(); renderChat();

    const el = $('#chat').lastElementChild;
    busy = true; $('#send').disabled = true; $('#stop').disabled = false;
    ctrl = new AbortController();
    if (el) el.classList.add('streaming');

    try {
      if (settings.raw) await streamOnce(c, assistant, el);
      else await toolLoop(c, assistant, el);
    } catch (e) {
      if (e.name !== 'AbortError') { assistant.content += '\n[error] ' + e.message; updateTurn(el, assistant); }
    } finally {
      busy = false; $('#send').disabled = false; $('#stop').disabled = true; ctrl = null;
      if (el) el.classList.remove('streaming');
      $('#hint').textContent = '';
      c.updated = Date.now();
      saveChats(); renderList();
    }
  }

  /* ---------------------------------------------------------------- settings */
  function openSettings() {
    fillModels();
    $('#api').value = settings.api;
    $('#temp').value = settings.temp;
    $('#topk').value = settings.topk;
    $('#topp').value = settings.topp;
    $('#maxtok').value = settings.maxtok;
    $('#nothink').checked = !!settings.nothink;
    $('#raw').checked = !!settings.raw;
    const tl = settings.tools || {};
    $('#toolFetch').checked = !!tl.fetch;
    $('#toolSearch').checked = !!tl.search;
    $('#toolTime').checked = !!tl.time;
    $('#anim').checked = settings.anim !== false;
    document.body.classList.toggle('no-anim', settings.anim === false);
    $('#dark').checked = settings.theme !== 'light';
    document.body.classList.toggle('dark', settings.theme !== 'light');
    $('#modal').classList.add('open');
  }
  $('#settings').onclick = openSettings;
  $('#closeSettings').onclick = () => $('#modal').classList.remove('open');
  $('#modal').onclick = (e) => { if (e.target.id === 'modal') $('#modal').classList.remove('open'); };
  $('#saveSettings').onclick = () => {
    settings = {
      api: ($('#api').value || DEFAULTS.api).replace(/\/+$/, ''),
      temp: +$('#temp').value, topk: +$('#topk').value,
      topp: +$('#topp').value, maxtok: +$('#maxtok').value,
      nothink: $('#nothink').checked, raw: $('#raw').checked,
      lang: settings.lang,
      anim: $('#anim').checked,
      theme: $('#dark').checked ? 'dark' : 'light',
      tools: { fetch: $('#toolFetch').checked, search: $('#toolSearch').checked, time: $('#toolTime').checked }
    };
    document.body.classList.toggle('no-anim', settings.anim === false);
    document.body.classList.toggle('dark', settings.theme !== 'light');
    saveSettings();
    $('#modal').classList.remove('open');
    applyI18n(); loadModels(); pollMetrics();
  };
  $('#resetSettings').onclick = () => {
    settings = { ...DEFAULTS, lang: settings.lang }; saveSettings(); openSettings(); loadModels();
  };
  $('#lang').onclick = () => {
    settings.lang = settings.lang === 'sk' ? 'en' : 'sk';
    saveSettings(); applyI18n(); renderList(); renderChat();
  };

  /* ---------------------------------------------------------------- misc */
  function autoGrow() {
    const t = $('#input');
    t.style.height = 'auto';
    t.style.height = Math.min(220, t.scrollHeight) + 'px';
  }
  $('#input').addEventListener('input', autoGrow);
  $('#input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
  });
  $('#send').onclick = send;
  $('#newchat').onclick = newChat;
  $('#chatSearch').addEventListener('input', (e) => {
    chatQuery = e.target.value || '';
    renderList();
  });
  $('#chatSearch').addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      e.target.value = '';
      chatQuery = '';
      renderList();
    }
  });
  $('#stop').onclick = () => {
    fetch(settings.api + '/api/stop', { method: 'POST' }).catch(() => {});
    if (ctrl) ctrl.abort();
  };
  $('#menu').onclick = () => document.querySelector('.side').classList.toggle('open');

  /* boot */
  if (!chats.length) newChat();
  else { renderList(); renderChat(); }
  applyI18n();
  document.body.classList.toggle('no-anim', settings.anim === false);
  document.body.classList.toggle('dark', settings.theme !== 'light');
  loadModels(); pollMetrics(); setInterval(pollMetrics, 2500);
  setInterval(loadModels, 15000);

  /* soft floating particles behind the chat */
  (function background() {
    const cv = document.getElementById('bg');
    if (!cv) return;
    const cx = cv.getContext('2d');
    let W = 0, H = 0, ps = [];
    const resize = () => { W = cv.width = innerWidth; H = cv.height = innerHeight; };
    const init = () => {
      ps = Array.from({ length: 60 }, () => ({
        x: Math.random() * W, y: Math.random() * H,
        r: 2.0 + Math.random() * 6.5,
        vx: (Math.random() - .5) * .14, vy: .05 + Math.random() * .18,
        a: .10 + Math.random() * .22,
        h: Math.random() < .70 ? 212 : (Math.random() < .65 ? 190 : 36)
      }));
    };
    const tick = () => {
      cx.clearRect(0, 0, W, H);
      for (const p of ps) {
        p.x += p.vx; p.y += p.vy;
        if (p.y > H + 30) { p.y = -30; p.x = Math.random() * W; }
        if (p.x > W + 30) p.x = -30;
        if (p.x < -30) p.x = W + 30;
        const r = p.r * 2.4;
        const g = cx.createRadialGradient(p.x, p.y, 0, p.x, p.y, r);
        g.addColorStop(0, `hsla(${p.h},90%,62%,${p.a})`);
        g.addColorStop(1, 'hsla(0,0%,100%,0)');
        cx.fillStyle = g;
        cx.beginPath(); cx.arc(p.x, p.y, r, 0, 6.2832); cx.fill();
      }
      requestAnimationFrame(tick);
    };
    resize(); init(); tick();
    addEventListener('resize', () => { resize(); init(); });
  })();
})();
