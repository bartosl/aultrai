/* Scheduled tasks panel (settings sheet).
 *
 * The scheduler lives in the aultrai server: a task runs even with this window
 * closed, as long as the server is up and a model is loaded. This file only
 * talks to /api/schedules* and renders the list/editor; the pure helpers
 * (cronSummary, buildCron, validateTask, daysLabel) are exported for
 * tests/web/schedules_test.mjs.
 */
(function (root) {
  'use strict';

  const DAY_NAMES = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
  const DAY_ORDER = [1, 2, 3, 4, 5, 6, 0]; // Monday first in the picker

  function daysLabel(days) {
    if (!Array.isArray(days) || !days.length || days.length === 7) return 'every day';
    const has = (d) => days.indexOf(d) >= 0;
    if (days.length === 5 && [1, 2, 3, 4, 5].every(has)) return 'Mon-Fri';
    if (days.length === 2 && has(0) && has(6)) return 'weekends';
    return days.slice().sort((a, b) => a - b).map((d) => DAY_NAMES[d] || '?').join(', ');
  }

  function cronSummary(cron) {
    const c = cron || {};
    if (c.every_minutes) return 'every ' + c.every_minutes + ' min';
    if (c.once) return 'once at ' + c.once;
    return daysLabel(c.days) + ' at ' + (c.at || '??:??');
  }

  function pad2(n) { return (n < 10 ? '0' : '') + n; }

  // Form values -> the cron object the server stores.
  function buildCron(form) {
    const f = form || {};
    if (f.kind === 'every') {
      const n = Math.round(Number(f.every));
      return { every_minutes: Math.max(1, Math.min(10080, n || 60)) };
    }
    if (f.kind === 'once') return { once: String(f.once || '').replace('T', ' ').slice(0, 16) };
    const c = { at: /^\d{2}:\d{2}$/.test(String(f.at)) ? String(f.at) : '07:00' };
    if (Array.isArray(f.days) && f.days.length > 0 && f.days.length < 7) c.days = f.days.slice();
    return c;
  }

  // Returns an error string, or '' when the task can be sent.
  function validateTask(t) {
    if (!t || typeof t !== 'object') return 'task must be an object';
    if (!String(t.name || '').trim()) return 'name is required';
    if (!String(t.prompt || '').trim()) return 'prompt is required';
    const c = t.cron || {};
    if (c.every_minutes != null) {
      const n = Number(c.every_minutes);
      if (!(n >= 1 && n <= 10080)) return 'every N minutes must be 1..10080';
      return '';
    }
    if ('once' in c) {
      if (!/^\d{4}-\d{2}-\d{2} [0-2]\d:[0-5]\d$/.test(c.once)) return 'once needs a date and time';
      return '';
    }
    if (!/^([01]\d|2[0-3]):[0-5]\d$/.test(String(c.at || ''))) return 'time must be HH:MM';
    if (Array.isArray(c.days))
      for (const d of c.days) if (!(d >= 0 && d <= 6)) return 'days must be 0..6';
    return '';
  }

  const api = { DAY_NAMES, DAY_ORDER, daysLabel, cronSummary, buildCron, validateTask };
  root.AulSched = api;
  if (typeof document === 'undefined') return; // node test: helpers only

  const $ = (s) => document.querySelector(s);
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  };
  const apiRoot = () =>
    root.AulApp && root.AulApp.apiRoot ? root.AulApp.apiRoot()
      : (location.protocol === 'http:' || location.protocol === 'https:' ? location.origin : '');
  const toast = (m, bad) => {
    if (root.AulApp && root.AulApp.toast) return root.AulApp.toast(m, bad);
  };

  let tasks = [];
  let server = {};
  let editing = null; // task id being edited, '' for a new task, null for closed
  let pollTimer = null;

  async function call(path, opts) {
    const o = opts || {};
    if (o.body) {
      o.headers = { 'Content-Type': 'application/json' };
      o.body = JSON.stringify(o.body);
    }
    const r = await fetch(apiRoot() + path, o);
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || 'HTTP ' + r.status);
    return j;
  }

  async function refresh() {
    const list = $('#schedList');
    if (!list) return;
    try {
      const j = await call('/api/schedules');
      tasks = Array.isArray(j.tasks) ? j.tasks : [];
      server = j.server || {};
      renderStatus();
      renderList();
    } catch (e) {
      list.innerHTML = '';
      list.appendChild(el('div', 'muted-note', 'Waiting for server…'));
      const st = $('#schedStatus');
      if (st) st.textContent = 'Start the aultrai server to manage scheduled tasks.';
    }
  }

  function renderStatus() {
    const st = $('#schedStatus');
    if (!st) return;
    st.classList.remove('bad-note');
    if (server.scheduler === false) {
      st.textContent = 'Scheduler is not running - restart the server.';
      st.classList.add('bad-note');
    } else if (server.loading) {
      st.textContent = 'Model is loading… tasks wait for it.';
    } else if (!server.model_loaded) {
      st.textContent = 'No model loaded - due tasks are marked "missed". Load a model in Models.';
      st.classList.add('bad-note');
    } else {
      st.textContent = 'Server running · model: ' + (server.model || 'loaded') + ' · tasks run even when this window is closed.';
    }
  }

  function statusChip(t) {
    const s = String(t.last_status || '');
    if (!s) return el('span', 'sched-badge idle', 'never ran');
    const cls = s === 'ok' ? 'ok' : (s === 'running' ? 'running' : 'bad');
    const when = t.last_run ? ' · ' + t.last_run : '';
    const ms = t.last_ms ? ' · ' + Math.round(t.last_ms) + ' ms' : '';
    return el('span', 'sched-badge ' + cls, s + when + ms);
  }

  function renderList() {
    const list = $('#schedList');
    if (!list) return;
    list.innerHTML = '';
    if (!tasks.length) {
      list.appendChild(el('div', 'muted-note', 'No scheduled tasks yet.'));
      return;
    }
    for (const t of tasks) {
      const card = el('div', 'sched-item');
      card.dataset.id = t.id;
      const head = el('div', 'sched-item-head');
      const tog = el('label', 'switch sched-toggle');
      const cb = el('input');
      cb.type = 'checkbox';
      cb.checked = t.enabled !== false;
      cb.dataset.act = 'toggle';
      tog.appendChild(cb);
      tog.appendChild(el('span', 'sched-name', t.name || t.id));
      head.appendChild(tog);
      head.appendChild(el('span', 'chip ghost', cronSummary(t.cron)));
      head.appendChild(statusChip(t));
      card.appendChild(head);
      card.appendChild(el('div', 'sched-prompt', t.prompt || ''));
      const acts = el('div', 'sched-item-actions');
      for (const [act, label] of [['run', 'Run now'], ['edit', 'Edit'], ['last', 'Last output'], ['del', 'Delete']]) {
        const b = el('button', 'ghost sched-btn', label);
        b.dataset.act = act;
        acts.appendChild(b);
      }
      acts.appendChild(el('span', 'muted-note sched-flags',
        (t.tools === false ? 'tools off' : 'tools on') +
        (t.mcp === false ? ' · mcp off' : ' · mcp on')));
      card.appendChild(acts);
      const out = el('pre', 'sched-out');
      out.hidden = true;
      card.appendChild(out);
      list.appendChild(card);
    }
  }

  function bindList() {
    const list = $('#schedList');
    if (!list) return;
    list.addEventListener('change', async (e) => {
      const cb = e.target;
      if (!cb || cb.dataset.act !== 'toggle') return;
      const id = cb.closest('.sched-item').dataset.id;
      cb.disabled = true;
      try {
        await call('/api/schedules/' + encodeURIComponent(id), { method: 'PUT', body: { enabled: cb.checked } });
        toast('Task ' + (cb.checked ? 'enabled' : 'disabled'));
        refresh();
      } catch (err) {
        cb.checked = !cb.checked;
        toast(err.message, true);
      } finally {
        cb.disabled = false;
      }
    });
    list.addEventListener('click', async (e) => {
      const b = e.target.closest('button[data-act]');
      if (!b) return;
      const card = b.closest('.sched-item');
      const id = card.dataset.id;
      const t = tasks.find((x) => x.id === id);
      const act = b.dataset.act;
      if (act === 'edit') return openEditor(t || null);
      if (act === 'del') {
        if (!confirm('Delete scheduled task "' + (t ? t.name : id) + '"?')) return;
        try {
          await call('/api/schedules/' + encodeURIComponent(id), { method: 'DELETE' });
          toast('Task deleted');
          refresh();
        } catch (err) {
          toast(err.message, true);
        }
        return;
      }
      if (act === 'run') {
        try {
          const before = t ? t.last_run : '';
          await call('/api/schedules/' + encodeURIComponent(id) + '/run', { method: 'POST' });
          toast('Task queued - it runs on the server');
          watchRun(id, before, card);
        } catch (err) {
          toast(err.message, true);
        }
        return;
      }
      if (act === 'last') return showLast(id, card);
    });
  }

  function watchRun(id, before, card) {
    const out = card.querySelector('.sched-out');
    let n = 0;
    clearInterval(pollTimer);
    pollTimer = setInterval(async () => {
      n++;
      try {
        const j = await call('/api/schedules/' + encodeURIComponent(id) + '/last');
        // The claim writes last_run with status "running"; wait for a final one.
        if (j.last_status === 'running') return;
        if (j.last_run && j.last_run !== before) {
          clearInterval(pollTimer);
          pollTimer = null;
          if (out) {
            out.hidden = false;
            out.textContent = j.output || ('status: ' + j.last_status + (j.last_status === 'missed' ? ' (no model loaded or engine busy)' : ''));
          }
          refresh();
        }
      } catch (_) {
        /* keep polling */
      }
      if (n > 60) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
    }, 3000);
  }

  async function showLast(id, card) {
    const out = card.querySelector('.sched-out');
    try {
      const j = await call('/api/schedules/' + encodeURIComponent(id) + '/last');
      out.hidden = false;
      out.textContent = j.output || ('No output yet. status: ' + (j.last_status || 'never ran') +
        (j.last_status === 'missed' ? ' (no model loaded, or the engine was busy for over 10 minutes)' : ''));
    } catch (err) {
      toast(err.message, true);
    }
  }

  // ---------------------------------------------------------------- editor --
  function dayPicker(days) {
    const box = $('#schedDays');
    if (!box) return;
    box.innerHTML = '';
    for (const d of DAY_ORDER) {
      const lab = el('label', 'sched-day');
      const cb = el('input');
      cb.type = 'checkbox';
      cb.value = String(d);
      cb.checked = Array.isArray(days) ? days.indexOf(d) >= 0 : true;
      cb.dataset.day = String(d);
      lab.appendChild(cb);
      lab.appendChild(el('span', null, DAY_NAMES[d]));
      box.appendChild(lab);
    }
  }

  function syncKind() {
    const kind = $('#schedKind').value;
    $('#schedDailyRow').hidden = kind !== 'daily';
    $('#schedEveryRow').hidden = kind !== 'every';
    $('#schedOnceRow').hidden = kind !== 'once';
  }

  function openEditor(t) {
    editing = t ? t.id : '';
    $('#schedEditor').hidden = false;
    $('#schedName').value = t ? t.name || '' : '';
    $('#schedPrompt').value = t ? t.prompt || '' : '';
    const cron = (t && t.cron) || {};
    const kind = cron.every_minutes ? 'every' : (cron.once ? 'once' : 'daily');
    $('#schedKind').value = kind;
    $('#schedAt').value = cron.at || '07:00';
    $('#schedEvery').value = String(cron.every_minutes || 60);
    $('#schedOnce').value = cron.once ? cron.once.replace(' ', 'T') : '';
    dayPicker(cron.days);
    $('#schedTools').checked = t ? t.tools !== false : true;
    $('#schedMcp').checked = t ? t.mcp !== false : true;
    $('#schedConv').value = t ? t.conv || '' : 'scheduled';
    $('#schedEnabled').checked = t ? t.enabled !== false : true;
    $('#schedEditorHint').textContent = editing
      ? 'Editing ' + (t.name || t.id) + ' - the run history is kept.'
      : 'The task runs on the server: keep the server running with a loaded model.';
    syncKind();
    $('#schedEditor').scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }

  function closeEditor() {
    editing = null;
    $('#schedEditor').hidden = true;
  }

  function formTask() {
    const days = Array.from(document.querySelectorAll('#schedDays input[data-day]:checked'))
      .map((c) => Number(c.dataset.day));
    const t = {
      name: $('#schedName').value.trim(),
      prompt: $('#schedPrompt').value,
      cron: buildCron({
        kind: $('#schedKind').value,
        at: $('#schedAt').value,
        days,
        every: $('#schedEvery').value,
        once: $('#schedOnce').value
      }),
      tools: $('#schedTools').checked,
      mcp: $('#schedMcp').checked,
      conv: $('#schedConv').value.trim() || 'scheduled',
      enabled: $('#schedEnabled').checked
    };
    return t;
  }

  async function saveEditor() {
    const t = formTask();
    const bad = validateTask(t);
    const hint = $('#schedEditorHint');
    if (bad) {
      hint.textContent = bad;
      hint.classList.add('bad-note');
      return;
    }
    hint.classList.remove('bad-note');
    try {
      if (editing) await call('/api/schedules/' + encodeURIComponent(editing), { method: 'PUT', body: t });
      else await call('/api/schedules', { method: 'POST', body: t });
      toast(editing ? 'Task saved' : 'Task created');
      closeEditor();
      refresh();
    } catch (e) {
      hint.textContent = e.message;
      hint.classList.add('bad-note');
    }
  }

  function init() {
    if (!$('#schedList')) return;
    bindList();
    $('#schedAdd').onclick = () => openEditor(null);
    $('#schedRefresh').onclick = refresh;
    $('#schedCancel').onclick = closeEditor;
    $('#schedSave').onclick = saveEditor;
    $('#schedKind').onchange = syncKind;
    for (const id of ['settings', 'openSched', 'railSched']) {
      const b = $('#' + id);
      if (b) b.addEventListener('click', refresh);
    }
    refresh();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})(typeof window !== 'undefined' ? window : globalThis);
