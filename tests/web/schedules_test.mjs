/* Scheduled-tasks UI contract: cron summary/labels, form -> cron, validation,
 * and the wiring in index.html/app.js/build_webui.py.
 * Run: node tests/web/schedules_test.mjs
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, '..', '..');
const src = readFileSync(path.join(root, 'web', 'schedules.js'), 'utf8');
const ctx = vm.createContext({});
vm.runInContext(src, ctx);
const S = ctx.AulSched;

let pass = 0, fail = 0;
function ok(cond, name, detail) {
  if (cond) { pass++; console.log('[ OK ] ' + name); }
  else { fail++; console.log('[FAIL] ' + name + (detail ? ' — ' + detail : '')); }
}

// --- day labels ------------------------------------------------------------
ok(S.daysLabel([]) === 'every day', 'days: empty = every day');
ok(S.daysLabel([0, 1, 2, 3, 4, 5, 6]) === 'every day', 'days: all seven = every day');
ok(S.daysLabel([1, 2, 3, 4, 5]) === 'Mon-Fri', 'days: weekdays');
ok(S.daysLabel([0, 6]) === 'weekends', 'days: weekends');
ok(S.daysLabel([0]) === 'Sun', 'days: Sunday');
ok(S.daysLabel([3, 1]) === 'Mon, Wed', 'days: sorted names', S.daysLabel([3, 1]));

// --- cron summary ----------------------------------------------------------
ok(S.cronSummary({ at: '07:00' }) === 'every day at 07:00', 'summary: daily');
ok(S.cronSummary({ at: '07:00', days: [1, 2, 3, 4, 5] }) === 'Mon-Fri at 07:00', 'summary: weekday set');
ok(S.cronSummary({ every_minutes: 30 }) === 'every 30 min', 'summary: every N');
ok(S.cronSummary({ once: '2026-12-13 07:00' }) === 'once at 2026-12-13 07:00', 'summary: once');
ok(S.cronSummary(null) === 'every day at ??:??', 'summary: missing cron is explicit');

// --- form -> cron ----------------------------------------------------------
const all = S.buildCron({ kind: 'daily', at: '07:00', days: [0, 1, 2, 3, 4, 5, 6] });
ok(all.at === '07:00' && all.days === undefined, 'form: all days stored as every day');
const some = S.buildCron({ kind: 'daily', at: '06:30', days: [1, 3] });
ok(some.at === '06:30' && some.days.join(',') === '1,3', 'form: weekday subset kept');
ok(S.buildCron({ kind: 'daily', at: 'bad' }).at === '07:00', 'form: invalid time falls back');
ok(S.buildCron({ kind: 'every', every: '15' }).every_minutes === 15, 'form: every N');
ok(S.buildCron({ kind: 'every', every: '99999' }).every_minutes === 10080, 'form: every N clamped');
ok(S.buildCron({ kind: 'once', once: '2026-12-13T07:05' }).once === '2026-12-13 07:05',
  'form: once datetime-local -> space format');

// --- validation ------------------------------------------------------------
ok(S.validateTask({ name: '', prompt: 'x', cron: { at: '07:00' } }) === 'name is required',
  'validate: name');
ok(S.validateTask({ name: 'n', prompt: '', cron: { at: '07:00' } }) === 'prompt is required',
  'validate: prompt');
ok(S.validateTask({ name: 'n', prompt: 'p', cron: { at: '7:00' } }) === 'time must be HH:MM',
  'validate: time');
ok(S.validateTask({ name: 'n', prompt: 'p', cron: { at: '07:00', days: [9] } }) === 'days must be 0..6',
  'validate: days');
ok(S.validateTask({ name: 'n', prompt: 'p', cron: { once: 'tomorrow' } }) === 'once needs a date and time',
  'validate: once');
ok(S.validateTask({ name: 'n', prompt: 'p', cron: { once: '' } }) === 'once needs a date and time',
  'validate: empty once');
ok(S.validateTask({ name: 'n', prompt: 'p', cron: { every_minutes: 0 } }) === 'every N minutes must be 1..10080',
  'validate: every');
ok(S.validateTask({ name: 'n', prompt: 'p', cron: { at: '07:00' } }) === '', 'validate: good task');

// --- wiring ----------------------------------------------------------------
const html = readFileSync(path.join(root, 'web', 'index.html'), 'utf8');
const app = readFileSync(path.join(root, 'web', 'app.js'), 'utf8');
const py = readFileSync(path.join(root, 'tools', 'build_webui.py'), 'utf8');
ok(html.includes('id="schedList"') && html.includes('id="schedEditor"'),
  'wiring: settings sheet holds the section');
ok(html.includes('<script src="schedules.js'), 'wiring: index.html loads schedules.js');
ok(app.includes('window.AulApp'), 'wiring: app.js exposes the shared surface');
ok(py.includes('schedules.js'), 'wiring: build_webui.py embeds schedules.js');

console.log('\n' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);
