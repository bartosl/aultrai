/* Screenshot tool contract: opt-in (default OFF), path-only result, graceful
 * failure. Plus: the tool-round temperature cap (TOOL-POLICY block) still holds.
 * Run: node tests/web/screenshot_test.mjs
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const here = path.dirname(fileURLToPath(import.meta.url));
const app = readFileSync(path.join(here, '..', '..', 'web', 'app.js'), 'utf8');
const html = readFileSync(path.join(here, '..', '..', 'web', 'index.html'), 'utf8');

let pass = 0, fail = 0;
function ok(cond, name, detail) {
  if (cond) { pass++; console.log('[ OK ] ' + name); }
  else { fail++; console.log('[FAIL] ' + name + (detail ? ' — ' + detail : '')); }
}

// Default OFF everywhere it matters.
ok(/screenshot:\s*false/.test(app), 'DEFAULTS screenshot is false');
ok(/id="toolScreenshot"(?![^>]*checked)/.test(html), 'settings checkbox is unchecked by default');
ok(app.includes('settings.screenshot === true'), 'enabledTools gates screenshot on settings.screenshot===true');
ok(app.includes("name: 'screenshot'"), 'screenshot tool is defined');
ok(app.indexOf('settings.screenshot === true') < app.indexOf("name: 'screenshot'"), 'gate precedes the tool definition');

// Capture + upload path, result is path-only text.
ok(app.includes('navigator.mediaDevices.getDisplayMedia'), 'uses getDisplayMedia');
ok(app.includes("'shots/screenshot-'"), 'saves under chats/<id>/shots/');
ok(app.includes("'/api/ws/file?path='"), 'uploads via the existing ws file path');
ok(/cannot see the image; only this file path/.test(app), 'tool result says the model cannot see the image');

// Graceful failure when disabled / unavailable / denied.
ok(app.includes('screenshot error: screenshot tool is disabled'), 'disabled returns an error string');
ok(app.includes('getDisplayMedia) is not available'), 'unavailable returns an error string');
ok(app.includes('permission denied or capture cancelled'), 'denied returns an error string');

// Privacy warning strings, EN + SK.
ok(app.includes('Captures your screen. The model receives only the file path, not the image.'), 'EN privacy warning');
ok(app.includes('Zachytí vašu obrazovku. Model dostane iba cestu k súboru, nie obrázok.'), 'SK privacy warning');
ok(html.includes('data-i18n="screenshotNote"'), 'settings shows the warning note');

// Tool-round temperature cap still works (previous fix must keep working).
const b = app.indexOf('// TOOL-POLICY-BEGIN');
const e = app.indexOf('// TOOL-POLICY-END');
const ctx = vm.createContext({});
vm.runInContext(app.slice(b, e) + '\nglobalThis.p = { requestTemperature };', ctx);
ok(ctx.p.requestTemperature(0.7, true) === 0.3, 'tool rounds still cap temperature at 0.3');

console.log('\n' + pass + ' passed, ' + fail + ' failed');
process.exit(fail ? 1 : 0);
