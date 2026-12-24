/* Per-conversation workspace sandbox for model file tools.
 *
 * The server's workspace root is <exe_dir>/chats (the folder itself is named
 * after the conversation's creation date-time). Every model path is relative
 * to <conversation id>/workspace/ inside that root:
 *
 *   <exe_dir>/chats/<YYYY-MM-DD_HH-MM-SS>/chat.json
 *   <exe_dir>/chats/<YYYY-MM-DD_HH-MM-SS>/workspace/<files>
 *
 * The mapping is pure and side-effect free so it can be tested with node
 * (tests/web). The server still validates the final relative path with
 * ws_abs(); this module only decides *which* sandbox folder a tool call refers
 * to.
 */
(function (root) {
  'use strict';
  const ID_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;

  function convDir(convId) {
    const id = String(convId == null ? '' : convId);
    if (!ID_RE.test(id)) throw new Error('invalid conversation id');
    return id + '/workspace';
  }

  // Preview routing for the workspace pane.
  function kind(path) {
    const m = String(path).match(/\.([A-Za-z0-9]+)$/);
    const ext = m ? m[1].toLowerCase() : '';
    if (ext === 'html' || ext === 'htm') return 'html';
    if (['png', 'jpg', 'jpeg', 'gif', 'webp', 'svg', 'ico', 'bmp'].includes(ext)) return 'image';
    if (['txt', 'md', 'markdown', 'json', 'js', 'mjs', 'css', 'xml', 'yaml', 'yml', 'toml',
         'ini', 'cfg', 'c', 'cc', 'cpp', 'h', 'hpp', 'cs', 'rs', 'go', 'py', 'sh', 'bat',
         'ps1', 'csv', 'sql', 'ts', 'tsx', 'jsx', 'vue', 'lua', 'rb', 'php', 'swift', 'kt',
         'java', 'log'].includes(ext)) return 'text';
    return 'binary';
  }

  // Resolve a model-supplied path inside the conversation workspace.
  // Models often emit absolute paths, ".." or the sandbox prefix itself, so
  // the path is sanitised instead of rejected: separators are normalised, a
  // drive letter and leading slashes are stripped, "." and ".." segments are
  // dropped (a ".." can never escape), and repeated "<id>/workspace/",
  // "chats/<id>/" or "workspace/" prefixes are collapsed. The result always
  // stays under <id>/workspace/.
  function resolve(convId, p) {
    const id = String(convId == null ? '' : convId);
    const base = convDir(id);
    let s = (p == null ? '' : String(p)).trim().replace(/\\/g, '/');
    s = s.replace(/^[A-Za-z]:/, '');      // drive-absolute -> sandbox-relative
    s = s.replace(/^\/+/, '');            // leading "/" can never escape
    const segs = [];
    for (const seg of s.split('/')) {
      if (!seg || seg === '.') continue;
      if (seg === '..') continue;         // drop, never pop/escape
      segs.push(seg);
    }
    s = segs.join('/');
    // Collapse repeated sandbox prefixes until none remain.
    for (;;) {
      if (s === base) { s = ''; break; }
      if (s.startsWith(base + '/')) { s = s.slice(base.length + 1); continue; }
      if (s === id + '/workspace') { s = ''; break; }
      if (s.startsWith(id + '/workspace/')) { s = s.slice((id + '/workspace/').length); continue; }
      if (s.startsWith('chats/' + id + '/')) { s = s.slice(('chats/' + id + '/').length); continue; }
      if (s.startsWith('workspace/')) { s = s.slice('workspace/'.length); continue; }
      break;
    }
    return s ? base + '/' + s : base;
  }

  root.AulWs = { convDir: convDir, resolve: resolve, kind: kind };
})(typeof window !== 'undefined' ? window : globalThis);
