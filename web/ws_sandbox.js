/* Per-conversation workspace sandbox for model file tools.
 *
 * Every model path is relative to chats/<conversation id>/. The mapping is
 * pure and side-effect free so it can be tested with node (tests/web).
 * The server still validates the final relative path with ws_abs(); this
 * module only decides *which* sandbox folder a tool call refers to.
 */
(function (root) {
  'use strict';
  const ID_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;

  function convDir(convId) {
    const id = String(convId == null ? '' : convId);
    if (!ID_RE.test(id)) throw new Error('invalid conversation id');
    return 'chats/' + id;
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

  // Resolve a model-supplied path inside the conversation folder.
  // Models often emit absolute paths, ".." or the sandbox prefix itself, so
  // the path is sanitised instead of rejected: separators are normalised, a
  // drive letter and leading slashes are stripped, "." and ".." segments are
  // dropped (a ".." can never escape), and repeated "chats/<id>/" or
  // "workspace/" prefixes are collapsed. The result always stays under
  // chats/<id>/.
  function resolve(convId, p) {
    const base = convDir(convId);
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
      if (s.startsWith('workspace/')) { s = s.slice('workspace/'.length); continue; }
      break;
    }
    return s ? base + '/' + s : base;
  }

  root.AulWs = { convDir: convDir, resolve: resolve, kind: kind };
})(typeof window !== 'undefined' ? window : globalThis);
