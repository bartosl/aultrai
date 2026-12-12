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

  // Resolve a model-supplied path inside the conversation folder.
  // Accepts "./x", "sub/x" and a repeated "chats/<id>/x" prefix; rejects
  // ".." segments and drive-absolute paths. Leading "/" is treated as
  // relative (it can never escape the sandbox).
  function resolve(convId, p) {
    const base = convDir(convId);
    let s = (p == null ? '' : String(p)).trim().replace(/\\/g, '/');
    if (/^[A-Za-z]:/.test(s)) throw new Error('absolute paths are not allowed');
    while (s.startsWith('./')) s = s.slice(2);
    s = s.replace(/^\/+/, '');
    const segs = [];
    for (const seg of s.split('/')) {
      if (!seg || seg === '.') continue;
      if (seg === '..') throw new Error('path traversal ("..") is not allowed');
      segs.push(seg);
    }
    s = segs.join('/');
    if (s === base) s = '';
    else if (s.startsWith(base + '/')) s = s.slice(base.length + 1);
    return s ? base + '/' + s : base;
  }

  root.AulWs = { convDir: convDir, resolve: resolve };
})(typeof window !== 'undefined' ? window : globalThis);
