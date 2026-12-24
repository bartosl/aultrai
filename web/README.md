# Web UI (standalone)

A standalone HTML chat UI for the `aultrai` server. Nothing is built - it is a
set of source files plus a logo:

| file | purpose |
|---|---|
| `index.html` | page structure |
| `style.css` | the whole visual style; colors and radii live in `:root` |
| `app.js` | logic: conversations, streaming, attachments, settings |
| `ext.js` | Tools dialog: profile sync, workspace files, MCP servers |
| `ws_sandbox.js` | maps model file-tool paths into `<conversation>/workspace/` under the server's `chats` root |
| `ws_panel.js` | right-hand workspace pane: tree, tabs, sandboxed preview |
| `highlight.js` | safe markdown rendering, syntax highlighting, Copy/Download |
| `logo.svg` | logo and favicon |

## Running it

**Option A** — open `index.html` directly (works from `file://`; the server
sends CORS `*`).

**Option B** — `serve.bat` (starts `python -m http.server 5173` and opens the
browser).

**Option C** — open `http://127.0.0.1:8080/` on a running engine. The server
serves the same UI itself, so no separate web server is needed. `build.bat`
runs `tools/build_webui.py`, which embeds `index.html`, `style.css`, `app.js`,
`ext.js`, `ws_sandbox.js`, `ws_panel.js`, `highlight.js` and `logo.svg` into
`src/server/webui_html.h`, so `/` always serves the current version of this UI.

The API base URL can be changed in the UI settings (default
`http://127.0.0.1:8080`).

## Features

- conversation list with search, rename, delete and export,
- streaming responses with a stop button,
- attachments and code blocks,
- **workspace file tools**: with the Tools -> Workspace toggle on (default), the
  model can list, read and write text files in a per-conversation sandbox
  (`<exe_dir>/chats/<date-time>/workspace/`), so multi-file output lands on disk
  instead of only in the chat; the conversation itself is stored as
  `<exe_dir>/chats/<date-time>/chat.json`,
- **workspace pane**: a collapsible right-hand file browser for the current
  conversation, with tabs, a filter and a preview. HTML files run inside a
  `sandbox` iframe (no same-origin) served by `GET /ws/<path>` with
  `Content-Security-Policy: sandbox`, so a generated game plays without access
  to the UI or `/api/*`,
- **model picker**: scan any folder for `.gguf` files, see architecture,
  quantization, size and support status, then load a model with a progress
  loader (the server reloads asynchronously; chat is gated until it is
  ready). Primary action opens a native file dialog (`/api/pick-model`);
  absolute path + Load is the fallback, and folder scan sits behind Advanced.
  A Qwen4 card links to
  `https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`
  (`Qwen4-35B-A3B - GGUF (qwen4exp)`): architecture `qwen4exp` is supported;
  the repo ships split GGUFs (IQ2_S ~12.5 GB, IQ3_XXS ~14.5 GB) and the
  n-gram/PLE shard is picked separately (`--ple`). Link only, no auto-download.
  MTP is on by default; 1M context is not claimed; `--info` is the first check.
- **editor connection panel**: the OpenAI-compatible base URL, model id and
  context size, with copy buttons and ready-made snippets for Continue
  (VS Code / JetBrains), Cline / Roo Code and cURL,
- streaming chat UX: three-dot wait indicator until the first token, a
  collapsible live Reasoning panel, and a clear error + Retry state instead of
  an empty bubble,
- settings for API URL, temperature, top-k/top-p and system prompt.
