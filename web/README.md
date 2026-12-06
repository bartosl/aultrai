# Web UI (standalone)

A standalone HTML chat UI for the `aultrai` server. Nothing is built - it is
four source files plus a logo:

| file | purpose |
|---|---|
| `index.html` | page structure |
| `style.css` | the whole visual style; colors and radii live in `:root` |
| `app.js` | logic: conversations, streaming, attachments, settings |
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
`highlight.js` and `logo.svg` into `src/server/webui_html.h`, so `/` always
serves the current version of this UI.

The API base URL can be changed in the UI settings (default
`http://127.0.0.1:8080`).

## Features

- conversation list with search, rename, delete and export,
- streaming responses with a stop button,
- attachments and code blocks,
- **model picker**: scan any folder for `.gguf` files, see architecture,
  quantization, size and support status, then load a model with a progress
  loader (the server reloads asynchronously; chat is gated until it is
  ready). Primary action opens a native file dialog (`/api/pick-model`);
  absolute path + Load is the fallback, and folder scan sits behind Advanced.
  A Qwen4 card links to
  `https://huggingface.co/mradermacher/Qwen4-35B-A3B-GGUF`
  (`Qwen4-35B-A3B — GGUF (qwen4exp)`): architecture `qwen4exp` is supported;
  choose a quant for your AMD VRAM/RAM (Q2_K ~25.1 GB, Q3_K_S ~27.4 GB,
  IQ4_XS ~31.3 GB, Q4_K_S ~34.8 GB, Q4_K_M ~36.2 GB, Q8_0 ~60.1 GB). Link
  only, no auto-download. MTP and 1M context are not claimed; `--info` is the
  first check.
- **editor connection panel**: the OpenAI-compatible base URL, model id and
  context size, with copy buttons and ready-made snippets for Continue
  (VS Code / JetBrains), Cline / Roo Code and cURL,
- streaming chat UX: three-dot wait indicator until the first token, a
  collapsible live Reasoning panel, and a clear error + Retry state instead of
  an empty bubble,
- settings for API URL, temperature, top-k/top-p and system prompt.
