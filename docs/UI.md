# Web UI and HTTP API

The engine serves its own UI and API from the same executable. There is no
separate web server, no Node, no Python.

```bat
aultrai.exe --serve --model C:\models\model.gguf --ctx 8192
:: UI  http://127.0.0.1:8080/
:: API http://127.0.0.1:8080/v1
```

`--port N` and `--host ADDR` change the bind, `--no-open` stops it from opening
the browser.

<p align="center">
  <img src="webui.png" alt="Chat" width="820">
</p>

<p align="center">
  <img src="webui-models.png" alt="Model handling" width="820">
</p>

## What the UI does

- Chat with streaming output, stop, and retry of the last answer, new chat.
- Model settings: context length, temperature, top-k / top-p, thinking on/off,
  MTP depth, draft model.
- Load and switch models without restarting the process where memory allows.
- Attach files (text files are sent as text; images only to a model reporting
  vision), pick a web-search engine preset, and optionally enable the
  screenshot tool (off by default; the model receives only the saved PNG
  path under `chats/<id>/shots/`). Qwen4 vision via an mmproj projector is
  covered in [MANUAL.md](MANUAL.md).
- Server status: time to first token, prefill and decode rate, request and token
  totals.
- Copy-ready API snippets for the current model and settings.
- Everything the CLI can do is reachable from the same process; the UI is a
  client of the local API.

<p align="center">
  <img src="ui-game.png" alt="A 3D game built through the UI" width="820"><br>
  <sub>A small browser 3D game written and iterated entirely through the chat UI.</sub>
</p>

## Workspace and MCP

The alpha channel (2.0.0-alpha, `release-alpha` / `nightly-alpha`) is where the
Workspace and MCP surfaces ship. Two icons in the app bar, right after
**Models**:

- **Workspace** (folder icon) — a right-hand pane over the current conversation:
  file tree, tabs, filter, and a preview for text, images and HTML (HTML runs in
  a sandboxed iframe served from `/ws/chats/<id>/<file>`), plus new file/folder,
  upload, ZIP download, trash and restore. Its scope is `chats/<id>/` — the same
  sandbox the model's file tools write to. A whole-workspace view (usage,
  breadcrumbs, text editor, and the **Files (workspace)** toggle) is the
  Workspace tab of the Tools sheet.
- **MCP** (nodes icon) — list configured MCP servers with their live status and
  tool count, add or edit a server (id, name, command, args, env, enabled), test
  it, discover its tools and call a tool with JSON arguments. MCP works out of
  the box when the server listens on localhost; a network bind needs
  `--allow-mcp`, and `--no-mcp` forces it off everywhere (every `/api/mcp/*`
  route then returns 403 and the UI cannot turn spawning on). MCP tools are not
  added to the chat model's tool list in this build: the panel calls them. The
  panel shows a persistent "runs outside the workspace sandbox" warning, and
  behind `AULTRAI_MCP_CATALOG=1` on the server (otherwise the catalog endpoint
  answers 404) it also lists a catalog of verified servers; **Add** asks for
  confirmation before opening the prefilled form.

The full walkthrough of both is in [MANUAL.md](MANUAL.md).

The server profile is the source of truth for chats, settings, paths, reasoning
preferences and the sidebar state (`GET/PUT /api/profile`). On load the profile
wins and the page reloads once if the browser copy was stale; afterwards edits
are pushed back every five seconds and on tab hide/unload. Unknown profile
fields are preserved.

MCP servers are stored separately in `mcp.json` under the server config
directory (only a boolean `mcpEnabled` may remain in `profile.json`), so a
profile import can never add a command. Environment entries are references
only: `{"NAME":{"from_env":"ENV_VAR"}}`; literal values are rejected. Child
processes receive a minimal environment allowlist plus the resolved references,
never the whole server environment.

`/api/*` is same-origin only: cross-origin requests and CORS preflights are
rejected, and state-changing requests with a body must use
`Content-Type: application/json`. `/v1/*` keeps the permissive CORS header for
the standalone UI and other clients.

## API

OpenAI-compatible, so existing clients work:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"aultrai","messages":[{"role":"user","content":"hello"}],"stream":true}'
```

Endpoints:

| Path | Purpose |
|---|---|
| `GET /v1/models` | the loaded model first, then every GGUF in the models folder |
| `POST /v1/chat/completions` | chat, streaming or not, tool calls |
| `POST /v1/completions` | raw completion |
| `GET /health` | liveness and model identity |
| `GET /metrics` | last and rolling timings, request and token totals |

Streaming uses server-sent events (`data: {...}` lines, terminated by
`data: [DONE]`), UTF-8 clean across token boundaries.

## Feedback

If you build something with it, or want a feature, write to
**info@forcecode.sk**. Screenshots and a one-line description of the model and
hardware are the most useful thing you can send.
