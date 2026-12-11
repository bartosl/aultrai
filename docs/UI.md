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

- Chat with streaming output, stop, regenerate, new chat.
- Model settings: context length, temperature, top-k / top-p, thinking on/off,
  MTP depth, draft model.
- Load and switch models without restarting the process where memory allows.
- Server status: memory, tokens/s, prompt processing rate.
- Copy-ready API snippets for the current model and settings.
- Everything the CLI can do is reachable from the same process; the UI is a
  client of the local API.

<p align="center">
  <img src="ui-game.png" alt="A 3D game built through the UI" width="820"><br>
  <sub>A small browser 3D game written and iterated entirely through the chat UI.</sub>
</p>

## Workspace and MCP

The alpha channel (2.0.0-alpha, `release-alpha` / `nightly-alpha`) is where the
Workspace and MCP panels ship.

The floating tools button (bottom right) opens a panel with two tabs:

- **Workspace** — browse the server-side workspace, open text files in an
  editor, create folders, upload/download files, delete entries into Trash and
  restore them again. The header shows the current workspace usage.
- **MCP** — list configured MCP servers with their live status and tool count,
  add or edit a server (id, name, command, args, env, enabled), test it,
  discover its tools and call a tool with JSON arguments. MCP works out of the
  box when the server listens on localhost; a network bind needs `--allow-mcp`,
  and `--no-mcp` forces it off everywhere (every `/api/mcp/*` route then returns
  403 and the UI cannot turn spawning on).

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
  -d '{"model":"local","messages":[{"role":"user","content":"hello"}],"stream":true}'
```

Endpoints:

| Path | Purpose |
|---|---|
| `GET /v1/models` | the loaded model |
| `POST /v1/chat/completions` | chat, streaming or not, tool calls |
| `POST /v1/completions` | raw completion |
| `POST /v1/embeddings` | only for models with an embedding head |
| `GET /health` | liveness, memory, model identity |

Streaming uses server-sent events (`data: {...}` lines, terminated by
`data: [DONE]`), UTF-8 clean across token boundaries.

## Feedback

If you build something with it, or want a feature, write to
**info@forcecode.sk**. Screenshots and a one-line description of the model and
hardware are the most useful thing you can send.
