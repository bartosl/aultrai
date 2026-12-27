# Web UI and HTTP API

The engine serves its own UI and API from the same executable. There is no
separate web server, no Node, no Python. Everything the CLI can do is reachable
from the same process; the UI is a client of the local API.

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

## The window

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ app bar  menu · model · ctx · Models · HW · EN/SK · ws · MCP · metrics       │
├──────────────────────────────────────────────────────────────────────────────┤
│ HW X-Ray pane (only while open; half height, resizable)                      │
├────────────────────┬────────────────────────────────┬────────────────────────┤
│ conversations      │ chat + composer                │ Workspace / preview     │
│ search · API       │                                │                         │
└────────────────────┴────────────────────────────────┴────────────────────────┘
```

- **App bar** - the model chip (opens the model chooser), the context chip,
  **Models**, **HW** (the X-Ray pane), the **EN / SK** switch, and the live
  metrics line (ttft, prefill, decode, requests, tokens) fed by `/metrics`.
- **Left column** - conversations with pin/delete, a search filter, the API
  base URL (click to copy), the status dot and the settings gear. It collapses
  to a rail.
- **Centre** - the chat scrollback and the composer.
- **Right** - the Workspace pane, or the preview of an HTML answer.

## Chat and the think panel

- Answers stream token by token and are re-rendered as markdown when the turn
  finishes: highlighted code, links, and Copy / Download / Preview on every
  code block (Preview opens HTML in the right-hand pane, in a sandboxed
  iframe).
- **Stop** aborts the browser stream and posts `/api/stop`, so the engine stops
  even if the connection lingers. A failed answer offers **Retry**.
- The reasoning channel arrives as a collapsible **think panel** above the
  answer. It opens once while the model thinks, renders as markdown, and can be
  collapsed. A horizontal resize handle on its edge sets the panel width from
  60 px up to **50 % of the viewport width**; the width applies to that turn.
- **Attachments** - text files are sent as text (128 KB per file, 256 KB in
  total), images only to a model that reports vision, anything else as name
  and size only.
- **Tool calls** - the model can call `fetch_url`, `web_search`, `get_time`,
  `screenshot` and the `ws_*` workspace tools; the browser executes them against
  the server and feeds the result back. Calls are traced under the answer.
  Both XML (`<tool_call>`, `<function=>`) and bare or fenced JSON
  (`{"name":..., "arguments":{...}}`) formats are executed.
- At 85 % of the context window a bar offers **Grow context** (reload with
  double the window) and **Compact context** (summarise the chat).
- Three readouts - the hint under the composer (`N tok · X t/s`, tool names), the
  per-answer metrics line, and the app-bar rolling numbers - are described in
  [MANUAL.md](MANUAL.md) field by field.

## HW X-Ray pane

<p align="center">
  <img src="ui-hw-xray.png" alt="HW X-Ray inspector" width="820"><br>
  <sub>The HW X-Ray pane docked above the chat, with the device selector and live rates from <code>/metrics</code>.</sub>
</p>

The **HW** button in the app bar opens a half-height inspector of the silicon
above the chat. It visualises the CPU/GPU package, its compute units, caches,
memory links and accelerators, and it is live while the engine generates.

- **Open/closed behaviour.** The default preference is `auto`: the pane opens
  when a generation starts and closes when it ends. Pressing **HW** or the
  pane's `×` makes the choice explicit (`open` / `closed`) and it is
  remembered. The pane can be hidden at any time, including in the middle of a
  generation - hiding it does not stop the request.
- **Resizing.** Drag the splitter between the pane and the chat; the default is
  50 % of the chat column, the minimum 120 px. The height is remembered.
- **Device selector.** Six hardware blueprints:

  | Blueprint | Hardware |
  |---|---|
  | `um790_pro` (default) | Ryzen 9 7940HS + Radeon 780M (Minisforum UM790 Pro) |
  | `strix_halo` | Ryzen AI Max+ 395 + Radeon 8060S (Strix Halo, 40 CU) |
  | `strix_point` | Ryzen AI 9 HX 370 + Radeon 890M (Strix Point, 16 CU) |
  | `ryzen_9950x3d` | Ryzen 9 9950X3D |
  | `rx_9070xt` | Radeon RX 9070 XT |
  | `rx_7900xtx` | Radeon RX 7900 XTX |

  The choice is persisted and passed to the inspector as `?hw=`; switching it
  reloads the view.
- **Live metrics.** Embedded in the UI, the inspector is opened with
  `?live=1&metrics=<engine>/metrics` and polls that endpoint, so the decode and
  prefill rates it animates are the engine's own last-request numbers. The
  standalone page has a **LIVE** button instead.
- It is a **visualization, not a benchmark** - see
  [HARDWARE.md](HARDWARE.md) for the hardware model it illustrates. The page
  itself is `web/aultrai_3d_silicon_hardware_x_ray_inspector.html` and runs in a
  sandboxed iframe.

## Workspace sandbox

Two icons at the right edge of the app bar, after the language switch:

- **Workspace** (folder icon) - a right-hand pane over the current
  conversation: file tree, tabs, filter, and a preview for text, images and HTML
  (HTML runs in a sandboxed iframe served from `/ws/chats/<id>/<file>`), plus
  new file/folder, upload, ZIP download, trash and restore. Its scope is
  `chats/<id>/` - the same sandbox the model's file tools write to, so files
  the model creates appear as they are written. Width is per conversation
  (280 - 620 px); below 1100 px of window width the pane floats over the chat.
  A whole-workspace view (usage, breadcrumbs, text editor, and the **Files
  (workspace)** toggle) is the Workspace tab of the Tools sheet.
- **MCP** (nodes icon) - list configured MCP servers with their live status and
  tool count, add or edit a server (id, name, command, args, env, enabled), test
  it, discover its tools and call a tool with JSON arguments. MCP works out of
  the box when the server listens on localhost; a network bind needs
  `--allow-mcp`, and `--no-mcp` forces it off everywhere (every `/api/mcp/*`
  route then returns 403 and the UI cannot turn spawning on). When the Tools
  toggle is on, enabled MCP tools are also added to the chat model's tool list
  and dispatched through `/api/mcp/call`. The
  panel shows a persistent "runs outside the workspace sandbox" warning, and
  behind `AULTRAI_MCP_CATALOG=1` on the server (otherwise the catalog endpoint
  answers 404) it also lists a catalog of verified servers; **Add** asks for
  confirmation before opening the prefilled form.

The sandbox constrains paths, not processes. A model-supplied path is first
mapped into `chats/<id>/` by the UI (drive letters stripped, `..` segments
dropped, repeated prefixes collapsed) and then validated by the server, so
absolute paths and `..` can never escape the conversation folder. The full
walkthrough, limits and refusals are in [MANUAL.md](MANUAL.md).

## Models and settings

- **Models** opens the chooser: native file dialog, an absolute path, or a
  folder scan. Each card shows `architecture · quantization · size`, an
  **active** or **unsupported** badge, and the reason when a file cannot be
  loaded. Loader options (context 4096 - 262144, weights in RAM, MTP depth,
  PLE shard, DSpark/DFlash draft) sit below the list; context and weights changes
  reload the model in place, the process stays up. The dialog also has
  copy-ready snippets for editors and curl.
- **Settings** holds the API server URL, sampling (temperature, top-k, top-p,
  max tokens, or the model's own defaults), reasoning on/off per model, the
  tools (`fetch_url`, `web_search` with the `ddg` / `mojeek` / `searxng` /
  `custom` presets, `get_time`, opt-in `screenshot`), and appearance.
- Model support is decided by the engine and shown on the card; the
  architecture list and the reasons files are refused are in
  [MODELS.md](MODELS.md).

## Server profile and storage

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
| `GET /metrics` | last and rolling timings, request and token totals (also what the HW X-Ray pane polls) |

Streaming uses server-sent events (`data: {...}` lines, terminated by
`data: [DONE]`), UTF-8 clean across token boundaries.

## Feedback

If you build something with it, or want a feature, write to
**info@forcecode.sk**. Screenshots and a one-line description of the model and
hardware are the most useful thing you can send.
