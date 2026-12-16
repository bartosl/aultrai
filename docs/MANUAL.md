# Aultrai UI manual

Everything the local UI does, field by field, verified against the shipped
`web/` sources and the server that serves it. It is written to be searched and
to be read on its own, or opened from an in-app Help entry.

Sections marked **2.0** are part of the 2.0 channel (Workspace pane, MCP, server
profile). In a 1.0 build those surfaces answer "server build does not support
this yet" and the rest of this manual still applies.

## Contents

1. [Getting started](#getting-started)
2. [The window map](#the-window-map)
3. [Chat](#chat)
4. [HW X-Ray pane](#hw-x-ray-pane)
5. [Models](#models)
6. [Settings — every field](#settings--every-field)
7. [Tools](#tools)
8. [Workspace pane (2.0)](#workspace-pane-20)
9. [MCP panel (2.0)](#mcp-panel-20)
10. [HTTP API](#http-api)
11. [Command line](#command-line)
12. [Keyboard and mouse](#keyboard-and-mouse)
13. [Troubleshooting](#troubleshooting)

---

## Getting started

### Start the server

Double-click `aultrai.exe`, or run it from a terminal:

```bat
aultrai.exe
```

With no arguments the engine serves the UI on `http://127.0.0.1:8080/`, opens
the browser, and waits for you to pick a model in the UI. To load a specific
file at startup:

```bat
aultrai.exe --serve --model C:\models\your-model.gguf --ctx 8192
```

`--port N` and `--host ADDR` change the bind address, `--no-open` stops the
browser from opening, and `--defer-load` starts the server with no model at all
so the picker is the first thing you see.

### The URL

- UI: `http://127.0.0.1:8080/` (`/` serves `web/index.html`)
- API: `http://127.0.0.1:8080/v1`
- If the default port is taken, the server binds the next free port up to 8100
  and prints the URL it chose.

Starting a second copy does not start a second server: it finds the running one,
re-uses it and opens its URL.

### Which model file

GGUF only, one file (or the first shard of a split GGUF). Open it with:

- **Open model file…** in the Models dialog — a native file dialog on the
  machine running the engine, or
- an absolute path typed into **Absolute path (fallback)**, or
- **Advanced: scan a folder**, then pick a card from the list, or
- `--model PATH` (or `--model N` with `N` from `--list-models`) on the command
  line.

No model is bundled and nothing is downloaded.

### First run

The first load of a GGUF **repacks it into the engine's own weight layout** and
writes the result next to the file as `<model>.gguf.aultrai`. That step is
one-time; later loads map the cache. Until it finishes the model is not usable,
which is what the loader strip reports.

### Where the UI keeps its state

Chats, settings, the last-used paths and the sidebar state live in this
browser's `localStorage` (`aultrai_web_*` keys), so they travel with the browser
profile, not the engine. In 2.0 the server profile is the source of truth and the
browser copy is synchronised up (`/api/profile`).

---

## The window map

```
┌────────────────────────────────────────────────────────────────────────────────┐
│ ☰  Aultra AI  [model] [ctx]  [Models] [HW] [EN|SK] [📁][MCP]  metrics   app bar│
├────────────────┬──────────────────────────────┬────────────────────────────────┤
│ + New chat     │                              │ Workspace (2.0)                │
│ search         │ chat                         │ files · tabs ·                 │
│ conversations  │                              │ preview                        │
│ API chip       │                              │                                │
│ status/model   ├──────────────────────────────┤ (or the HTML                   │
│ ⚙ settings     │ composer: ctx bar, attach,   │  answer preview)               │
│                │ textarea, Stop/Send, hint    │                                │
└────────────────┴──────────────────────────────┴────────────────────────────────┘
```

### App bar

| Element | What it does |
|---|---|
| ☰ | Toggles the conversation column on narrow windows |
| Brand | Decorative |
| Model chip | Shows the loaded model name; click opens **Models** |
| `ctx` chip | Shows the context size, or `used k / limit k` while generating |
| **Models** | Opens the model chooser |
| **HW** | Shows/hides the **HW X-Ray** pane; pressed state = open - see [HW X-Ray pane](#hw-x-ray-pane) |
| **EN / SK** | Switches the UI language (and the language the model is told to answer in) |
| Folder icon (2.0) | Shows/hides the right-hand **Workspace** pane; pressed state = open (right edge, after the language switch) |
| MCP icon (2.0) | Opens the Tools sheet on its **MCP** tab (pressing it again closes it) |
| metrics (right) | `ttft … ms · prefill … t/s · decode … t/s · N req / M tok`, refreshed every 2.5 s |

The folder and MCP icons are disabled while the server is unreachable; the
status dot shows the same thing.

### Left column: conversations and search

- **+ New conversation** creates a chat and focuses the input.
- The search box filters the list by the first user message; `Esc` clears it.
- Each row has a pin on the left (pinned chats stay on top) and `×` on the
  right. Delete needs two clicks within 2.5 s — one stray click cannot wipe a
  chat.
- The **API** chip copies the OpenAI-compatible base URL (`…/v1`).
- The bottom row shows a status dot, the model name and the settings gear. A
  red dot means the server could not be reached.
- The `‹` handle collapses the column to a slim rail (`+`, search, copy API,
  status, gear). The collapsed state is remembered.

### Centre: chat

The scrollback, the composer and the footer numbers described in
[Chat](#chat).

### Right: workspace pane and answer preview

Two different things can occupy the right-hand column:

- the **HTML answer preview**, opened by the eye button on an HTML code block
  in an answer (these pages are rendered from the chat text, not from disk);
- the **Workspace pane** (2.0), opened by the folder icon in the app bar — see
  [Workspace pane](#workspace-pane-20).

The answer preview renders the block in a sandboxed iframe (`allow-scripts`, no
same-origin), so a page cannot read your chats, storage or the API. Drag the
splitter to resize, double-click it to reset, `Esc` or the close button to
dismiss. Opening it temporarily collapses the conversation column and restores
it on close.

---

## Chat

### Sending

Type in the box and press `Enter`, or click **Send**. `Shift+Enter` inserts a
newline and the box grows up to 220 px. An empty box does not send.

While a request is in flight **Send** is disabled and **Stop** becomes active;
the box itself stays editable. A model load is different: it locks the whole
composer with the text "Model is loading — chat unlocks when it is ready."

### Streaming and the footer numbers

The answer streams into the bubble as plain text; when it finishes the turn is
re-rendered with the markdown renderer (syntax-highlighted code, links,
Copy/Download/Preview buttons). A three-dot indicator shows until the first
token.

Three different readouts exist:

- **Hint line under the composer** — live tokens and speed: `N tok · X t/s`,
  or `prefill N tok…` during prefill, or `🔧 tool_name…` while a tool runs,
  or `tool round N…` on follow-up rounds.
- **Metrics line under the answer** — one summary per turn:
  `⚡ prefill t/s · decode t/s · ttft s · P+G tok`.
- **App bar metrics** — server-wide rolling numbers from `/metrics`:
  time to first token, prefill and decode rate of the last request, and the
  request/token totals since the server started.

### Stop

**Stop** cancels the request twice over: it aborts the browser stream and posts
`/api/stop`, so the engine stops generating even if the connection lingers. The
stop also blocks any tool round the answer tries to start afterwards; the next
message clears it (`/api/resume`).

### Retry / regenerate

There is no separate "regenerate" button. When an answer fails (empty answer,
stream error, server error) the bubble shows the error text and a **Retry**
button that re-runs the last assistant turn with the same history.

### Reasoning (thinking)

For models with a thinking channel the answer can carry a collapsible
**Reasoning** block above the text. It opens once while the model thinks, stays
rendered as markdown (code inside reasoning gets the normal code block), and you
can collapse it. A horizontal resize handle on its edge sets its maximum width,
from 60 px up to 50 % of the viewport width; the width belongs to that answer.

Thinking is **on by default** for architectures that support it
(`minicpm5_moe`, `qwen4exp`, `qwen3next`, `qwen3`, `qwen3moe`, `qwen35`,
`lfm2moe`, `inkling2_loop`) and off for the rest. The choice is remembered per
model, so switching back to a model restores what you last chose for it. The
switch itself is in **Settings → Reasoning** (checked = thinking on).

### Language

The **EN / SK** switch changes the interface strings and the system prompt: in
English the model is told to answer in the user's language; in Slovak it is
told to answer in Slovak. It is not a translation of the answer.

### Attachments

📎, drag and drop anywhere in the window, or `Ctrl+V` with a file on the
clipboard. The attach button is never disabled. What happens to a file depends
on its kind (the chip shows the outcome):

- **Text files** are read in the browser and sent as message content, fenced
  with the file name: up to 128 KB per file and 256 KB in total. Truncation is
  labelled in the message (`truncated to first …` / `total attach limit
  (256 KB) reached`), and the chip reads `text sent` or `text truncated`.
- **Images** get a thumbnail and are sent as images only when the loaded model
  advertises vision (`capabilities.vision=true` in `/v1/models` — see
  [Vision](#vision-qwen4-only)). Without a vision tower the image is **not
  sent**: the chip shows `not sent - no vision tower (mmproj)` and the message
  carries only that note with the file name and size.
- **Other files** are sent as name and size only (`name and size only; content
  not sent`); their content is never read into the message.

Attachments live in memory and are cleared once the message is sent.

### Context bar

When a request uses more than 85 % of the context window a bar appears above the
composer:

- **Zvýšiť kontext / Grow context** reloads the model with double the current
  window (capped at 1M, floor 16384). The conversation stays.
- **Kompaktovať kontext / Compact context** asks the model to summarise the
  chat and replaces the history with that summary plus a short confirmation
  message. It uses the model itself, so it needs a working generation.

Both act on the loaded model; neither edits your other chats.

### Code blocks in answers

Every fenced block gets a header with the language, a **Copy** button, a
**Download** button (the filename is taken from a comment in the code or from
the language, sanitised) and, for HTML, a **Preview** button that opens the
right-hand pane.

### Error states

| What you see | Meaning |
|---|---|
| "The model returned an empty answer. Please retry." | The stream ended with no content, reasoning or error |
| "HTTP 503" (or "HTTP 429") | A model is loading, no model is loaded, or another request holds the engine |
| "context length exceeded: prompt N tokens >= ctx M…" | History plus answer budget does not fit; grow or compact the context |
| "The model tried to call a tool, but no tool was executed." | The model printed a raw tool-call tag instead of a structured call; turn Tools off for code tasks |
| "The model kept calling tools without answering. Turn tools off or retry." | Six tool rounds produced no final text |
| "The model answered in prose instead of calling ws_write; nothing was written." | A file request produced chat text, not a tool call; the UI already retried once and salvaged fenced code where it could. Retry, or ask for one file in a short message |
| "this model has no vision projector loaded" | An image was sent to a model with no loaded mmproj (HTTP API; in the UI the chip shows `not sent - no vision tower (mmproj)` instead) |
| "server offline" (side panel) / red dot | `/api/info` did not answer — see [Troubleshooting](#cannot-reach-the-server) |
| "Cannot reach the server" (Workspace pane, Tools sheet) | The same failure, shown in the 2.0 panels |
| "server build does not support this yet" | The route answered 404/405: a 1.0 build without the 2.0 panels |

---

## HW X-Ray pane

The **HW** button in the app bar docks a 3D inspector of the silicon above the chat. It runs
`web/aultrai_3d_silicon_hardware_x_ray_inspector.html` in a sandboxed iframe and is live while the engine generates.

### Open, hide, resize

- The preference is `auto` by default: the pane opens when a generation starts and closes when it ends. Pressing **HW** or the pane's `×` stores an explicit `open` / `closed` choice instead.
- It can be hidden at any time, including in the middle of a generation - hiding it does not stop the request. `↻` reloads the inspector.
- Drag the splitter between the pane and the chat to resize it: default 50 % of the chat column, minimum 120 px. The height is remembered.

### Device selector

| Blueprint | Hardware |
|---|---|
| `um790_pro` (default) | Ryzen 9 7940HS + Radeon 780M (Minisforum UM790 Pro) |
| `strix_halo` | Ryzen AI Max+ 395 + Radeon 8060S (Strix Halo, 40 CU) |
| `strix_point` | Ryzen AI 9 HX 370 + Radeon 890M (Strix Point, 16 CU) |
| `ryzen_9950x3d` | Ryzen 9 9950X3D (dual-CCD Zen 5 with 3D V-Cache) |
| `rx_9070xt` | Radeon RX 9070 XT (Navi 48, RDNA 4, 64 CU) |
| `rx_7900xtx` | Radeon RX 7900 XTX (Navi 31 MCM, 96 CU) |

The choice is remembered and passed to the inspector as `?hw=`; switching it reloads the view.

### Live metrics

Embedded in the UI, the inspector opens with `?live=1&metrics=<server>/metrics` and polls that endpoint: the decode and prefill rates it animates are the engine's last-request numbers from the `last` object of `/metrics` (`decode_tps`, `prefill_tps`). The standalone page has a **LIVE** button instead of the automatic connection. The pane is a visualization of the hardware, not a benchmark - the model it illustrates is in [HARDWARE.md](HARDWARE.md) and [UI.md](UI.md).

---

## Models

### Opening the model chooser

**Models** in the app bar, the model chip, the model name in the left column, or
**Manage models** in Settings. On a first run with no model the chooser opens by
itself.

### Choosing a file

- **Open model file…** — native dialog, loads as soon as you confirm.
- **Add file** — reveals a text field; type an absolute path, press **Enter**
  or **Load**, or use **Browse** (a read-only folder browser listing
  subfolders and `*.gguf` files).
- **Absolute path (fallback)** — the same path field, always visible.
- **Advanced: scan a folder** — point at a folder, **Scan**, then click a card
  (double-click loads it) and press **Load model**.

A model outside `models/` still works; the server resolves absolute paths,
then the working directory, then `--models-dir`.

### The model card

Each card shows the file name, `architecture · quantization · size`, a
qualifier for mixed-quant files, the reason when a file cannot be loaded, and
badges: **active** for the loaded file, **unsupported** when the engine cannot
load it (unknown architecture, a `llama` file with an unknown tokenizer or a
sliding window, a bad `head_dim`, missing tensors) - the card always carries
the reason. Below the list are the loader options (context, weights in
RAM, MTP); changing weights or MTP reloads at once, context waits for **Apply**.

Support is decided by the engine, not the UI: `llama` counts only with a known
dense tokenizer (`llama-bpe` / `llama3` / `llama-v3` or `minicpm5`), `qwen2`
dense is supported, and `qwen2moe` is not. The architecture list and every
exclusion are in [MODELS.md](MODELS.md).

### Loading and the loader

`POST /api/load` starts the load on a worker thread; the UI polls
`/api/info`/`/api/load/status` every 0.7 s. While it runs you get a progress
strip under the composer (phase text and elapsed seconds; a percentage and an
ETA are drawn only if the server reports them), a banner over the chat, and a
spinner in the Models dialog.
Chat is locked until the model is ready. If it fails, the strip shows the error
and a **Retry** button that repeats the last path.

The phase labels are time-based hints (reading the header → repacking →
building graphs → warm-up), not a measurement of the work left.

### Context slider

Range 4096 – 262144, step 4096. The value is saved and used by the next load.
With a model already loaded the slider shows **Apply** once you move it away
from the current value; Apply reloads the model with a new KV cache (the
conversation is kept, the model is reloaded). The UI default is 65536. The
server's `--ctx` (or the `ctx` of the load that is running) is the authority
for the loaded model: the slider is synced to the context the server reports,
and the server clamps generated output to the room that context leaves.

Context memory grows with the window, so a larger value can fail on a small GPU
— the engine reports the allocation error instead of silently shrinking.

### Weights in RAM

10 – 100 %, step 10, default 100 %. At 100 % the whole weight blob stays in RAM;
below that the remainder is streamed from disk, which trades speed for memory.
Changing it reloads the model immediately.

### MTP speculative decoding

On by default, with **Draft depth** 1 or 2 (depth 1 is the recommended setting).
The engine enables it only for files that contain a `nextn`/MTP block and turns
it off by itself otherwise; the note under the switch tells you what happened
for the current file. Toggling or changing the depth reloads the model.

### PLE / n-gram shard

A split Qwen4 GGUF keeps its n-gram (PLE) table in a separate "engram" file.
Pick it with **Open** next to "N-gram/PLE shard" before loading; the field also
accepts a path. This is the UI equivalent of `--ple`.

If the model carries `per_layer_token_embd.weight` itself (a single, unsplit
file) the field can stay empty. Without the tensor in either place the load
fails with `qwen4exp: per_layer_token_embd.weight missing (main GGUF and
--ple)` — that is the case for the ISTA-DASLab split files.

### Draft model (DSpark / DFlash)

An optional draft GGUF for speculative decoding on a MiniCPM5 or Muse Glimmer
target. **Browse** picks it; the note under the field confirms the attachment.
It is the UI equivalent of `--draft`.

An explicit draft whose target is neither `minicpm5_moe` nor `muse-glimmer`, or
whose target has an `lm_head` that is not Q8_0, Q5_K, Q6_K or IQ2_c66, **fails
the load** with a message naming the reason. Leave the field empty on other
models. With the field empty the engine looks for a compatible draft next to the
model file and attaches it if it fits; failures there are logged and skipped
rather than fatal (`AULTRAI_NO_AUTO_DRAFT` disables the search). For Muse
Glimmer DFlash defaults to auto k=4 (M=5 verify); `AULTRAI_DSPARK=0` disables
speculation.

### Vision (Qwen4 only)

Vision exists only for Qwen4 (`qwen4exp`) with a vision projector sidecar.
**MiniCPM5 has no vision** — there is no mmproj for `minicpm5_moe`, so images
attached under MiniCPM5 are not sent (see [Attachments](#attachments)).

- `--mmproj <file>` loads a projector GGUF explicitly. Without it, the loader
  auto-discovers the first `mmproj-*.gguf` next to the text model
  (`AULTRAI_NO_AUTO_MMPROJ=1` disables the search). An explicit `--mmproj` on
  a non-Qwen4 model fails the load; an auto-discovered one is skipped there.
- `--mmproj-info PATH` prints a projector's metadata and tensor table
  (read-only, no model load).
- Each image becomes **576 vision tokens** of context. Images are resized to a
  fixed 768×768 — aspect ratio is stretched, not letterboxed. Encoding happens
  at prefill time and is slow: roughly 5–6 s per image on a Radeon 780M, and
  the projector takes roughly 1 GB extra RAM (Qwen4 vision measurement,
  build `ef54da0`, 2026-12-12; reproduce the encoder timing with
  `aultrai.exe --vision-bench <mmproj>`).
- Image decoding to RGB is Windows-only for now; there is no POSIX decoder
  yet, so image requests fail there with "image decoding is not implemented
  on this platform".
- `/v1/models` (and `/api/v1/models`) report `capabilities.vision=true` for
  the loaded model only after the projector graph has actually run: at load
  time the engine encodes one synthetic warmup image, and if that warmup
  fails, vision is disabled and the text model still loads. The UI reads this
  flag to decide whether attached images are sent.

Send an image either by attaching it in the UI, or through the API as an
OpenAI-style `image_url` content part holding a base64 `data:` URL:

```json
{"role":"user","content":[
  {"type":"text","text":"What is in this picture?"},
  {"type":"image_url","image_url":{"url":"data:image/png;base64,…"}}
]}
```

Without a loaded projector the server answers 400 "this model has no vision
projector loaded".

### Editor connection panel

Bottom of the Models dialog: the base URL, model id, API key (`not-needed`)
and context size, each with a **Copy** button, plus ready-made snippets for
Continue (VS Code / JetBrains), Cline / Roo Code and cURL. The values follow the
loaded model and the current bind, so what you copy is what the server answers
on.

The build stamp at the very bottom (`build N · stamp`) is the same identity
`--version` prints.

---

## Settings — every field

Open with the gear in the left column (or the rail). Everything is stored in
this browser; **Save** applies, **Reset defaults** restores the defaults below.

| Field | Default | What it changes |
|---|---|---|
| **API server** | the page's own origin (`http://127.0.0.1:8080` when opened from `file://`) | Base URL the UI talks to. A trailing `/v1` is stripped. Use the LAN IP of the machine to drive the UI from another device. |
| **Manage models** | — | Opens the Models dialog |
| **temperature** | 0.7 | Sampling temperature for the manual sampling path. Tool-carrying rounds are capped at 0.3 (the setting itself is unchanged; the final answer pass keeps your value) — see [Tools](#tools) |
| **top-k** | 40 | Top-k cut |
| **top-p** | 0.9 | Nucleus cut |
| **max tokens** | 50000 | Answer budget per turn (`n_predict` / `max_tokens`). The field accepts 1 – 100000. The server is the authority: it clamps the budget to its context — first to `ctx`, then to the room left after the prompt — so a bigger number than the context is silently reduced (Settings shows a hint when the value exceeds the server context). This default is the UI's; an API request that omits `max_tokens` still defaults to 512 |
| **Use model sampling defaults** | on | When on, temperature/top-k/top-p are **not sent** and the server uses the model's own defaults for the current thinking mode. The three inputs are disabled. Turn it off to send your values. |
| **Reasoning** | on | Checked = thinking on (`no_think` false). Remembered per model. Models without a thinking channel ignore it. |
| **raw (no chat template)** | off | Sends the conversation as raw text through `/api/chat` with `raw: true`: no chat template, no system prompt, **no tools**. Use it to see exactly what the model does with plain text. |
| **Animated background** | on | Background animation; off adds the `no-anim` class |
| **Dark theme** | off | Light/dark palette |
| **fetch_url** | on | Lets the model fetch a URL through the server |
| **web_search** | on | Lets the model search through the server, using the engine preset below |
| **search engine** | ddg | Preset for `web_search`: `ddg` (DuckDuckGo), `mojeek`, `searxng` (self-hosted, needs the base URL below) or `custom` (URL template below). Google, Bing and Startpage are intentionally not offered. The server validates the choice and answers 400 for anything else |
| **SearXNG base URL** | — | Base URL of your SearXNG instance (e.g. `http://127.0.0.1:8888`); required by the `searxng` preset and must start with `http://` or `https://` |
| **Custom search URL template ({query})** | — | URL template for the `custom` preset (e.g. `https://example.com/search?q={query}`); required there, must start with `http://` or `https://` and contain `{query}`, which the server replaces with the encoded query |
| **get_time** | on | Lets the model read the current time (computed in the browser) |
| **screenshot** | off | Opt-in `screenshot` tool. Settings carries the warning "Captures your screen. The model receives only the file path, not the image." — see [Tools](#tools) |

Not in this dialog, on purpose:

- **presence / frequency / repetition penalties** are accepted by the API
  (`presence_penalty`, `frequency_penalty`, `repetition_penalty`, and
  `AULTRAI_REPEAT_PENALTY`) but have no UI field. With sampling defaults on, the
  server decides them (per-architecture, from the model's metadata).
- **Files (workspace)** (2.0) is in the Tools sheet, Workspace tab — see
  [Tools](#tools).
- **Context**, **Weights in RAM** and **MTP** live in the Models dialog because
  they all reload the model.

There is no system-prompt field. The system prompt is built by the UI from the
language switch and, when tools are on, the tool list.

---

## Tools

Tools on this page are the ones the **model** can call while answering, plus the
callable surface around them. Each toggle adds a function definition to the
request; when the model emits a call, the **browser** executes it against the
server and feeds the result back.

| Tool | Toggle | What it does | Result goes to |
|---|---|---|---|
| `fetch_url` | fetch_url | `GET /api/fetch?url=…` — server-side HTTP fetch, cached, 200 KB download cap, HTML stripped and trimmed to 12 000 characters | Tool result in the request; the call and a truncated output in the **tool-call trace** under the answer |
| `web_search` | web_search | `GET /api/search?q=…&engine=…` — the Settings preset (`ddg` by default, or `mojeek` / `searxng` / `custom`; the model may pass `engine` per call), converted to text (12 KB), cached. The server validates the preset, the SearXNG base URL and the custom template, and answers 400 listing the allowed engines (`ddg, mojeek, searxng, custom`) | Same |
| `get_time` | get_time | `new Date().toString()` in the browser | Same |
| `screenshot` | screenshot (Settings, **off** by default) | Asks the browser to capture the screen or window you pick (screen picker), encodes a PNG and saves it to `chats/<id>/shots/`. The model receives only the saved path and size as text — it does not see the image, even with a vision model loaded | Same |
| `ws_list` | Files (workspace) (2.0) | Lists the conversation's folder in the workspace | Same |
| `ws_read` | Files (workspace) (2.0) | Reads a text file, truncated at 16 KB | Same |
| `ws_write` | Files (workspace) (2.0) | Writes a whole file, creates parents | Same, plus a "N files written to chats/<id>/" note under the answer |
| `ws_mkdir` | Files (workspace) (2.0) | Creates a folder | Same |

The **Files (workspace)** switch itself is in the Tools sheet, Workspace tab
(MCP icon in the app bar → Workspace tab). It is on by default; turning it off
only removes these four tools from the model's list.

Behaviour worth knowing:

- **Rounds.** Up to six tool rounds per answer. The trace panel under the
  answer lists every call with its arguments and the first 4000 characters of
  the result.
- **Tool formats.** The streaming parser accepts what the model emits:
  `<tool_call>{json}</tool_call>`, `<tool_call><function=name><parameter=…>`,
  MiniCPM5 `<function name=…><param name=…>`, LFM, Inkling, and a bare or
  fenced JSON object `{"name":…,"arguments":{…}}`. The JSON form needs a
  non-empty name and one of `arguments` / `parameters` / `args` / `input`, so
  ordinary JSON in prose stays text. Each architecture gets its own tool
  instructions and chat template.
- **Path mapping.** Before a `ws_*` call is executed, the UI maps the model's
  path into `chats/<id>/`: backslashes are normalised, a drive letter and
  leading slashes are stripped, `.` and `..` segments are dropped (never
  popped), and repeated `chats/<id>/` or `workspace/` prefixes are collapsed.
  An absolute Windows path or `..` therefore lands inside the conversation
  sandbox instead of failing; the server still validates the final path.
- **Prose retry and salvage.** When a file-creation request comes back as prose
  instead of a `ws_write`, the UI retries once with a direct instruction. If
  it still comes back as prose, fenced code blocks in the answer are written
  into the workspace as real files (name from the fence info, a `file:`/`path:`
  comment, nearby text, or the language default) and the answer reports what
  was saved. The detector folds diacritics first, so Slovak requests ("napíš",
  "vytvor", "hru") behave like English ones. It triggers only for file
  requests, never for a plain question.
- **Tool-round limits.** A request that carries tools runs at temperature
  capped at 0.3, whatever the temperature setting says (Settings is not
  rewritten; the final answer pass uses your setting again). Its `max_tokens`
  comes from Settings (UI-capped at 100000, default 50000) instead of a fixed
  8192; the server then clamps it to the context room left after the prompt.
- **Screenshot is opt-in.** With the Settings switch off (the default) the
  tool is not offered to the model at all. When on, the browser screen picker
  decides what is captured; cancelling it, or a browser without screen
  capture, comes back to the model as a `screenshot error: …` result.
- **Duplicate guard.** An identical call (same tool, same arguments) is not
  executed twice; the model is told the call was already made.
- **Condensing.** Tool output longer than 1200 characters is first summarised by
  the model (360-token budget) before it enters the conversation; the full text
  stays in the trace. If the summary fails, the first 4000 characters are used.
- **Timeout.** Each tool call has a 20 s timeout (plus the stop signal).
- **Errors** come back to the model as text (`tool error: …`), so it can react
  instead of the turn dying.
- **Nothing is hidden.** Tool output is never written into the visible answer;
  it is the trace and the model's next request only.

When all three internet/time tools are off and Files is off, the request goes
out with no tool definitions and the model can only answer from the text.

---

## Workspace pane (2.0)

The folder icon in the app bar opens a right-hand pane over the current
conversation. Everything in it lives under `chats/<conversation id>/` in the
server workspace — the same sandbox the model's `ws_*` tools write to, so files
the model creates appear here as they are written.

### Opening and state

The toggle is per conversation, and so is everything about the pane: open or
closed, width, open tabs, expanded folders and the selected folder are stored
per conversation id in `aultrai_ws_ui_v1`. Switching chats switches the pane's
contents with it. When the server is unreachable the pane says "Cannot reach the
server" and the app-bar icon is disabled.

### Layout

Header: **Workspace**, the `chats/<id>/` path, and `↻` refresh.

Action row: **+ File**, **+ Folder**, **Upload**, **ZIP**, **Trash**.

Below it: the tab strip, the filter box, the file tree, and the preview.

### Tabs and filter

Clicking a file opens a tab and previews it; tabs stay open until `×` is
pressed, and `+` in the tab strip is a shortcut for **+ File**. The filter box
filters the tree by path substring, expands matching folders, and shows "No
matching files" when nothing matches.

### Tree

Directories expand and collapse; files show their size. The glyph is a hint at
the type: `<>` HTML, `#` text, `◫` image, `·` anything else. An empty folder
shows "This folder is empty".

### Preview

| File | Preview |
|---|---|
| Text and code | Line-numbered, first 64 KB, with "truncated at 64 KB" when cut |
| Image | Rendered inline, plus **Open in new tab** |
| HTML | Runs in a sandboxed iframe served from `/ws/chats/<id>/<file>`; **Run** reloads it, **Open in new tab** opens the same URL |
| Anything else | "Binary file" and a download link |

The HTML iframe and the `/ws/` response both carry a sandbox (scripts and forms
allowed, no same-origin access), so a generated page cannot call `/api/*` or
read the UI even when opened directly in a tab.

### Creating, uploading, downloading

- **+ File** asks for a name (default `index.html`) and creates an empty file in
  the selected folder, then opens it.
- **+ Folder** asks for a name; the new folder becomes the selected folder.
- **Upload** writes one file into the selected folder.
- **ZIP** downloads the whole conversation folder as `workspace.zip`.
- **Trash** lists the workspace trash with **Restore** per entry and **← Back to
  files**. There is no "empty trash".

### Resizing

Drag the splitter between the chat and the pane: 280 – 620 px, and it will not
eat the chat's 480 px minimum. The width is remembered per conversation. Below
1100 px of window width the pane floats over the chat instead and the splitter
is hidden.

### The Tools sheet

The **MCP** icon opens a modal sheet with two tabs. Its **Workspace** tab is a
second, whole-workspace view (the workspace root, not the conversation folder):

- the **Files (workspace)** toggle for the model's file tools (see
  [Tools](#tools));
- `Usage:` with the total bytes in the workspace;
- clickable breadcrumbs and a flat list of the folder and its subtree with
  **Delete**;
- **New folder**, **Upload**, **Download ZIP**, **Trash** (with restore);
- clicking a text file opens a plain textarea editor with **Save** / **Close**.
  Binary files answer "Binary file — open it locally or download the ZIP".

### Where it lives on disk

- Root: `--workspace DIR`, otherwise `<config dir>/workspace`
  (`%LOCALAPPDATA%\aultrai\workspace` on Windows, `$XDG_CONFIG_HOME/aultrai/workspace`
  elsewhere).
- Per-conversation folders: `chats/<conversation id>/`. Every model path is
  resolved **relative to that folder**, so two chats cannot see each other's
  files through the tools.
- The Tools sheet browses the root freely; the chat's own folder is just another
  folder under `chats/`.

### What it refuses

For a request that reaches the server (the UI maps model-supplied paths into the sandbox first - see [Tools](#tools)):

- Absolute paths and drive letters (`C:\…`).
- Any `..` segment, and any path that escapes the root after
  canonicalisation.
- The reserved `.trash` prefix (only the trash endpoints touch it).
- A single file over 8 MB, and any write that would push the workspace above
  2 GiB (quota).
- A ZIP download whose uncompressed total is over 512 MB.
- Remote access: the `/api/ws/*` and `/ws/*` routes answer 403 unless the
  request comes from loopback, or `AULTRAI_ALLOW_REMOTE_TOOLS=1` is set on the
  server.

Limits rather than refusals: the listing stops at four folder levels and 2000
entries, and a file is treated as binary when a NUL byte appears in its first
4096 bytes.

The sandbox constrains paths, not processes: it says what the file tools may
touch inside `chats/<id>/`. An MCP server or a shell server you configure runs
as your user and is outside its protection.

---

## MCP panel (2.0)

### The tab

The **MCP** icon in the app bar opens the Tools sheet on this tab (pressing the
icon again closes it; the sheet's Workspace tab is one click away). The table
lists configured servers: name and id, command and arguments, enabled, live
status (with the error if the last attempt failed), tool count, and **Test /
Edit / Delete**. Above it: **Add server** and **Discover tools**; the profile
indicator in the header shows `Profile: saved / syncing / offline / not
available` (2.0).

### Trust: what a server can do

> **MCP servers run outside the workspace sandbox and with your user
> permissions.** A server can read and write any file you can, use the network,
> and run commands. The engine starts it and talks to it; it cannot contain it.
> Only install servers you trust, and read the launch command before you save
> it.

The MCP tab is where servers are configured and started; treat every entry
there as a program you are choosing to run yourself.

### `mcp.json`: location and shape

Servers live in a separate file, `<config dir>/mcp.json` (on Windows
`%LOCALAPPDATA%\aultrai\mcp.json`), overridable with `AULTRAI_MCP_CONFIG`. They
are deliberately **not** in `profile.json`: a profile import can never add a
command that will be spawned.

```json
{
  "servers": [
    {
      "id": "files",
      "name": "File tools",
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "C:\\work"],
      "env": { "TOKEN": { "from_env": "FS_TOKEN" } },
      "enabled": true
    }
  ]
}
```

Fields: `id` (required, unique), `name` (falls back to `id`), `command`
(required), `args` (JSON array), `env` (references only), `enabled`.
Transport is stdio: one child process per enabled server, started lazily, JSON-RPC
2.0 over newline-delimited stdio (a `Content-Length` frame is accepted too).

### Adding and editing a server

**Add server** opens a form with exactly those fields. `args` must be a JSON
array and `env` a JSON object; both are validated before saving. Changing the
`id` of an existing entry deletes the old one and writes the new one. Save
writes `mcp.json` atomically; a running server with an unchanged command, args
and env keeps its process.

### MCP catalog (opt-in)

On top of hand-written entries the MCP tab can show a catalog of eight
verified servers (`web/mcp-catalog.json`, every entry `verified: true`). It
is behind a server flag: start the engine with `AULTRAI_MCP_CATALOG=1` and
`GET /api/mcp/catalog` serves it. With the flag unset (the default) the
endpoint answers 404 `{"error":"MCP catalog disabled. Set
AULTRAI_MCP_CATALOG=1"}` and the panel simply shows no catalog cards. The
usual MCP bind rules still apply first (a non-loopback bind without
`--allow-mcp`, or `--no-mcp`, answers 403 instead).

The panel carries the warning above as a persistent banner at the top of the
MCP tab, and the catalog section is labelled **runs outside the sandbox**.
Clicking **Add** on a catalog card first asks for confirmation (`Add MCP
server "<id>" from catalog?`); only then does it open the form prefilled with
the catalog entry, which you review and save yourself — nothing is spawned
by the click.

### Test, discover, call

- **Test** starts the server once and lists its tools.
- **Discover tools** fills the "Discovered tools" section: every tool of every
  enabled server, with its schema, plus a form to **Call** one tool with a JSON
  argument object. The raw JSON-RPC result is printed below the form.
- The same surfaces are HTTP: `GET /api/mcp/servers`, `POST`/`DELETE
  /api/mcp/servers?id=`, `POST /api/mcp/test?id=`, `GET /api/mcp/tools`,
  `POST /api/mcp/call` with `{server, tool, arguments}`.

### `from_env` references

Environment entries are references, never literals:

```json
"env": { "GITHUB_TOKEN": { "from_env": "GITHUB_TOKEN" } }
```

Any other shape is rejected with "env.NAME must be {"from_env":"NAME"} (literal
values are not allowed)". The child gets a minimal allowlist (`PATH`,
`SYSTEMROOT`, `TEMP`, `HOME`, `USERPROFILE`, `APPDATA`, `LANG`, …) plus the
resolved references — never the server's whole environment, so secrets that are
not explicitly referenced stay out of the child.

### Enabling it: loopback vs a network bind

| Bind | MCP |
|---|---|
| `127.0.0.1` / `localhost` / `::1` | **on** by default |
| any other `--host` | **off**; start with `--allow-mcp` to enable |
| `--no-mcp` | **off** everywhere, including loopback |

When MCP is off, every `/api/mcp/*` route answers 403 with "MCP is disabled for
this bind; restart with --allow-mcp or use localhost", and the panel shows it.
Spawning cannot be turned on from the UI — it is a startup decision.

### What the model can call

In this build MCP tools are **not** added to the model's tool list. The chat
model sees only the Tools toggles above. MCP tools are reachable from the MCP
tab's **Call** form, or from your own client via `POST /api/mcp/call`. Treat the
panel as a place to wire up, test and call MCP servers next to the model, not as
an automatic extension of it.

---

## HTTP API

The engine speaks the OpenAI shape on `/v1`, so existing clients work unchanged.
No API key is required.

### `/v1/chat/completions`

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"aultrai","messages":[{"role":"user","content":"hello"}],"max_tokens":256,"stream":true}'
```

- `model` is advisory: the single loaded model answers. `aultrai` is always a
  valid id, and so is the file name.
- `max_tokens` / `max_completion_tokens`: default 512 when omitted. Values are
  clamped to 1 – `ctx` (100000 when `ctx` is 0/auto-sized), then to the room
  left after the prompt — never rejected for size alone. The UI's 50000
  default is a UI setting, not an API default.
- Images (Qwen4 with a projector loaded): a content part
  `{"type":"image_url","image_url":{"url":"data:image/png;base64,…"}}` — the
  URL must be a base64 `data:` URL. Each image spends 576 context tokens; see
  [Vision](#vision-qwen4-only). Without a projector the request answers 400
  "this model has no vision projector loaded".
- `no_think`, or `chat_template_kwargs.enable_thinking: false`, turns thinking
  off for that request.
- `temperature`, `top_p`, `top_k`, `seed`, `stop`, `presence_penalty`,
  `frequency_penalty`, `repetition_penalty` are read; omitted fields fall back to
  the per-architecture defaults for the thinking mode.
- `tools` / `tool_choice` use the OpenAI function shape.
- `stream: true` returns server-sent events.

### `/v1/completions`

```bash
curl http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"aultrai","prompt":"Once upon a time","max_tokens":128,"stream":false}'
```

Raw completion, no chat template. `max_tokens` (or `n_predict`) is clamped the
same way.

### Streaming format

`text/event-stream`, one JSON object per event, terminated by `data: [DONE]`:

```
data: {"id":"…","object":"chat.completion.chunk","model":"…","choices":[{"index":0,"delta":{"content":"He"},"finish_reason":null}],"aultrai":{…}}

data: [DONE]
```

Reasoning arrives as `delta.reasoning_content`. Usage/timing arrives in the
extra `aultrai` object (`prompt_tokens`, `gen_tokens`, `ttft_ms`,
`prefill_tps`, `decode_tps`, …) — the same numbers the UI prints. An error
mid-stream is sent as `data: {"error":{"message":"…"}}` before the stream ends.
UTF-8 is clean across token boundaries. A comment `: ping` line is sent every
5 s while the engine is busy so proxies do not time out.

### Limits

- `max_tokens`: clamped to 1 – `ctx` (100000 when `ctx` is 0/auto-sized) and
  then to the room left after the prompt; larger values are clamped, not
  rejected. The server context (`--ctx` at startup, or the `ctx` of the load
  in `/api/load`) is the authority — the UI's 50000 max-tokens default and its
  65536 context default do not raise it.
- `prompt_tokens + max_tokens` must fit the context. If the prompt alone does
  not fit you get HTTP 400 `context length exceeded: prompt N tokens >= ctx M…`
  (non-stream) or an error event (stream). If only the answer budget would
  overflow, it is reduced to the room left.
- One request at a time: the second concurrent request gets "engine busy".

### `/v1/models` and `/api/v1/models`

`/v1/models` lists the loaded model first (also under the id `aultrai`), then
every GGUF in the models folder with architecture, quantization, size and a
`loaded` flag. `/api/v1/models` is the same inventory in a compact discovery
shape (`key`, `display_name`, `max_context_length`, `capabilities`). In both,
`capabilities.vision` is `true` only for the loaded model and only after its
projector passed the warmup encode at load (see [Vision](#vision-qwen4-only)).

### The same-origin `/api/*` surface

These are for this UI, not for third-party clients. `/api/*` is **same-origin
only**: cross-origin requests and CORS preflights are rejected, and a body-bearing
`POST`/`PUT`/`DELETE` must use `Content-Type: application/json`. `/v1/*` and
static files keep the permissive CORS header.

| Route | Purpose |
|---|---|
| `GET /health` | liveness and model identity |
| `GET /metrics` | last + rolling timings, request and token totals |
| `GET /api/info` | root URL, base URL, model, path, arch, ctx, build, loader state |
| `GET /api/models?dir=` | GGUF inventory for a folder |
| `POST /api/load` | load `{model, ctx, weights_ram, mtp, mtp_n, ple, draft, auto_fit}` |
| `GET /api/load`, `GET /api/load/status` | loader state, stage, elapsed, error |
| `POST /api/chat` | the UI's own streaming endpoint (`event: think/tok/meta/done/error`) |
| `POST /api/stop`, `POST /api/resume` | stop-all / clear the stop |
| `POST /api/pick-model`, `POST /api/pick-ple` | native file dialogs on the engine PC |
| `GET /api/browse?path=` | read-only folder listing (dirs + `*.gguf`) |
| `GET /api/fetch?url=`, `GET /api/search?q=` | the internet tools, server-side |
| `GET/PUT /api/profile` | server profile (2.0), revision-checked (`409` on a stale `rev`) |
| `GET /ws/<path>` | read a workspace file for the pane's preview (local only, HTML under a CSP sandbox) |
| `GET /api/ws/list|file|zip|trash`, `PUT /api/ws/file`, `POST /api/ws/mkdir|restore`, `DELETE /api/ws/entry` | workspace (2.0) |
| `GET/POST/DELETE /api/mcp/*` | MCP registry, test, tools, call (2.0) |
| `GET /api/mcp/catalog` | verified-server catalog; 404 unless the server runs with `AULTRAI_MCP_CATALOG=1` (2.0) |
| `GET /api/extension/version`, `POST /api/extension/update` | browser-extension self-update |

---

## Command line

`aultrai.exe --help` prints the same list. Commands are mutually exclusive; the
last one wins if you pass two.

### Commands

| Command | Does |
|---|---|
| *(no argument)* | serve + open the browser + wait for a model pick |
| `--serve` | HTTP server + UI |
| `--info` | model and tokenizer facts (arch, layers, heads, vocab, size); the arch line is marked `[not supported by the engine]` when the file would not load |
| `--list-models` | numbered `models/*.gguf` with size, quant, support; an unsupported file prints the reason |
| `--chat "text"` | print the templated prompt and its token ids |
| `--gen "text"` / `--gen-raw "text"` | generate once to stdout |
| `--bench` | fixed-prompt benchmark |
| `--bench-prefill` | prefill-only benchmark |
| `--tokenize`, `--tokenize-file`, `--detok` | tokenizer round trips |
| `--dump-tensors`, `--dump-tensor NAME` | tensor list / one tensor |
| `--draft-info PATH` | inspect a DSpark / DFlash draft |
| `--mmproj-info PATH` | inspect a vision projector GGUF (read-only) |
| `--vision-bench PATH` | run the vision encoder on a test image (no text model, no server) |
| `--selftest` | kernels versus the CPU reference |
| `--test-prefill "text"` | batched prefill versus token-by-token |
| `--logits "text"` | top-10 logits per step |
| `--mtp-test "text"` | MTP acceptance report |
| `--version`, `--help` | identity / usage |

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `--model PATH\|N` | `models/Qwen3-0.6B-Q8_0.gguf` | GGUF file, or the 1-based number from `--list-models`. Serving without `--model` reuses the last loaded model, else the largest supported file in `models/`. |
| `--serve` | — | start the server |
| `--port N` | 8080 | port; the next free one up to 8100 is used if taken |
| `--host ADDR` | 127.0.0.1 | bind address |
| `--open` / `--no-open` | open only in the no-argument mode | open the UI in a browser |
| `--defer-load` (`--no-auto-load`) | off | serve with no model; pick it in the UI |
| `--models-dir D` | `models` | folder the picker scans |
| `--workspace D` | `<config>/workspace` | sandboxed file root for the UI and tools (2.0) |
| `--allow-mcp` | off | enable MCP on a network bind (2.0) |
| `--no-mcp` | off | force MCP off, even on loopback (2.0) |
| `--ctx N` | 16384 | context size; `0` = auto-fit to a 128k RAM cap |
| `-n N` | 64 | tokens to generate for the CLI generate commands |
| `--temp F` | 0.0 | CLI temperature (0 = greedy) |
| `--top-k N` / `--top-p F` | 40 / 0.9 | CLI sampling |
| `--no-think` | off | disable the thinking prefill server-wide |
| `--ple PATH` | — | external n-gram/PLE shard for split GGUFs |
| `--mmproj PATH` | auto-discovered | vision projector GGUF (Qwen4 only); default: first `mmproj-*.gguf` next to the model — see [Vision](#vision-qwen4-only) |
| `--draft PATH` | - | DSpark / DFlash draft GGUF |
| `--mtp` / `--no-mtp` | on | speculative decoding; `--no-mtp` forces the plain path |
| `--mtp-n N` | 1 | draft tokens per round, 1–4 |
| `--stream-weights` (`--weights-on-disk`) | off | keep weights on disk and stream them |
| `--weights-ram P` | 100 | percent of weights kept in RAM (0–100) |
| `--auto-memory` | off | fit the model into `--cache-gb` |
| `--cache-gb N` (`--ram-budget`) | 0 | RAM budget for that mode (0 = half of RAM) |
| `--auto-fit` | off | plan ctx/layers/streaming for this device, then load |
| `--no-native-q4k` | off | dequantise Q4_K to Q8_0 instead of keeping 4-bit |
| `--prefill-chunk N` | 512 | tokens per batched prefill pass |
| `--prefill-kv-span N` | 2048 | KV span where a full chunk still fits one submission |
| `--pp N` | 512 | prompt tokens for the benchmarks |
| `--runs N` | 3 | benchmark repetitions |
| `--layers N` | all | load only N layers (output differs from the full model) |
| `--validation` | off | Vulkan validation layers |
| `--profile` | off | per-token CPU timing breakdown |
| `--nobarrier` / `--barrier`, `--debug` | off | engine-level switches for measurements |

### Environment variables

`AULTRAI_*` variables are **diagnostics and test hooks** unless a page says
otherwise. The ones that change product behaviour are documented above
(`AULTRAI_ALLOW_REMOTE_TOOLS`, `AULTRAI_MCP_CONFIG`, `AULTRAI_MCP_CATALOG`,
`AULTRAI_NO_AUTO_MMPROJ`, `AULTRAI_STREAM_WEIGHTS`,
`AULTRAI_AUTO_MEMORY`, `AULTRAI_MAX_DEVICE_MB`). The rest (`AULTRAI_DBG_PROMPT`,
`AULTRAI_V1_TRACE`, `AULTRAI_DSPARK_DUMP`, `AULTRAI_WS_QUOTA_BYTES`,
`AULTRAI_REPEAT_PENALTY`, the kernel toggles) are for measurement and debugging;
do not build a workflow on their names or defaults.

---

## Keyboard and mouse

The UI has no global hotkeys. What exists:

| Input | Where | Action |
|---|---|---|
| `Enter` | message box | Send |
| `Shift+Enter` | message box | Newline |
| `Enter` | model path / models folder fields | Load / Scan |
| `Esc` | conversation search | Clear the filter |
| `Esc` | Tools sheet, file editor, HTML answer preview | Close it (the Workspace pane stays open) |
| `Ctrl+V` | anywhere in the chat | Attach a clipboard file |
| Drag and drop | anywhere in the window | Attach files |
| Double-click | a model card | Load that model |
| Double-click | preview splitter | Reset the pane width |
| Drag | think panel handle | Set the reasoning block's maximum width (up to 50 % of the window) |
| Drag | HW X-Ray splitter | Resize the HW pane; the height is remembered |

Settings and Models close with their `×` or by clicking outside the sheet;
there is no Esc binding on those two.

---

## Troubleshooting

### The model is too big

Symptom: the loader fails with an out-of-memory error (`out_of_device_memory`)
or a plan/allocation refusal instead of a working model.

- Lower **Context** first — KV and SSM state grow linearly with it.
- Lower **Weights in RAM** to stream part of the weights from disk.
- Start with `--stream-weights`, or with `--auto-memory --cache-gb N` to keep the
  working set inside a RAM budget.
- `--auto-fit` plans context, layers and streaming for the device before
  allocating anything; it refuses with a reason rather than failing mid-load.

### The first start is slow

Expected. The first load of a file repacks it into the engine's layout and writes
`<model>.gguf.aultrai` next to it. The loader strip shows elapsed seconds and the
phase. Later loads map the cache and start much faster; a different file (a new
download, another path) is repacked on its own first load.

### GPU not found

The engine is AMD Vulkan only. If startup prints:

- "No Vulkan devices" — no Vulkan loader or no driver. Install the AMD driver;
  only on a machine with no loader at all, use the `vulkan-1-fallback.dll` from
  the release (renamed to `vulkan-1.dll`).
- "Vulkan loader/instance 1.2 or newer is required" — the loader is too old.
- "No suitable Vulkan device" — a device was found but is not usable for
  compute (an NVIDIA or Intel-only machine falls here).

### "Cannot reach the server"

- The side panel says **server offline** and the dot is red: the page cannot
  reach `/api/info`.
- Check the **API server** field in Settings — it must point at the engine's URL.
  When the UI is opened from `file://` the field is used as-is; when the engine
  serves the page, its own origin is the default.
- Open `http://127.0.0.1:8080/health` in the browser. If that fails, the engine
  is not running (or is on another port — check the console line it printed).
- The Workspace pane prints "Cannot reach the server" in place of the tree, and
  the Tools sheet shows **Profile: offline**; the folder and MCP icons are
  disabled until the server answers again.

### A model is marked unsupported

The model card (and `--list-models`) names the reason:

- `arch '…' not supported` - no engine row for the architecture. `llama` needs a
  known dense tokenizer; `qwen2moe` has no row.
- `llama.attention.sliding_window > 0` - Mistral-style sliding-window llama
  files are refused; the dense llama graph has no SWA path.
- `head_dim … (engine needs 128 or 256)` - the attention shape is not
  implemented.
- missing tensors, or `qkv biases are required` for `qwen2` - the file is not
  the shape the row expects.

`aultrai.exe --info --model FILE` prints the arch line (marked when it would not
load) and the tensor facts; [MODELS.md](MODELS.md) has the full table.

### A tool call was refused

- The server log names the reason: "absolute path", "path escapes the
  workspace", "reserved path", "file too large", "workspace quota exceeded
  (2 GiB)".
- The model must use paths relative to `chats/<conversation id>/`. The UI maps
  absolute paths and `..` into that folder before sending; a path that still
  escapes it is refused by the server.
- If the model printed a tool-call tag into the text instead of making a
  structured call, the answer says so — turn the Tools toggles off for that task
  or retry.
- Network tools failing ("fetch failed", "search failed") are HTTP 502 from the
  server: the machine has no outbound access, or the site refused the request.

### The MCP panel is read-only

"MCP is disabled for this bind; restart with --allow-mcp or use localhost."
Spawning is a startup decision; `--no-mcp` overrides everything.

### The panels answer "server build does not support this yet"

The Workspace and MCP routes are 2.0. A 1.0 build serves the same UI but not
those routes; the sheet says so instead of failing silently.
