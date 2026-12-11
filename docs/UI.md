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
