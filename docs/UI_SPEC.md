# aultrai — API + špecifikácia natívneho UI

Tento dokument je **zadanie pre AI agenta**: postav z neho natívne Windows UI
nad bežiacim `aultrai` serverom. API časť je presná (prevzatá z `src/server.cpp`),
UI časť je požiadavka — implementácia je na tebe.

> Stav: engine beží na `http://127.0.0.1:1234`, OpenAI-kompatibilné API je hotové
> a otestované (19 automatických kontrol), tool calling funguje.

---

## 1. Základy

| vec | hodnota |
|---|---|
| Base URL | `http://127.0.0.1:1234` |
| OpenAI API | `http://127.0.0.1:1234/v1` |
| Autentifikácia | **žiadna** — `Authorization` hlavička sa ignoruje, pošli čokoľvek |
| Content-Type | `application/json; charset=utf-8` |
| Kódovanie | UTF-8 (stream môže rozdeliť viacbajtový znak — viď §4) |
| CORS | `OPTIONS /.*` → 204 + `Access-Control-Allow-*` |
| Limit tela | 4 MiB |

Server je **single-engine**: v jednom čase beží jedna generácia. Požiadavky sa
**radia do frontu** (až 30 min), nie sú odmietnuté.

---

## 2. Endpointy

### 2.1 `GET /health`
```json
{"ok":true,"model":"Qwen_Qwen3-Coder-Next-IQ3_XXS.gguf"}
```
Použi na čakanie pri štarte (model sa načítava 2–60 s).

### 2.2 `GET /api/models` — zoznam modelov pre picker
```json
{
  "current": "Qwen_Qwen3-Coder-Next-IQ3_XXS.gguf",
  "ctx": 8192,
  "models": [
    {"name":"Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf","arch":"qwen35","quant":"IQ2_S",
     "mixed":true,"mix":"IQ2_S 15% | IQ2_XXS 15% | Q2_K 13%","gb":7.84,
     "supported":true,"reason":""},
    {"name":"Qwen_Qwen3-Coder-Next-IQ3_XXS.gguf","arch":"qwen3next","quant":"IQ3_XXS",
     "mixed":false,"mix":"IQ3_XXS 79% | IQ3_S 18% | Q8_0 1%","gb":29.55,
     "supported":true,"reason":""}
  ]
}
```
- `name` = **presne názov súboru** v `models/` — to posielaš do `/api/load` aj do `model` v OpenAI requestoch (server ho ignoruje, ale drž sa ho).
- `quant` = typ, ktorý vlastní najviac **bajtov**; `mixed` = žiadny typ nemá >50 %
  (tieto GGUF sú zmiešané recepty), `mix` = top 3 typy s podielom. UI má zobraziť
  `quant` a pri `mixed:true` aj `mix` (tooltip alebo malý text).
- `supported=false` → model sa nedá načítať, `reason` hovorí prečo.
- `gb` = veľkosť súboru; `ctx` = aktuálny kontext servera (nemenný za behu).

### 2.3 `POST /api/load` — prepnutie modelu
```json
{"model": "Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf"}
```
Odpoveď: `{"ok":true,"error":""}` alebo `{"ok":false,"error":"..."}`.
- Trvá 2–60 s (načítanie + repack). **Zablokuje engine** — UI má počas toho
  zobraziť progres a zakázať odosielanie.
- Po úspechu sa zmení `current` v `/api/models`.

### 2.4 `POST /api/chat` — natívny chat so streamovaním (odporúčané pre UI)

Request:
```json
{
  "messages": [
    {"role":"system","content":"Si pomocník."},
    {"role":"user","content":"Ahoj"}
  ],
  "n_predict": 512,
  "temp": 0.7,
  "top_k": 40,
  "top_p": 0.9,
  "no_think": false,
  "raw": false
}
```
| pole | typ | default | význam |
|---|---|---|---|
| `messages` | array | — | `role` ∈ `system`/`user`/`assistant`/`tool`, `content` string |
| `n_predict` | int 1..8192 | 512 | max nových tokenov |
| `temp` | float | 0.7 | 0 = greedy |
| `top_k` | int | 40 | |
| `top_p` | float | 0.9 | |
| `no_think` | bool | false | vypne „thinking" (Qwen3.5/3.8) |
| `raw` | bool | false | pošle poslednú správu **bez chat template** (čistý prompt) |

Odpoveď: `text/event-stream` (SSE), formát `event: <name>\ndata: <json>\n\n`:

```
event: meta
data: {"prompt_tokens":10,"model":"Qwen_Qwen3-Coder-Next-IQ3_XXS.gguf"}

event: tok
data: {"t":"Ahoj"}

event: tok
data: {"t":"!"}

event: done
data: {"ttft_ms":305.2,"prefill_ms":305.2,"prefill_tps":32.8,"prompt_tokens":10,
       "decode_ms":894.0,"decode_tps":20.1,"gen_tokens":19,"total_ms":1212.7,
       "aborted":false}
```
- `tok.t` = **prírastok textu** (UTF-8-bezpečný: server drží neúplný znak).
- `done` príde **len ak klient neprerušil spojenie**. Pri `Stop` (zrušený HTTP
  request) server generovanie zastaví, ale `done` už nemá kam poslať — UI si text
  ponechá a označí odpoveď lokálne ako „zastavené".
- `error` event: `{"error":"..."}` — napr. pretečený kontext:
  `{"error":"context length exceeded: prompt 9000 tokens + n_predict 512 > ctx 8192. ..."}`
  Po `error` už `done` nepríde; spojenie sa korektne ukončí.
- Guard je `prompt_tokens + n_predict <= ctx`. UI má posielať `n_predict` ≤
  `ctx - prompt_tokens` (posledné `prompt_tokens` pozná z `meta`).

### 2.5 `GET /metrics` — štatistiky pre status bar
```json
{"model":"...","uptime_s":123.4,"kv_pos":42,
 "last":{"prompt_tokens":10,"gen_tokens":19,"ttft_ms":305.2,"prefill_ms":305.2,
         "prefill_tps":32.8,"decode_ms":894.0,"decode_tps":20.1,"total_ms":1212.7},
 "total":{"requests":3,"tokens_in":40,"tokens_out":57,
          "avg_ttft_ms":300.1,"avg_prefill_tps":30.0,"avg_decode_tps":19.5}}
```

### 2.6 OpenAI kompatibilné (pre OpenCode, Cline, SDK)

`GET /v1/models` → `{"object":"list","data":[{"id":"<file>.gguf","object":"model",
"created":0,"owned_by":"aultrai","context_length":8192}]}`

`POST /v1/chat/completions` — plný OpenAI chat:
- `messages` (aj multipart `content:[{type:"text",text:"..."}]`)
- `max_tokens` / `max_completion_tokens` (clamp 1..8192), `temperature`, `top_p`, `top_k`, `seed`, `stop` (string alebo array)
- `stream` (bool), `tools` / `tool_choice` (Qwen3 XML aj JSON syntax), `no_think`
- non-stream: `choices[0].message.{role,content,tool_calls}`, `finish_reason` ∈ `stop|length|tool_calls`, `usage.{prompt_tokens,completion_tokens,total_tokens}`
- stream: `data: {...chat.completion.chunk...}` … `data: [DONE]`; **obsah chodí pred `finish_reason`**, práve jeden finish chunk, `delta.tool_calls` s `{index,id,type,function:{name,arguments}}`

`POST /v1/completions` — legacy text completion (`prompt` string/array), stream aj non-stream.

**Chyby:** `400` = zlý JSON / prázdny prompt / **pretečený kontext**:
```json
{"error":{"message":"context length exceeded: prompt 4409 tokens + max_tokens 16 > ctx 4096. ..."}}
```
`429` = engine obsadený (po novom sa čaká, takže skoro nikdy).

---

## 3. Čo má UI robiť

### 3.1 Rozloženie (jedno okno)
```
┌──────────────────────────────────────────────────────────────┐
│ [Model ▾]  29,6 GB · qwen3next · ctx 8192   ● 20,1 t/s   ⚙  │  status bar
├───────────────┬──────────────────────────────────────────────┤
│ MODELY        │  chat (scroll, markdown, code bloky)         │
│ ● Coder-Next  │  ┌ user ────────────────────────────────┐    │
│ ○ 27B IQ2_XS  │  │ ahoj                                 │    │
│ ○ ...         │  └──────────────────────────────────────┘    │
│ [Načítať]     │  ┌ assistant ───────────────────────────┐    │
│               │  │ Ahoj! ...                            │    │
│ Parametre     │  └──────────────────────────────────────┘    │
│ temp  [0.7]   │                                              │
│ top_p [0.9]   │                                              │
│ top_k [40]    │                                              │
│ max_tok [512] │                                              │
│ [x] no_think  ├──────────────────────────────────────────────┤
│ [ ] raw       │  [ textarea................................ ] │
│               │  [Poslať] [Stop]      10 tok · 305 ms TTFT   │
└───────────────┴──────────────────────────────────────────────┘
```

### 3.2 Povinné funkcie
1. **Výber modelu** podľa názvu súboru z `/api/models`; tlačidlo „Načítať" →
   `POST /api/load`; počas načítavania progres + blokované odosielanie.
2. **Chat so streamovaním** cez `/api/chat`; text sa objavuje po tokenoch.
3. **Stop** — zruší HTTP request; server generovanie zastaví (nemá komu poslať
   `done`), UI si ponechá už prijatý text a označí odpoveď ako „zastavené".
4. **Parametre**: temp, top_p, top_k, max tokens, `no_think`, `raw` — posielajú sa v každom requeste.
5. **Status bar**: model, veľkosť, arch, kvant, ctx (z `/api/models`), a live
   t/s + TTFT z `done` eventu (alebo z `/metrics` každé 2 s).
6. **História** v pamäti (pole správ) — posiela sa celá v `messages`.
7. **Nový chat** — vyčistí históriu (a tým aj kontext).
8. **Chyby**: pretečený kontext zobraziť čitateľne. Pri `/api/chat` príde
   `event: error` s textom „context length exceeded: prompt N + n_predict M >
   ctx C …"; pri `/v1/*` je to HTTP 400. Appka nesmie spadnúť.
9. **Markdown-lite**: aspoň ``` code bloky monospace a **bold**; zvyšok ako text.
10. **Kopírovanie** odpovede (kontextové menu alebo tlačidlo).

### 3.3 Voliteľné (bonus)
- Uloženie nastavení (JSON v `%APPDATA%`).
- Zobrazenie `prompt_tokens` a rýchlosti pod každou odpoveďou.
- Klávesy: Enter = odoslať, Shift+Enter = nový riadok, Esc = stop.
- Automatický scroll, len ak je používateľ na konci.

### 3.4 Čo UI **nesmie**
- Nevolať `/api/load` počas generovania.
- Nezabudnúť na UTF-8: **skladaj bajty a dekóduj až celý znak** (viď §4).
- Nepredpokladať, že `data:` príde po riadkoch — SSE bloky sú oddelené `\n\n`.

---

## 4. SSE parsing — najčastejšia chyba

Server posiela `event: X\ndata: {...}\n\n`. Pri čítaní streamu:

1. čítaj **bajty**, nie stringy;
2. akumuluj do bufferu a hľadaj `\n\n` (koniec eventu);
3. v bloku nájdi riadok `event:` a `data:`, `data` parsuj ako JSON;
4. **nikdy** nedekóduj `tok.t` samostatne — server garantuje, že `t` je celý
   UTF-8, ale tvoj HTTP klient môže rozdeliť bajty. Drž `byte[]` buffer a
   dekóduj ho ako UTF-8 až po prijatí celého eventu.

Príklad (C#) — **bajtový buffer, dekódovanie až po celom evente**:
```csharp
using var resp = await http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead);
using var stream = await resp.Content.ReadAsStreamAsync();

var chunk = new byte[8192];
var pending = new List<byte>(8192);          // nedokončený bajtový blok
var utf8 = new UTF8Encoding(false, false);   // invalid bytes nesmú hodiť výnimku

while ((n = await stream.ReadAsync(chunk)) > 0) {
    pending.AddRange(chunk.AsSpan(0, n).ToArray());
    while (true) {
        int sep = IndexOfDoubleNewline(pending);   // hľadaj 0x0A,0x0A
        if (sep < 0) break;
        string block = utf8.GetString(pending.GetRange(0, sep).ToArray()); // celý event
        pending.RemoveRange(0, sep + 2);
        // block: "event: tok\ndata: {\"t\":\"Ahoj\"}" -> spracuj
    }
}
```
`data:` riadok parsuj ako JSON (`{"t":"..."}`). Nikdy nedekóduj surové bajty
streamu priebežne — viacbajtový znak sa môže rozdeliť medzi dva `ReadAsync`.

---

## 5. Odporúčaný stack

| voľba | prečo | na stroji |
|---|---|---|
| **C# / .NET 8 + WPF** (odporúčané) | natívne Windows, `HttpClient` + SSE bez závislostí, tmavý štýl sa dá spraviť čistým XAML-om, `dotnet publish -r win-x64 --self-contained` = jeden .exe | **SDK 8.0.133 je nainštalovaný** |
| C# / .NET 8 + WinForms | najjednoduchšie pre slabší model (žiadny XAML), ale vyzerá zastaralo | SDK je |
| Java 21 + JavaFX | ak chceš JVM; SSE cez `java.net.http.HttpClient` | Java 21 je, JavaFX SDK nie |
| Python + PySide6 | najrýchlejší vývoj, ale balenie je ťažšie | treba pip install |

**Odporúčanie:** WPF. Je to jediná voľba, kde „pekný tmavý vzhľad" nevyžaduje
externé balíky — stačí `Style`/`ControlTemplate` v XAML. WinUI 3 neodporúčam
(Windows App SDK + MSIX balenie = veľa miest, kde to slabší model pokazí).

Požiadavky: **žiadne externé NuGet balíky**; JSON (`System.Text.Json`), HTTP
(`HttpClient`) aj SSE parsovanie sú v štandardnej knižnici.

Build a spustenie:
```powershell
cd ui\aultrai-ui
dotnet build -c Release
dotnet run -c Release
# alebo jeden .exe:
dotnet publish -c Release -r win-x64 --self-contained true /p:PublishSingleFile=true
```

---

## 6. Akceptačné kritériá

UI je hotové, keď:
1. Po štarte nájde server (`GET /health`) a vypíše model + ctx.
2. Dá sa prepnúť model a UI to prežije (stav „načítavam…" → nový model v status bare).
3. Chat streamuje text po tokenoch (vidno prírastky, nie naraz na konci).
4. `Stop` preruší generovanie a text zostane.
5. `max_tokens=8` vráti krátku odpoveď a UI ju zobrazí celú.
6. Pri pretečenom kontexte sa zobrazí zrozumiteľná chyba, appka nespadne.
7. Diakritika a emoji sa zobrazujú správne (žiadne `�`).
8. Status bar ukazuje rozumné t/s (10–25 pre 80B).

---

## 7. Hotový prompt pre AI, ktorá má UI napísať

> Si senior Windows developer. Podľa dokumentu `docs/UI_SPEC.md` (sekcie 1–6)
> napíš **kompletnú aplikáciu v C# .NET 8 + WPF**, ktorá je klientom bežiaceho
> servera `http://127.0.0.1:1234`. Požiadavky:
> - jeden `.csproj`, `net8.0-windows`, žiadne NuGet balíky,
> - `MainWindow.xaml` + `MainWindow.xaml.cs` (+ `Models.cs` ak treba),
> - SSE stream z `POST /api/chat` parsuj podľa §4 (bajty → `\n\n` bloky → JSON),
> - všetky polia a endpointy presne podľa §2, žiadne vymyslené,
> - stav „engine busy"/pretečený kontext ošetri podľa §3.2 bod 8,
> - výsledok musí pokryť akceptačné kritériá zo §6.
> Na konci mi daj presné príkazy na build a spustenie.

---

## 8. Rýchla referencia (copy-paste)

```bash
curl http://127.0.0.1:1234/health
curl http://127.0.0.1:1234/api/models
curl -X POST http://127.0.0.1:1234/api/load -H "Content-Type: application/json" \
     -d '{"model":"Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf"}'
curl -N -X POST http://127.0.0.1:1234/api/chat -H "Content-Type: application/json" \
     -d '{"messages":[{"role":"user","content":"ahoj"}],"n_predict":64,"temp":0.7}'
curl http://127.0.0.1:1234/metrics
```
