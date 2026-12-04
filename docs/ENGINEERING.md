# aultrai — Essential Rules (architektura + Cisty kod + testy)

Jedny dokument pre cely projekt. Kto'lko'vek (clovek aj agent) pokracujuci
v vyvoji sa riadi tymto suborom. Aktualny stav a miery su datumovane; menia sa
len s meranim.

---

## 1. Ucel a metri

Lokalny Vulkan inference engine pre AMD iGPU (Ryzen 780M, UMA) s cielom byt
**rychlejsi a uzititelnejsi ako llama.cpp Vulkan** na rovnakom hardvéri a niest
5 EUR privacy-first produkt (agent bez cloudu).

| meta | hodnota | stav (2026-10-31) |
|---|---|---|
| prefill (pp512) | >= 300 t/s | 161 az 185 t/s (batch+m8) |
| decode | 27 az 30 t/s | 16 az 23 t/s |
| kvalita odpovede | zhoda s llamou (head2head) | prefill-parita overena na 0.01-0.06 nats |
| UTF-8 | validne vsade (server, UI, subory) | OK (emoji, diakritika) |
| MTP | default OFF | OFF |

Zakladne pravidlo merania: **ziadne tvrdenie bez mena, datumu a cisla.** Komentare
v kode, ktre vysvetluju preco, musia obsahovat nameranu hodnotu (pozri §5).

---

## 2. Architektura

### 2.1 Vrstvy a zavislosti (podlzu nadobudaju len smerom dole)

```
main.cpp / cli_cmds.cpp        (CLI, diagnostické prikazy)
        |
server/ (HTTP, SSE, sablony, JSON)          src/server/*.cpp
        |
model/ (Engine: grafy, runtime, sampling)   src/model/*.cpp
        |
quant (CISTE CPU kodexy, testovatelne)      src/model/quant.cpp
        |
vk/ (zariadenie, buffery, pipeliny)         src/vk/vk_ctx.cpp
        |
SPIR-V kernely (GLSL .comp)                 src/vk/kernels/*.comp
```

Model NESMIE mat include z `server/` ani `main`. Server nesmi priamo volat vk/*.
Kvantizacne kodexy su bez Vulkan Ziadne — daju sa testovat na CPU.

### 2.2 Moduly enginu (src/model/)

| subor | zodpovednost |
|---|---|
| internal.h | PC push-constans, PreDispatch (kontext blokov), deklarácie kodexov |
| quant.cpp | half<->float, dequant vsetkych formatov, quantize q8/q4k. **Ciste CPU.** |
| config.cpp | ArchDesc tabulka + load_config (jediny zdroj pravdy pre typ modelu) |
| pipes.cpp | create_pipelines + vyber pipeline pre fmt (moe_pipe_*, gemv_pipe, gemm_pipe) |
| weights.cpp | alokact act/scratch areny, wq_* mmap cache vah, import chunkov |
| repack.cpp + repack_blob.cpp | GGUF -> SoA nativne bloby (append_q8 = repack_append) |
| graph_seq.cpp | legacy M=1 graf (len A/B fallback, viz invarianta 3.2) |
| graph_pre.cpp | batch graf (M rows = dyn[4]), out-norm + head |
| graph_pre_moe.cpp | **emit_pre_moe** — router, sort, gate/up, down, shared expert (JEDEN zdroj pravdy pre batch MoE) |
| mtp.cpp | draft + verify (default OFF) |
| runtime.cpp | embed, run_token, ingest, prefill, reset |
| sampling.cpp | penalties, sample, sample_row, generate |
| selftest.cpp + selftest_tensors.cpp | GPU-vs-CPU referencne testy kodexov/tensorov |
| debug.cpp / bench.cpp | dumpy, profily, mikropocitace |

Model: `src/model.cpp` (init/shutdown), `src/gguf.cpp`, `src/tokenizer.cpp`,
`src/common.h` (utf8 helpers), `src/server/*.cpp` moduly (json/web/tools/models/
app/gen/routes_api/routes_v1/server), `src/cli_cmds.cpp`.

---

## 3. Invarianty (porusenie = known bug; vysvetlenie + data)

1. **Batch graf je cesta k parite s llamou.** Ucenecke forcing k30 → `3`,`9`,`1`,EOS
   = llama do 0.06 nats (2026-10-31, dbg --prefill-logits). Sekvacny (legacy) MoE
   driftuje ~0.06 residual/vrstvu → chat sa ukonci po 2 toknoch.
2. **Decoduje sa cez batch graf s M=1** (`cmd_dec_`, build_prefill_graph(mrows=-1)).
   `AULTRAI_DECODE_SEQ=1` obnovi stary graf = vrati early-EOS chybu. Nikdy nie je
   default.
3. **Chat sablona je byte-identicka s oficialnym jinja renderom**
   (`tools/prompt_diff.py` → IDENTICAL). Specialne tokeny sa v zdrojaku nesmju
   pisat ako raw retazce (`<|...|>`) — nastrojovy pipeline ich zaze (silent
   corruption). V kodu aj skriptoch sa skladaju z `chr(60)`/`chr(62)`.
4. **UTF-8 je validny na hranici servera** (`utf8_safe_len`/`utf8_clean` + SSE hold).
   Emoji smie na vystupe len ako platna 4B sekvencia; ak vidis `F0 9F` bez
   pokracovania, je to model drift, nie detokanizacna chyba.
5. **Router oboch grafov pouziva GEMM s force_i8** (inak sa rojdu experti).
6. **MTP default OFF**, `--nobarrier` sa nepouziva nikdy (korektnost).
7. **Na GPU je naraz len jeden 20GB engine** (pred llamou/probami zabij aultrai).
8. **Nove `.comp` jadro: vzdy spusti najprv `build.bat`** (compile + embed SPIR-V);
   `build_dbg.bat` nove jadro nekompiluje, len znova nahranuje build\spv.
9. Casove razitka (CUDA events / Vulkan timestamps) na tomto driveri **neverne
   klamu** — meraj wall-time delta (skip env) alebo --bw-bench; nepostavuj
   rozhodnutia na [prof] cislach.
10. `radeontop`/perf counter 'GPU Engine' nemaju pre Vulkan compute vyznam.

---

## 4. Cisty kod — pravidla

1. **max 600 riadkov na subor** — vynucuje `tools/check_sizes.py` (T0). Vyimka len
   generovane datove tabulky s markerom `// DATA-TABLE` na riadku 1.
2. Jeden modul = jedna zodpovednost; nova funkcionalita = novy modul + test,
   nie zalatanie do monolitu.
3. Funkcia > ~150 riadkov sa rozdeli na clenske metody s kontextovym structom
   (vzor: `PreDispatch` + `emit_pre_moe`, `repack_append`).
4. Komentare vysvetluju PRECO + namerane cislo + datum (`measured 2026-10-30: ...`).
   Ziadne komentare ktore opisuju CO.
5. Ziadne silent fallbacky — fallback loguje a ma env na vypnutie.
6. Debug prepinace: `AULTRAI_*` (konzistentne mena; vid §7), vzdy A/B len,
   nikedy default ON.
7. Nomenklatura: `snake_case` metody/lokaly, `trailing_` clenske, `kPascalCase`
   konstanty, `.comp` subory `popis[_variant].comp`.
8. Commit message: co + preco + ako overene. **Komituje sa len po zelenych T0-T1.**

---

## 5. Testy — pristup a povinnosti

### Vstup
```
tests/run_all.ps1            # T0 + T1 (rychle, bez modelov na GPU navyse)
tests/run_all.ps1 -Full      # + T2 selftest + T3 llama parita (pomaly, GPU lock)
```

### Tiers
| tier | co | kedy |
|---|---|---|
| T0 | `tools/check_sizes.py` | vzdy pred commitom |
| T1 | `tools/regression_probes.py` (math 391, sum 10001, capital Canberra, stream+UTF-8) | vzdy pred commitom; server na :1234 |
| T2 | `aultrai_dbg --selftest` (GPU vs CPU kodexy, tensor parita) | pri zmene quant/pipes/repack/runtime |
| T3 | `tools/t071_tail.py`, `tools/quality_vs_llama.py`, `tools/prompt_diff.py` | pri zmene sablony/grafov/kernelov; pred release |

### Pravidla
- Zmena kernelu: T0-T1 + T2 (selftest_full_tensor) + T3 pre dotknuty model.
- Novy model: T0-T1 + T2 na danom GGUF + T3 head2head vs llama.
- Nova sablona/endpoint: byte-golden (prompt_diff) + T1.
- Zlaté vektory sa regeneruju len zmerane skriptom, nikdy rucne.
- Pred T3: `taskkill aultrai.exe` (GPU exclusivity), po nom restart servera.

---

## 6. Ako pridat ...

**Novy modelovy typ:** radek do `config.cpp` ArchDesc → caps_ → ak ina vrstva,
novy emitent bloku (vzor `emit_pre_moe`) → T2 + T3.
**Novy kernel:** `.comp` (hlavicky vysvetli layout + merania) → registrovat v
`create_pipelines` → dispatch v emitente → `build.bat` → T2 selftest_full_tensor
→ paired bench (env on/off).
**Novy server endpoint:** funkcia do `routes_*.cpp` (signature `(App&, req, res)`)
→ registrovat v `serve()` → prid probe do `regression_probes.py`.
**Novy modul:** nova hlava suboru zodpovednosti, <=600 riadkov, deklarovany v §2.2,
test aspon jedna tier navyse.

---

## 7. Env prepinate (dokumentovane, A/B len)

`AULTRAI_MOE_NO_BATCH` fallback na legacy prefill • `AULTRAI_DECODE_SEQ` legacy
decode graf • `AULTRAI_ATTN_OLD` starý attn_prefill (fa2 default ON) •
`AULTRAI_DN_Q8` experiment O3: down experti uložení Q8_0 + grouped q8 kernel
(dnes 1369 ms = 48 % pp512 cez q6k; default OFF, A/B čaká na GPU okno) •
`AULTRAI_MOE_NO_M8` coopmat GU namiesto dp4a • `AULTRAI_MOE_DN_M8`
dp4a down (merane 2026-10-31: bez zisku, drzi sa OFF) • `AULTRAI_NO_CM` /
`AULTRAI_NO_MOE_CM` int8 cesty • `AULTRAI_MOE_NO_GROUP(_DN)` • `AULTRAI_SKIP_{MOE,
SSM,ATTN,QUANT}` timing bisekcii • `AULTRAI_MAXL` pocet vrstiev • `AULTRAI_PHASES`
casovanie prefill fazy • `AULTRAI_PROFILE_DEC` profil decode grafu •
`AULTRAI_DUMP_{EACH,ROWS}` / `AULTRAI_X_TRACE` / `AULTRAI_DBG_*` diagnostika.

---

## 8. Build a release

- `build.bat` → aultrai.exe (compile vsetkych .comp + embed; spusti PRVY pri zmene
  kernelov) • `build_dbg.bat` → aultrai_dbg.exe (len src\*.cpp+model+server+vk,
  pouziva uz embednute shadery).
- Server: `--serve --port 1234 --ctx 32768 --model models\...Distill.Q4_K_M.gguf`;
  UI: `python -m http.server 5173` v `web/`.
- Release gate: T0-T3 zelene + `docs/PERF_VS_LLAMA.md` doplnene + kazdy modul ma
  svoj test.

## 9. Vykon — otvorene (k 2026-10-31)

- MoE je ~68% prefill casu; pri 277 toknoch cely chunk 1.5s, kernel-sum ~0.1s
  → 94% casu je medzidispatchova rezerva (driver/clock; bariery nepomahaju
  — A/B merane). Update: pri naplneni chunku (512/512 toknov) ide cely chunk
  ~6x pomalsie na token ako pri 277 — davka rastie s vyuzitim M riadkov,
  cez 1ms na dispatch; skusobne merania: ck512@277tok=1.55s, ck512@512tok=3.14s.
- `--bw-bench`: DRAM 74-104 GB/s; decode gemv tahti ~43 GB/s → MoE ma 2.5x headroom.
- 2026-10-31 fa2: izolácia na 0.6B ukázala attention = 96 % prefill pri 4k; nový
  attn_prefill2 (default ON) dvhol pp4032 144→416 t/s a Distill pp2048 +20 %.
  Diera vs llama ostáva 2,6-5x → coopmat FA dlaždice je další krok (nie skalar).
- dalsie kroky (v poradi): (1) riesit medzidispatchovu medzeru (persistentne jadro
  / fuziu elementwise, mensie dispec-gridy), (2) MoE GU/dn tile-tuning,
  (3) fused rmsnorm+quant, swiglu+quant, (4) ssm scan parity + ck1024,
  (5) KV keepalive e2e.
- **Referencny sucboj (povinna soucast T3):** `llama-cpp-turboquant`
  (feature/turboquant-kv-cache, naklonovane v `C:\tq-bench`) — stavit Vulkan
  backend, merat pp512/tg proti nam i proti hladkemu llama.cpp; ich KV kvantizacia
  (menej KV dat pri dlhom kontexte) je kandidat na nase functionalitu po MVP.
  Vysledky patria do `docs/PERF_VS_LLAMA.md` s datumom.

## 10. Historie rozhodnuti (strucne)

- 2026-10-31: T-071 uzavrene OTOCENE — viniaci bol legacy seq MoE, batch je
  spravne; decode presiel na batch graf (M=1). Refaktor: model.cpp 5630→218 riadkov,
  split na moduly (viz 2.2), 600 pravidlo + check_sizes.
- 2026-10-30: 256→512 row caps (stale riadky >256 toknov), template special-token
  oprava (fix_think), tojson_hf tools blok, repeat_penalty default 1.0.
