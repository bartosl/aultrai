# aultrai — architektúra (as-is → to-be)

Autor: revízia 2026-10-28. Cieľ dokumentu: **popísať, ako je kód postavený dnes**
(návrhové vzory, väzby, slabé miesta s dôkazmi), a **navrhnúť architektúru, ktorá
je jednoducho rozšíriteľná a zároveň maximálne výkonná**.

Dokument nepopisuje modely (Llama/Qwen/MoE), ale **náš kód**: ako sa načítavajú
váhy, ako sa skladajú jadrá, ako sa zapisujú grafy a kde sa to láme.

Súvisiace dokumenty:

| dokument | obsah |
|---|---|
| `docs/KERNEL_ABI.md` | kontrakt C++ ↔ GLSL: push-konštanty, bindingy, formáty |
| `docs/ADD_QUANT_FORMAT.md` | playbook „pridaj nový kvantizačný formát" |
| `docs/ADD_ARCH.md` | playbook „pridaj novú architektúru modelu" |
| `TODO.md` | stav, merania, otvorené chyby, mŕtve cesty |
| `README.md` | denník meraní (hardware, baseline llama.cpp) |

---

## 1. Prehľad a čísla

Engine je **Vulkan compute** inference engine v C++20. Nemá závislosti okrem
Vulkan SDK; GGUF parser, tokenizér, HTTP server aj web UI sú vlastné.

| vlastnosť | hodnota (merané 2026-10-27/28) |
|---|---|
| zdrojový kód | `src/` ~7 800 riadkov C++ + 70 GLSL shaderov |
| podporované kvantizácie | 13 natívnych formátov (IQ1..IQ4, Q2_K..Q6_K) |
| modely | dense (qwen3, qwen35/SSM) + MoE (qwen3moe), MTP |
| decode (30B-A3B MoE, Q4_K_M) | **27,0 t/s** (llama.cpp 35,25) |
| prefill (pp512) | **92–96 t/s** (llama.cpp 499) |
| dense 8B Q4_K_M | 12,4 t/s decode, 24 t/s prefill |
| efektívna priepustnosť decode | **52 GB/s** (llama.cpp ~66 GB/s) |
| dispatchov na token | **~1008** (21 na vrstvu × 48) |
| réžia na dispatch | ~5,8 µs (merané z rozdielu 1-slot vs 8-slot MoE) |

Zásadné číslo pre každé rozhodnutie: **sme bandwidth-bound**. `t/s ≈ (GB/s) /
(GB na token)`. Preto každý architektonický krok musí buď znížiť bajty, alebo
zvýšiť priepustnosť jadier — nič iné nemá zmysel riešiť.

---

## 2. Vrstvy a závislosti (as-is)

```
┌─────────────────────────────────────────────────────────────────────┐
│ app        src/main.cpp (CLI)          src/server.cpp (HTTP + SSE)  │
├─────────────────────────────────────────────────────────────────────┤
│ model      Engine (src/model.cpp, 3671 r., 38 metód)                │
│            load() → load_config() → alloc_buffers() → repack_weights│
│            → create_pipelines() → build_graph()/build_prefill_graph()│
├─────────────────────────────────────────────────────────────────────┤
│ graph      build_graph (347 r.) · build_prefill_graph (400 r.)      │
│            build_mtp_graph · build_spec_graph                       │
│            (ručne zapisované VkCommandBuffery, jedna nahrávka)       │
├─────────────────────────────────────────────────────────────────────┤
│ kernel     70 GLSL shaderov → glslang → .spv → tools/embed_spv.py   │
│            → shaders_spv.h → VkCtx::make_pipeline(name)             │
├─────────────────────────────────────────────────────────────────────┤
│ gpu        VkCtx (src/vk/vk_ctx.cpp, 399 r.): 1 device, 2 queue,     │
│            1 descriptor set s 32 bindingmi, 2 GiB chunking váh      │
├─────────────────────────────────────────────────────────────────────┤
│ util       gguf.cpp (parser) · tokenizer.cpp · common.h (log/fail)  │
└─────────────────────────────────────────────────────────────────────┘
```

**Závislosti tečú jedným smerom** (app → model → graph → kernel → gpu), ale
hranice presakujú: `Engine` priamo volá `vkCmdBindPipeline/vkCmdDispatch`, pozná
push-konštanty jednotlivých jadier a pozná offset každého tenzora. `Engine` je
teda **jeden veľký objekt, ktorý drží celý systém** (God Object), aj keď vnútorne
je rozdelený na zrozumiteľné fázy.

### 2.1 Životný cyklus

```
GGUF ──parse──> gguf.tensors[name] = {type, ne[], offset}
     ──load───> Cfg (metadata, defaulty + `gi()/gd()` lambdas)
     ──alloc──> act_off_ (ručný arena layout, 321 použití), váhový blob
     ──repack─> jeden SoA blob: [q bytes][f16 scales][f32 weights]
     ──pipes──> 68 VkPipeline (meno → SPIR-V z embedded poľa)
     ──graph──> 1× VkCommandBuffer pre decode, 2× pre prefill (head/no-head)
     ──run────> submit + wait na fence, 1× na token
```

Váhy sa **nikdy neprepočítavajú**: repack je len 16 B zarovnanie a preusporiadanie
bajtov v bloku (dôkaz: `--selftest` po riadkoch, `worst rel 0.00e+00` pre
nemodifikované formáty).

---

## 3. Katalóg návrhových vzorov (as-is)

Každý vzor: **čo to je → kde to je → verdikt** (PONEHAŤ / ZFORMALIZOVAŤ / NAHRADIŤ).

### 3.1 Recorder / staticky plánovaný command buffer (PONEHAŤ)

Graf sa **nahrá raz** pri načítaní (`build_graph`), potom sa na každý token len submitne.
Vulkan command buffer je doslova *Command* pattern: operácie sú zaznamenané ako
dáta, vykonanie je oddelené.

* Prečo je to správne: nula CPU réžie na token (namerané `cpu 0.5 ms` z 37 ms),
  žiadne alokácie počas behu, deterministické poradie.
* Cena: parametre, ktoré sa menia za behu (`pos`, `rows`), musia ísť cez buffery
  (`dyn`) alebo sa musí graf prebudovať. To je *vedomý kompromis*.

### 3.2 Data-oriented layout váh: SoA blob + blokové formáty (PONEHAŤ)

Všetky váhy sú v **jednom súvislom priestore** rozdelenom na tri homogénne časti:

```
wq blob   [kvantované bajty, 16 B zarovnané bloky][2 GiB chunky]
ws blob   [f16 škály, 1 na 32 alebo 256 hodnôt]
wf blob   [f32: rmsnorm, q/k norm, invfreq, SSM parametre]
```

Jadrá čítajú `uvec4` a robia `dotPacked4x8` (DP4A) — 4× int8 súčin na inštrukciu.

* Toto je najsilnejšia časť návrhu: minimálne bajty, žiadne pointer chasing,
  priateľské k DRAM.
* Slabina: **formát bloku je znalosť rozliata na 3 miesta** (`native_row_bytes`,
  `native_fmt_of`, `fmt_row_uvec`) + repack + jadro. Viď §4.1.

### 3.3 Strategy cez `fmt` kód (NAHRADIŤ tabuľkou)

`Engine::gemv_pipe(uint8_t fmt)` je `switch` s 12 vetvami, `gemm_pipe` to isté.
Formát je číselný kód, ktorý sa používa ako index do pipeline a súčasne ako
„druh jadra".

* Funguje, ale je to **rozptýlená stratégia**: pridanie formátu znamená upraviť
  13 miest (viď `ADD_QUANT_FORMAT.md`).
* Cieľ: `struct QuantFormat { ggml_type, block, bytes, fmt, repack_fn, needs_scale_array }`
  + `constexpr` tabuľka. `switch` zmizne, pipeline sa vyberie `fmt`.

### 3.4 Adapter / normalizér pri načítaní: „repack" (ZFORMALIZOVAŤ)

Cudzí GGUF layout (bloky 50–210 B, rôzne poradie) sa **adaptuje** na interný
16 B zarovnaný layout. Je to Adapter pattern v čistom vydaní — a je to dôvod,
prečo jadrá nemajú `switch` na formát.

* Slabina: `repack_weights` má **439 riadkov** a je to reťaz `if (type == 21) …
  else if (type == 23) …`. Cieľ: tabuľka `RepackSpec { src_bytes, dst_bytes,
  records[], field_offsets[] }` — dáta, nie kód.

### 3.5 Arena alokácia aktivácií (ZFORMALIZOVAŤ)

Jedna `act` buffer, do ktorej sa „rezy" adresujú ručne: `act_off_.XB = act_off_.X
+ M*E; …` (**321 použití** `act_off_` v model.cpp).

* Myšlienka správna (1 binding, lokálna pamäť, žiadne alokácie).
* Realizácia je **ručná aritmetika bez kontroly**: počas vývoja MoE som mal
  poddimenzovanú oblasť `MOE_LOG` (512 floatov namiesto `M*128`) a routing
  prepisoval susednú oblasť. Cieľ: `Arena::alloc(name, bytes, align)` + assert
  pri prekročení + `arena.dump()` pre `--dump-layout`.

### 3.6 Globálna „poštová schránka" `dyn` (NAHRADIŤ)

Malý host-visible buffer, ktorý nesie runtime parametre ako **magické indexy**:

```
dyn[0]  pozícia v KV cache        dyn[3]  posledný riadok chunku
dyn[1]  n_kv po chunku            dyn[4]  počet platných riadkov
dyn[8]  argmax tokenu             dyn[16..]  routovanie MoE (indexy/váhy)
```

* Toto je *global mutable state* s implicitným kontraktom. Dôsledok: pri MoE
  som musel buffer zväčšiť z 64 B na 8 KiB a aj tak vznikol bug (routing písal
  mimo). **2026-10-28:** decode aj prefill už používajú *jeden* interleaved
  layout (`dyn[16 + 2*slot]` = expert, `+1` = váha), takže zmena `k` (top-k)
  nerozbije druhú cestu. Stále to ale nie je typované — cieľ:
  **typované buffery podľa roly**, nie jeden „mailbox":

```cpp
struct RunState { uint32_t pos, n_kv, rows, last_row; };  // jeden struct vec
GpuBuffer moe_slots;   // M*8×{idx,w}
GpuBuffer argmax;      // 1×u32
```

### 3.7 Push-constant ABI (NAHRADIŤ)

Každé jadro dostáva 32 B push-konštánt ako `uint u[8]`. **Význam polí sa medzi
jadrami líši** — v rodine GEMV existuje 5 rôznych layoutov (viď
`KERNEL_ABI.md`). Je to implicitný kontrakt, ktorý kompilátor neoverí.

* Dôkaz ceny: bug #1 v `TODO.md §5.3` — `gemv_q4k_moe` mal iné poradie
  (`cols` na indexe 2) než host posielal (index 1) → model generoval
  „ouisouis…". Odhalilo sa to až po 3 hodinách.
* Cieľ: **jeden `struct` na triedu kernelov** + `static_assert(sizeof(...) == 32)`
  + generovaný `constexpr` prekladač na strane GLSL.

### 3.8 Bitové flagy v PC (NAHRADIŤ explicitnými poľami)

`pc.accumulate` v MoE jadrách je dnes bitová maska:

```
bit0 accumulate   bit1 per-slot activation slice   bit2 per-slot output
bit3 routing weight   (neskôr) bit4 slot z grid.y, bit5 jeden slot
```

* Je to **Control Coupling**: volanie `moe_gemv(..., 11u, ...)` nehovorí nič.
  Bug #3 a #4 (gate/up sčítané do jedného vektora; routing váha na nelineárnom
  silu) vznikli presne z tohto.
* Cieľ: pomenované `enum class MoeMode { Accumulate, PerSlotOut, Weighted, … }`
  alebo samostatné jadrá (gate/up vs down), nie 6 bitov v jednom inte.

### 3.9 „Všetko pripojené" descriptor set (NAHRADIŤ)

`bind_all()` naviaže **32 bindingov** v pevnom poradí; shadery majú
`layout(binding = N)` napevno. Nepoužité sloty sa plnia `dyn_`.

* Výhoda: žiadne rebindovanie počas behu.
* Cena: poradie je implicitný kontrakt C++ ↔ 70 shaderov; váhový blob potrebuje
  15 bindingov (chunky) a v **28 z 70 shaderov** je preto 15-cestný `if` reťazec
  na každom načítaní (`wq_load`).
* Cieľ: **buffer device address** (GPU to podporuje, `bufferDeviceAddress = true`)
  → 1× `uint64` adresa namiesto 15 vetiev; alebo descriptor array s
  `nonuniformEXT` indexom. Viď §6.2.

### 3.10 Feature flags cez `getenv` (ZFORMALIZOVAŤ)

15× `getenv("AULTRAI_…")` v kóde: `AULTRAI_VERIFY_TENSOR`, `AULTRAI_DUMP_DEEP`,
`AULTRAI_MOE_ONE`, `AULTRAI_MOE_RAW`, `AULTRAI_NO_SWIGLU`, …

* Ako *debug* vypínače sú praktické (nezasahujú do API).
* Ako *test harness* sú krehké: nie sú objaviteľné (`--help` ich neukáže),
  nemajú exit kódy, nedajú sa spustiť v CI a menia sa podľa nálady.
* Cieľ: `struct DebugOptions` naparsovaný raz + `aultrai --selftest-all`
  s návratovým kódom (viď §5.5).

### 3.11 Diferenciálne testovanie voči llama.cpp (PONEHAŤ, povýšiť na prvú triedu)

Toto je najcennejší inžiniersky majetok projektu:

1. `ggml_get_type_traits(type)->to_float` z llama.cpp DLL = **nezávislý
   dequant**, voči ktorému overujeme každý riadok tenzora (`--selftest`).
2. GGUF súbor = referencia pre celý graf (`bench/bs4/moe_check.py` počíta
   routing, gate/up, down, reziduál z pôvodných váh).
3. `--test-prefill` = dve nezávislé cesty (batched vs token-by-token), musí
   vyjsť **rel 0.0**.
4. `--cmp-acts` = porovnanie aktivácií po vrstvách.

* Slabina: všetko je „na zavolanie", nie sú to testy s exit kódom; verifier
  medzičasom **triviálne prechádzal** (nulová aktivácia → referencia 0). To je
  bug #8.
* Cieľ: `tests/` + `aultrai --selftest-all` + golden logity (hash prvých 8
  top-1 tokenov pre fixný prompt a `--temp 0`).

### 3.12 Vetvenie podľa architektúry (NAHRADIŤ capabilities)

Dnes: `if (q35)` 22×, `cfg.n_expert` 48×, `L.is_ssm` 8× — rozptýlené v loaderi,
repacku aj v oboch grafoch.

* Je to *Type Code* pattern: správanie sa vetví podľa číselného/boolean znaku
  na desiatkach miest. Každá nová architektúra (Gemma, DeepSeek, …) pridá ďalší
  znak a ďalšie vetvy.
* Cieľ: `Capabilities` + `ModelArch` s hookmi (§5.3).

### 3.13 Duplikácia jadier (NAHRADIŤ generovaním v builde)

70 shaderov = 20× `gemv_*`, 23× `gemm_*`, 27 ostatných. `gemv_q4k`,
`gemv_q4k_moe`, `gemv_q4k_moe_b` sú tri takmer identické kópie (~150 r. každá).

* Dnes sa varianty „generujú" **Python skriptom mimo buildu** (ad-hoc, v histórii
  ich bolo viacero), takže zdroj pravdy nie je v repozitári deklarovaný.
* Dôkaz ceny: bug #5 — chýbajúci bounds-check bol len v jednej kópii (`gemv_q8_0`),
  MoE variant s `cols=768` preto čítal susedného experta.
* Cieľ: `kernels/gemv.comp` + `kernels/formats/q4k.inc`, varianty cez
  `#define` a manifest, ktorý build generuje (§5.2).

### 3.14 Profiler ako súčasť graf-builderu (ZFORMALIZOVAŤ)

`dispatch_l` zapisuje timestampy do query poolu a zbiera labely; `--profile`
vypíše časy. Je to užitočné, ale je to premiešané s produkčným kódom grafu
a čísla sú **absolútne nepresné** (súčet 52 ms > wall 37 ms, lebo každý dispatch
nesie fixnú réžiu merania).

* Cieľ: obal `ProfileScope` + samostatný `--prof-kernels` režim, ktorý meria
  **po jadrách s opakovaním** (N× ten istý dispatch), aby čísla sedeli.

### 3.15 Zhrnutie vzorov

| # | vzor | kde | verdikt |
|---|---|---|---|
| 3.1 | Recorder / recorded command buffer | `build_graph*` | ponechať |
| 3.2 | Data-oriented SoA blob | `repack_weights`, jadrá | ponechať |
| 3.3 | Strategy cez `fmt` | `gemv_pipe/gemm_pipe` | nahradiť tabuľkou |
| 3.4 | Adapter (repack) | `append_q8`, `repack_weights` | zformalizovať |
| 3.5 | Arena | `act_off_` | zformalizovať |
| 3.6 | Globálna schránka | `dyn` | nahradiť typovaným stavom |
| 3.7 | Push-constant ABI | všetky jadrá | nahradiť 1 structom |
| 3.8 | Bitové flagy | MoE jadrá | nahradiť enumom |
| 3.9 | God descriptor set | `bind_all` (32) | nahradiť BDA/indexingom |
| 3.10 | Feature flags `getenv` | 15 miest | zformalizovať do testov |
| 3.11 | Diferenciálne testy | `--selftest*`, `moe_check.py` | ponechať, povýšiť |
| 3.12 | Type code branching | `q35`/`n_expert`/`is_ssm` | nahradiť capabilities |
| 3.13 | Duplikácia jadier | 70 shaderov | generovať z manifestu |
| 3.14 | Profiler v grafe | `dispatch_l` | oddeliť |

---

## 4. Anti-vzory a čo reálne spôsobili

Toto je najdôležitejšia tabuľka dokumentu: každý riadok je **trieda chýb**,
ktorú cieľová architektúra robí nemožnou (alebo aspoň odhalí pri kompilácii).

| anti-vzor | konkrétny incident (2026-10-27) | čo ho umožnilo |
|---|---|---|
| implicitný ABI (poradie PC polí) | model generoval „ouisouis…", 3 h debugovania | `uint u[8]` bez typov, 5 layoutov v jednej rodine |
| globálna schránka s magickými indexmi | routing sa nezapísal (dyn mal 64 B) | `dyn[16..31]` bez kontroly rozsahu |
| boolean flagy namiesto pomenovaných módov | gate/up sčítané do 1 vektora; routing váha na silu | `flags=4`, `flags=11` |
| kopírovanie jadier | Q8_0 GEMV bez bounds-checku čítal susedného experta | 3 kópie toho istého cyklu |
| znalosť layoutu v shaderi duplikovaná | Q6_K `sbyte()` z Q4_K nevedel o 16 B scale poli | helper skopírovaný bez kontextu |
| test s nulovými dátami | verifier „prechádzal" aj zlý kernel | žiadny invariant „referencia ≠ 0" |
| jednotky bez typov (`/16` vs `/32`) | `asum` index dvojito počítaný, prefill tokeny ≥1 zlé | `uint` bez jednotky |
| dve cesty (decode × prefill) písané zvlášť | chýbajúci Q6_K scale offset len v prefill hlavičke | 750 r. duplicitného wiringu |
| dispatch order ako „detail" | prefill 53 t/s namiesto 92 t/s | grid mapping bez dokumentácie |
| jedno-vláknové jadro | `moe_route` 0,42 ms/vrstva = 20 ms/token | žiadny perf gate na nové jadro |

**Pravidlo do budúcna:** ak sa nejaká chyba nedá odhaliť testom, ktorý beží
v `--selftest-all`, dokumentácia ani review ju nezachytia.

---

## 5. Cieľová architektúra (to-be)

Cieľ: **rozšíriteľnosť bez straty výkonu**. Tri konkrétne metriky úspechu:

1. **Pridať kvantizačný formát** = 3 miesta (tabuľka + 1 `.inc` + 1 test),
   dnes 13.
2. **Pridať architektúru modelu** = 1 nový súbor (`arch_<name>.cpp`) + registrácia,
   dnes ~20 vetiev v 4 funkciách.
3. **Pridať kernel** = 1 šablóna + 1 manifest entry, dnes ručná kópia + 6 miest.

A zároveň: žiadna zmena nesmie zhodiť priepustnosť — každá fáza má **perf gate**
(§7).

### 5.1 Vrstvy (to-be)

```
┌──────────────────────────────────────────────────────────────────────┐
│ app        cli/            server/            (bez znalosti Vulkanu) │
├──────────────────────────────────────────────────────────────────────┤
│ runtime    Session: tokenizer · sampler · KV state · scheduler       │
│            (jediné miesto, kde sa mení stav medzi tokenmi)           │
├──────────────────────────────────────────────────────────────────────┤
│ model      arch/qwen3.cpp · arch/qwen35.cpp · arch/qwen3moe.cpp      │
│            Capabilities + TensorManifest + build_layer(Graph&, ...)  │
├──────────────────────────────────────────────────────────────────────┤
│ graph      Graph IR (Node = kernel + resources + params + grid)      │
│            Planner: arena layout · bariéry · fúzia · profily        │
├──────────────────────────────────────────────────────────────────────┤
│ kernel     KernelRegistry (manifest → SPIR-V)                        │
│            FormatRegistry (ggml_type → QuantFormat)                  │
├──────────────────────────────────────────────────────────────────────┤
│ gpu        VkCtx: device · queues · Arena · descriptors/BDA          │
└──────────────────────────────────────────────────────────────────────┘
```

Kľúčové pravidlo: **`model` a `graph` nesmú poznať Vulkan** (žiadne `VkPipeline`,
`vkCmd*`, bindingy). `kernel` nesmie poznať model (žiadne `n_expert`, `q35`).

### 5.2 Kernel layer: 1 ABI, 1 šablóna, 1 manifest

**(a) Jeden ABI struct na triedu kernelov.** Namiesto 5 layoutov v rodine GEMV:

```cpp
// kernel_abi.h  — zdieľané C++ aj (generovaným) GLSL headerom
struct alignas(16) MatVec {
    uint64_t w_addr;    // BDA adresa váh (chunking rieši alokátor, nie shader)
    uint32_t cols;      // K
    uint32_t rows;      // N
    uint32_t out;       // offset vo float jednotkách
    uint32_t wscale;    // offset f16 škál (0 = škály sú v bloku)
    uint32_t aq;        // offset aktivácie (int8)
    uint32_t asc;       // offset škál aktivácie (f16)
    uint32_t mode;      // enum MatVecMode, nie bitové flagy
    uint32_t aux;       // expert index / per-expert stride (doplnené podľa módu)
};
static_assert(sizeof(MatVec) == 40 || sizeof(MatVec) == 48);
```

GLSL strana sa **generuje** z toho istého súboru (`tools/gen_abi.py` →
`kernel_abi.glsl`), takže poradie polí nemôže „ujsť".

**(b) Formát = dáta, nie kód.**

```cpp
struct QuantFormat {
    uint32_t ggml_type;        // 14 = Q6_K
    const char* name;
    uint16_t block_elems;      // 256
    uint16_t stored_bytes;     // 208 (po repacku)
    FmtId    fmt;              // id kernel rodiny
    bool     scale_outside;    // Q6_K: f16 d v scale array
    RepackFn repack;           // dáta: zoznam kopírovaní (src_off, dst_off, len)
    const RepackOp* ops; uint16_t nops;
};
inline constexpr QuantFormat kFormats[] = { … };
const QuantFormat* format_of(uint32_t ggml_type);  // O(1) tabuľka
```

Repack potom nie je 439-riadkový `if/else`, ale **tabuľka kopírovaní** (dáta),
ktorú vykoná jeden 30-riadkový cyklus. Pridanie formátu = 1 riadok v tabuľke
+ `formats/<name>.inc` s jadrovými makrami.

**(c) Šablóny jadier + manifest.**

```
kernels/gemv.comp            # parameterizované: FORMAT, MOE, BATCH, OUT_T
kernels/gemv_block.inc       # spoločný cyklus (načítaj blok → dot → akumuluj)
kernels/formats/q4k.inc      # FORMAT_LOAD, FORMAT_DOT, FORMAT_BYTES
kernels/gemm.comp            # to isté pre M>1 (s cooperative matrix neskôr)
kernels/manifest.toml        # varianty: name, template, defines, ABI, grid
```

`tools/gen_shaders.py` (rozšírenie existujúceho `embed_spv.py`) pre každý
variant vyrobí `.spv`, ABI check a `shaders_spv.h`. Build tak má **jediný zdroj
pravdy** a generovanie je v build-graphu, nie v histórii shell skriptov.

**(d) Váhy bez 15-cestného reťazca.** Zapnúť `bufferDeviceAddress` (GPU ho
podporuje) a v jadrách čítať `buffer_reference`:

```glsl
#extension GL_EXT_buffer_reference2 : require
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Wq { uvec4 v[]; };
Wq wq = Wq(pc.w_addr);
uvec4 a = wq.v[off];          // 1 adresa namiesto 15 porovnaní
```

Prínos: menej inštrukcií v najhorúcejšej slučke (**28 z 70** shaderov má dnes
tento reťazec), menej bindingov, jednoduchší ABI. Chunkovanie zostane len
v alokátore (2 GiB limity) a v prekladači adries na hosti.

### 5.3 Model layer: capabilities + hooky

**Stav 2026-10-28: prvá polovica je implementovaná.** `src/model.cpp` má
`struct ArchDesc` + `kArchs[]` (qwen3, qwen35, qwen3moe, qwen3next) a
`Engine::caps_` (`hybrid`, `moe`, `shared_expert`). Vetvenie `arch_ == "qwen35"`
(22×) bolo nahradené `caps_.hybrid`, metadáta sa parsujú podľa capability
(`if (caps_.moe)`, `if (caps_.hybrid)`) a nová architektúra = **jeden riadok
v tabuľke**. Zostáva druhá polovica — hooky na telo vrstvy (`build_layer`),
ktoré odstránia `cfg.n_expert` vetvy z grafu (48×).

Cieľový tvar:

```cpp
struct Capabilities {
    bool moe = false, ssm = false, qkv_fused = false, per_head_norm = false,
         partial_rope = false, mtp = false, tied_embedding = false;
    int  n_expert = 0, n_expert_used = 0, n_ff_exp = 0;
};

class ModelArch {
public:
    virtual ~ModelArch() = default;
    virtual const char* name() const = 0;
    virtual Capabilities caps(const GGUF&) const = 0;
    virtual ModelConfig  config(const GGUF&) const = 0;

    // logické mená tenzorov → GGUF mená (rieši "attn_q vs attn_qkv" raz)
    virtual TensorManifest manifest(const ModelConfig&) const = 0;

    // JEDNA cesta pre decode aj prefill: BatchShape rozhoduje o jadrách
    virtual void build_layer(Graph& g, const Layer& L, const BatchShape& s) = 0;
    virtual void build_head(Graph& g, bool with_head) = 0;
};
REGISTER_ARCH(Qwen3MoE, "qwen3moe");
```

`BatchShape { int rows; bool prefill; }` je dôvod, prečo zmizne duplicita
`build_graph` × `build_prefill_graph` (750 r.). Rozdiel „decode vs prefill" sa
prejaví len vo výbere jadra (`gemv` vs `gemm`) a veľkosti grida — v jednom
`switch` na jednom mieste, nie v dvoch nezávislých zápisoch.

**Tým sa štrukturálne vyrieši aj otvorená chyba §5.1 v TODO** (prefill/decode
divergencia na 27B): dve cesty prestanú existovať.

### 5.4 Graph IR: jediné miesto, kde sa rozhoduje o bariérach a fúzii

```cpp
enum class Access { Read, Write, ReadWrite };

struct ResourceRef { BufId buf; uint64_t off; uint64_t bytes; Access acc; };

struct Node {
    KernelId kernel;
    Params   params;                  // typovaný union podľa triedy kernelu
    Grid     grid;                    // static | dynamic(from RunState field)
    SmallVec<ResourceRef, 4> res;      // co cita/pise
};

class Graph {
public:
    NodeId add(KernelId, Params, Grid, std::initializer_list<ResourceRef>);
    void   finalize();                 // arena layout + dependency analysis
    void   record(VkCommandBuffer);    // bariéry z analýzy, prípadná fúzia
    int    dispatch_count() const;
};
```

Čo to prinesie konkrétne:

* **Bariéry z dát** — dnes je bariéra po *každom* dispoči (1008/token). Graph
  vie, že `q`/`k`/`v` gemvy čítajú ten istý `aq` a píšu disjunktné rezy →
  1 bariéra namiesto 3. To je presne tých ~192 bariér/vrstvu, ktoré dnes
  platíme.
* **Fúzia nezávislých jadier** — `gate`+`up`+`swiglu` je možné zložiť do jedného
  jadra (rovnaký vstup, dva výstupy, elementwise kombinácia).
* **Dispatch count ako metrika** — `graph.dispatch_count()` sa dá strážiť
  v testoch („decode nesmie prekročiť N dispočov").
* **Automatické debug dumpy** — `AULTRAI_DUMP_DEEP` prestane byť ručne vkladaný
  `copyf` do grafu; stane sa `g.add_dump(region)`.

### 5.5 Runtime state: typovane, nie cez magické indexy

```cpp
struct RunState {           // jedna malá GPU-visible štruktúra, žiadne indexy
    uint32_t pos, n_kv, rows, last_row;
};
static_assert(sizeof(RunState) == 16);
```

Routovanie MoE dostane vlastný buffer `MoeSlots { uint32_t idx, wbits; }` s
veľkosťou `M*k` a **assertom** pri alokácii. `argmax` vlastný buffer. `dyn`
zmizne.

### 5.6 Test harness ako prvotriedny cieľ

```bat
aultrai.exe --selftest-all                    :: exit 0/1
  1. formáty: každý podporovaný typ, každý riadok, deterministická aktivácia
  2. grafy: --test-prefill pre každý model v tests/models.txt (rel == 0)
  3. golden: prvých 8 top-1 tokenov pre 3 fixné prompty (--temp 0)
  4. perf: decode t/s a prefill t/s v rozsahu ±3 % od baseline v tests/perf.txt
```

Toto je jediná obrana proti regresiám pri refaktore; dnes existujú všetky
komponenty, len nie sú zabalené.

---

## 6. Výkon: kde presne sme a čo to zmení

### 6.1 Meraný rozpočet (30B-A3B MoE, decode)

| položka | bajty/token | čas (ms) | efektívne GB/s |
|---|---:|---:|---:|
| gate+up (Q4_K, 8 expertov) | 604 MB | ~17,8 | 34 |
| down (Q6_K, 8 expertov) | 490 MB | ~13,8 | 36 |
| qkv + wo (Q4_K/Q8_0) | 267 MB | ~7,2 | 37 |
| lm_head (Q6_K) | 233 MB | ~4,0 | 58 |
| router + normy + attention + réžia | ~50 MB | ~6,0 | — |
| **spolu** | **1,90 GB** | **36,3** | **52** |

llama.cpp to isté zvládne za 28,4 ms = **66 GB/s**. Náš GEMV strop (dense 27B,
merané) je 53–59 GB/s → **zvyšok je v jadrách, nie v MoE logike**.

Overený „strop" pri odstránení bariér: `--nobarrier` dá 19,4 ms/token (dáta sú
nesprávne, ide len o meranie). To znamená, že **až ~17 ms/token je latencia
serializácie**, ktorú čiastočne vieme prekryť.

### 6.2 Páky v poradí podľa pomeru prínos/riziko

| # | páka | predpokladaný prínos | ako overiť | stav |
|---|---|---|---|---|
| P1 | **buffer device address** namiesto 15-cestného reťazca (28 shaderov) | +5–15 % na GEMV (hypotéza; menej inštrukcií v hot-loop) | `--bench-gemv` pred/po na 8B | nenamerané |
| P2 | **plánovač bariér** + fúzia nezávislých dispočov | ~4 bariéry/vrstvu × 48 × 5,8 µs ≈ **1,1 ms** (3 %) | dispatch count + decode t/s | návrh |
| P3 | **expert-grouped MoE prefill** (gather + GEMM) | prefill **92 → 300–450 t/s** | `--test-prefill` + `--bench-prefill` | návrh v TODO §4.5 |
| P4 | **cooperative matrix GEMM** (GPU to podporuje) | prefill ďalších +30–80 % | `--bench-prefill` | nenamerané |
| P5 | **2–4 warpy na riadok** v GEMV (viac MLP) | +5–10 % decode (hypotéza) | `--bench-gemv` | mŕtva cesta bola unroll ×2 (spomalil) — merať inak |
| P6 | **menej dispatchov** (swiglu+quantize, rmsnorm+quantize) | ~0,5 ms/token | dispatch count | ľahké |

**Cieľová rovnica:** pri 1,90 GB/token a 66 GB/s = 28,8 ms → **34,7 t/s**, čo je
presne llama.cpp. Inými slovami: *parita nevyžaduje nový algoritmus, vyžaduje
~27 % lepšiu priepustnosť jadier* — a to je presne P1+P2+P5.

### 6.3 Čo NEMÁ zmysel (zmerané, neopakovať)

Viď `TODO.md §7`: kompresia kvantovaných váh (1,0005×), prerezanie núl,
bitplane INT4, slot tiling cez `grid.y` v decode (spomalil), batch grid
`(x=row, y=token)` v prefilli (2× pomalší než `(x=token, y=row)`).

---

## 7. Migračný plán (strangler fig)

Každá fáza: **stará cesta zostáva funkčná** (compile-time switch alebo
`AULTRAI_…`), dokým nová neprejde gate. Žiadna fáza nemení správanie.

| fáza | čo | rozsah | gate (musí prejsť) |
|---|---|---|---|
| **F0** | dokumentácia + `--selftest-all` + baseline | 1–2 dni | testy existujú a sú zelené, baseline v `tests/perf.txt` |
| **F1** | `QuantFormat` tabuľka + `MatVec` ABI + generovaný ABI header | 2–3 dni | `--selftest-all` zelené, decode ±1 %, `--test-prefill` rel 0 |
| **F2** | buffer device address pre váhy, chunk chain preč | 1–2 dni | selftest + **meraný** zisk v `--bench-gemv` |
| **F3** | Graph IR + arena + `RunState`; jeden builder pre decode/prefill | 3–5 dni | `--test-prefill` rel 0 **aj pre 27B** (dnes 2,6e-01), dispatch count ↓ |
| **F4** | `ModelArch` + capabilities, zmazať `q35`/`n_expert` vetvy | 3–5 dni | selftest + golden logity pre 4 modely |
| **F5** | kernel šablóny + manifest; cooperative matrix; expert-grouped prefill | 3–5 dni | prefill ≥ 300 t/s, decode bez regresie |
| **F6** | ladenie (P2/P5/P6), per-kernel benchmark | priebežne | decode ≥ 30 t/s |

Poradie je zámerné: F1/F2 znižujú riziko aj cenu všetkého ďalšieho (jednotný
ABI a adresovanie), F3 odstraňuje celú triedu chýb (duálne cesty), F5 prináša
najväčší skok v prefilli.

**Pravidlo pre každú fázu:** meniť najviac jednu vrstvu naraz a mať pre ňu
test, ktorý pred zmenou **zlyhá** (inak netestuje nič — viď bug #8).

---

## 7.1 Stav fáz (2026-10-28)

| fáza | stav | čo je hotové / čo chýba |
|---|---|---|
| **F0** test harness | **hotové** | `tools/gate.ps1` (selftest, prefill rel 0, golden, perf ±10 %), baseline `tests/perf.txt` + `tests/golden/`; 4 modely PASS |
| **F1** jeden ABI | čiastočne | `dyn` layout zjednotený (decode+prefill), `k ≤ 16`; `MatVecArgs` a `QuantFormat` tabuľka ešte nie |
| **F2** buffer device address | nezačaté | GPU to podporuje (`bufferDeviceAddress = true`), treba zapnúť vo `VkCtx` |
| **F3** Graph IR + arena | nezačaté | dnes 2 ručne písané grafy (750 r.), `act_off_` 321× |
| **F4** arch plugin | **čiastočne** | `ArchDesc` tabuľka + `caps_` hotové (nová arch = 1 riadok); chýba `build_layer` hook a `manifest()` |
| **F5** kernel šablóny | nezačaté | 70 shaderov, 28 s 15-cestným chunk reťazcom |
| **F6** ladenie | priebežne | decode 27,2 t/s, prefill 90–96 t/s (llama 35,25 / 499) |

**Prvý reálny test architektúry:** `qwen3next` (Qwen3-Coder-Next) — hybrid
(GatedDeltaNet + attention) + MoE (512 expertov, top-10) + shared expert.
Vďaka F4-lite to bol **1 riadok v `kArchs[]`** + dve capability vetvy;
zvyšok (shared expert, top-10) boli nové funkcie, nie nové vetvy.

## 8. Dokumentačná mapa a konvencie

| súbor | kedy ho čítať |
|---|---|
| `docs/ARCHITECTURE.md` | ako je kód postavený a kam ide (tento dokument) |
| `docs/KERNEL_ABI.md` | keď píšeš/meníš kernel alebo volanie jadra |
| `docs/ADD_QUANT_FORMAT.md` | keď pridávaš kvantizačný formát |
| `docs/ADD_ARCH.md` | keď pridávaš architektúru modelu |
| `TODO.md` | aktuálny stav, chyby, mŕtve cesty |
| `README.md` | denník meraní (čo kedy bežalo a ako rýchlo) |

Konvencie (návrh, zaviesť pri F1):

1. **Každý kernel má v hlavičke svoj ABI** („MatVec: w_addr, cols, rows …")
   a jednotku každého poľa (`float units` / `uvec4 units`).
2. **Žiadny nový `getenv`** — len `DebugOptions` (`--debug=name=value`).
3. **Žiadna nová magická konštanta v buffery** — len `RunState`/`MoeSlots`.
4. **Každý fix musí mať test**, ktorý pred ním zlyhá; inak sa vráti.
5. **Merania patria do `README.md`** s dátumom a konfiguráciou (už sa deje).
6. **Jadrá sa needitujú ručne** — varianty vznikajú z manifestu (F5).
