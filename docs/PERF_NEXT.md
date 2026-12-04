# PERF_NEXT — mikro-plán cesty z ~220 na 400+ t/s (Distill, pp512)

Autor: 2026-11-02. Cieľ: **prefill Qwen3.8-35B-A3B-Distill prekonať llama.cpp
(~400 t/s)** po malých, merateľných krokoch. Každý krok má mikro-test
(izolovaný kernel), modelový gate (X-Y-X) a akceptačnú hranicu.

Zdroje čísel: `docs/OPTIMIZATIONS.md` (budget 2026-11-01), `tests/vk/baseline.json`
(11-01, produkčné tvary), `bench/results/prefill_profile_c512.txt` (per-layer
profil, 10-30 — **pred** m8/cmz vlnou), `bench/results/final_gate.txt`.
Kde je číslo odhad, je označené 🜾.

---

> **Research (2026-11-02):** hlbkove optimalizacie dense/SSM a nove kernels su
> v `research/` - `ROADMAP.md`, `DENSE.md`, `SSM.md`, `UNIFIED-TENSOR.md`,
> `SYSTEM.md`, `IDEAS.md`, `EXPERIMENTS.md`. Tento subor zostava kratkodoby
> mikro-plan; research je dlhodoba architektura.

## 1. Rozpočet: kde presne sme

Cieľ 400 t/s = **1280 ms / 512 tokenov**. Stav 2026-11-02 večer:
**1757–1795 ms (282–288 t/s)**, teda chýba **~500 ms**.

| bucket | ms/512 tok | podiel | stav / poznámka |
|---|---:|---:|---|
| dense (`q4k_to_f16` + `gemm_f16_cm`) | 528 + 89 | 34 % | f16 expando = 2.8× bytes, BM64 = 8 priechodov; BM128 aj BN32 zamietnuté (model) |
| MoE gate+up (`moe_gemm_q4k_m8w1`) | 357 | 20 % | wide-row −34 % mikro; zvyšok je výpočet, váhy sa neprekrývajú |
| MoE down q6k (`moe_gemm_q6k_cm`) | 233 | 13 % | cm streamuje experta raz; m8 je v modeli 1.6× horší (skew) |
| SSM scan+conv+norm (`ssm_qknorm` + `ssm_scan`) | 228 + 19 | 14 % | scan −5 % po pre-passe; zvyšok je sériová závislosť |
| MoE down q4k (`moe_gemm_q4k_m8wd`) | 90 | 5 % | wide-row, 4.2× mikro |
| attention | 37 | 2 % | ok |
| route/sort/quant/rms/cvt/dn-sum | ~120 | 7 % | ok |
| **súčet** | **1757** | | profiler total 1757 ms (dispatch režia ~40 ms) |

Overené z GGUF: `ffn_gate_exps`/`ffn_up_exps` = Q4_K (typ 12), `ffn_down_exps`
= Q6_K (typ 14) — ale v KAT-Ornith modeli je **20 vrstiev s Q4_K downom a 20 s
Q6_K**, preto sú v profile obe cesty (`m8wd down` 90 ms + `cm down` 233 ms).

### Model vs. mikro — prečo je model iný

Mikro beží izolovane a s inou distribúciou routingu; model má 40 vrstiev za
sebou a termický drift (spread 8–20 % medzi kolami). Preto sa **nikdy
nerozhoduje podľa jedného behu** (lekcia 0.2b). Dva potvrdené rozpory:
`gemm_f16_cm128` je v mikro −11 % a v modeli −5,1 % (veľké BM vyprázdni grid
pri malých tvaroch); q6k down `m8` je v mikro −11 % a v modeli +60 % (mikro má
NC=128 → 32 entry/expert, produkcia 16 a šikmý routing).

---

## 2. Mikro-map: čo každý test naozaj hovorí

Produkčné tvary z `tests/vk/vk_cases_*.cpp`; TMAC/s = 2·MAC/čas /2 (MAC/s).

| mikro prípad | tvar | ms | TMAC/s | verdikt |
|---|---|---:|---:|---|
| `moe_gu_m8_scale` | M512·K8·E256, rows512×cols2048 | 8.59 | 0.50 | ALU/LDS-bound, nie BW |
| `moe_gu_m8b_scale` | istý + LDS staging aq | **6.15** | 0.70 | **−28 %, bit-identické** |
| `moe_gu_cmz_scale` | coopmat + z-split | 13.29 | 0.32 | f16 staging drahý |
| `moe_gu_grouped_scale` | grouped dp4a | 9.45 | 0.45 | 1 wg/(expert,4 rows) |
| `moe_dn_cmz_scale` | rows2048×cols512 | 17.43 | 0.25 | q4k down, flat list |
| `gemm_f16_cm_scale` | M512, 2048×2048 | 2.77 | 0.78 | fp16 coopmat 19 % špičky |
| `gemm_f16_cm128_scale` | istý, BM128 | **2.05** | 1.05 | mikro −26 % |
| `q4k_to_f16_rows_scale` | 2048×2048 → f16 | 0.77 | — | 2.8× expando mimo matmul |
| `ssm_scan` | produkčný | 5.67 | — | 3 subgroup reduce/token, sériové |
| `quantize_q8_0` | produkčný | 0.115 | — | ok |
| `rmsnorm` | M512 | 0.338 | — | 24.8 GB/s, ~70 % stropu |

**Tri závery z mikra:**

1. **GU nie je bandwidth-bound.** `m8b` znížil čítanie aktivácií 16× a získal
   len 28 %, hoci váh je 0.59 MB/expert. Zvyšok je unpack ALU (`kmins`, masky)
   + bariéry. Ďalší krok musí znížiť **počet prechodov/blokov**, nie bajty.
2. **Dense je jediný bucket, kde mikro ukazuje veľkú stratu na strop:**
   0.78 TMAC/s pri fp16 coopmat ee 4.15 TMAC/s. Vinu nesie 2.8× expando do
   `wscratch` a 8 priechodov váh. Priama Q4_K coopmat cesta (dequant v LDS
   pred mma) je jediná, ktorá to rieši bez ďalšieho triku.
3. **Chýba mikro-test pre q6k down a pre produkčné attention.** q6k down je
   228 ms (10 %), rozhoduje sa o ňom len starým modelovým A/B. To je dlh.

---

## 3. Rebrík experimentov (poradie = pomer zisk/práca)

### Krok 0 — HOTOVO 2026-11-02: m8b je default

Prvé meranie odhalilo, že **prvý proces po idle je o 12 % pomalší** (studená
file/shader cache + clock ramp): base 203,3 → 224,7 → 228,6 t/s v troch kolách.
Preto harness teraz pred meraním spustí zahrievacie behy a berie medián
**posledných 3 z 8** behov.

Čisté meranie (5 kôl × 8 behov, striedavé poradie):

| arm | steady t/s (5 kôl) | párová delta | verdikt |
|---|---|---:|---|
| base (m8) | 203,9 · 203,8 · 200,5 · 199,5 · 194,9 | — | referencia |
| **m8b** | 219,9 · 210,4 · 220,5 · 213,4 | **+3,2 … +10,0 %** | **WIN v každom kole** |
| bm128 | 213,2 (2 kolá) | −4,7 % medián | LOSS (mikro +26 % sa nepotvrdil) |
| both | 223,4 | −1,6 % | zahodiť (kombinácia škodí) |

m8b je **bit-identické** s m8 (rovnaké poradie sčítania, len aq z LDS), takže
zmena je len `src/model/pipes.cpp`: default ON, `AULTRAI_MOE_NO_M8B=1` je escape.
Absolútne čísla medzi sessionmi kolíšu (±10 %), preto sa rozhoduje len podľa
párových deltov.

**bm128 je zamietnutý** — v mikro je o 26 % rýchlejší (teplé L2), v modeli
o ~5 % pomalší. To je presne lekcia 0.1: mikro bez produkčného trafficu klame.

### Krok 1 — HOTOVO 2026-11-02: q6k down mikro

`moe_dn_q6k_cm_scale` a `moe_dn_q6k_m8_scale` v `tests/vk/vk_cases_gemm.cpp`
(rows=2048, cols=512, Q6_K 208 B + SoA f16 d, NC=128). Dve merania v tom istom
procese (absolútne ms medzi behmi kolíšu ±30 %, preto sa porovnáva len pomer):

| beh | cm | m8 | rozdiel |
|---|---:|---:|---:|
| 1 | 10,06 | 10,63 | cm −5,4 % |
| 2 | 10,14 | 9,93 | m8 +2,1 % |

Rozdiel je **v rámci šumu** → `AULTRAI_MOE_DN_M8` zostáva OFF (default cm).
Predtým sa to "vedelo" len zo starého modelového A/B; teraz je to zmerané
a rozhodnutie sa nemení.

### Krok 1b — 2D mmq tile: ZAMIETNUTÉ 2026-11-02 (merané)

Implementoval som `moe_gemm_q4k_mm` presne podľa llama `mul_mmq`:
BM=32 riadkov, BN=32 tokenov, BK=256 (jeden Q4_K superblok), 256 threads,
4 waves, LDS 15 360 B (4 wg/CU), každé vlákno 2×2 register tile, kvantované
bloky v LDS, dequant v registroch. Referencia prešla (ok=1). Postup merania
(všetko rovnaký beh ako `moe_gu_m8b_scale`):

| verzia | ms | vs m8b |
|---|---:|---:|
| prvý správny beh (bez paddingu) | 13,83 | +128 % |
| + `NWP=17` padding (bank konflikt) | 9,85 | +62 % |
| + token-major live set | 7,40 | +21 % |
| + `[[dont_unroll]]` | 7,32 | +20 % |
| **m8b referencia** | **6,09** | — |

Mikro-variant `m8b8` (8 tokenov, LDS 10,5 KB → 6 wg/CU): **7,79 vs 7,94 ms**
(+1,9 %, v šume). Obe varianty odstránené z tree.

**Prečo to nevyšlo:** per-lane dp4a počet je v oboch kerneli rovnaký
(1024 MAC na superblok); 2D tile nezníži počet MAC, len zmení ich poradie.
m8b beží na ~0,7 TMAC/s a je zjavne **dp4a issue-bound**; 2D pridá 2× bariéry
a register pressure. Tiling na dp4a ceste je teda slepá ulička.

**Jediná zvyšná páka s iným Execution Unit:** int8 coopmat
(`s8 × u8 → s32`, 16×16×16), t.j. llama `mmq_cm1_int` organizácia. Ak tá
dosiahne 1,5–2 TMAC/s, GU 496 → ~250 ms. Je to nový kernel, nie tweak.

### Krok 2 — fúzia gate+up+swiglu (najväčší mikro-priestor)Nový `moe_gemm_q4k_m8_gu`: jeden workgroup počíta **gate aj up** pre ten istý
riadok, a hneď `silu(g)*u`; aq sa staguje raz namiesto dvakrát, zmizne jeden
dispatch, zápis/čítanie `MOE_UP` a samostatný `swiglu`.
**Mikro gate:** `moe_gu_fused_scale` vs 2× `m8b`; cieľ ≥ 15 %.
**Zisk:** 150–250 ms 🜾. Riziko: 2× akumulátory/lane, viac registrov.

Konkrétne mikro-varianty pre GU (každá samostatný `.comp`, rovnaký test):
- **m8b24 — zamietnuté 2026-11-02.** 24 tokenov/blok, LDS 32 256 B (max).
  Výsledok: správne, ale **+45 % pomalšie** (8,58 vs 5,92 ms v tom istom
  behu). Príčina: 32 KiB/workgroup zníži obsadenosť z 3 na 2 wg/CU. 32 KiB
  LDS je pre tento kernel slepá ulička; ďalšie varianty musia zostať ≤ ~21 KiB.
- **NROW=32** namiesto 16: aq sa staguje raz pre 32 riadkov (polovica LDS
  trafficu na riadok), ale 32 akumulátorov/lane. Rovnaké riziko spillingu ako
  m8b24 — merať až po návrhu, ktorý nezníži obsadenosť.
- **hlavička superbloku raz**: dnes 4 lane-ovia (q=0..3) čítajú ten istý 16 B
  `hdr` a robia 4× `kmins`; stačí 1 lane → shuffle, alebo predpočítať
  `d,dmin,s,m` do 4 registrov a zdieľať cez `subgroupShuffle`.
- **32 tokenov/blok** namiesto 16: tá istá váha (144 B) nakŕmi 2× viac dp4a;
  LDS 2×21 KB nevojde, preto len aq (16 KB) + asum (4 KB) a `asc` dopočítať.
- **BDA**: `wq_load` 15-cestný reťazec → 1 `buffer_reference` load
  (28 shaderov); mikro A/B `m8b_bda` proti `m8b`.

### Krok 3 - priama Q4_K coopmat pre dense (ZAMIETNUTÉ 2026-11-02)

**Gate zmeraný pred písaním kernelu:** existujúci `gemm_q6k_cm` (priamy
dequant Q6_K do LDS + mma, bez `wscratch`) na tvare 2048×2048×512:

| cesta | ms | TMAC/s |
|---|---:|---:|
| `gemm_q6k_cm` priamo | 8,76 | 0,25 |
| `q6k_to_f16_rows` + `gemm_f16_cm` | **2,06** | **1,04** |

Priama cesta je **4,3× pomalšia**: 16-riadkový tile re-dequantuje celú váhovú
maticu pre každý 32-token blok (128 wg × 3,4 MB ≈ 435 MB trafficu). f16 reťaz
je už na 1,04 TMAC/s, takže "2,8× menej bajtov" neprinesie nič — L2 to už
absorbuje (rovnaká lekcia ako bm128). **Dense nie je páka; direct kernel
sa nepíše.**

### Krok 4 — ssm_scan bez sériovej latencie

Dnes 1 wg = 4 stĺpce, sériová slučka tokenov, 3 subgroup-reduce na token.
Malé kroky: (a) zlúčiť `kv` a `o` reduce do jedného průchodu, (b) TBLK 8→16
(menej barrierov), (c) 2 wg na hlavu s parallel prefix cez bloky (state je
lineárny v `M` po `delta`, ale `delta` závisí na `M·k` — treba chunked
"recompute" trik).
**Mikro gate:** 5.67 → ≤ 4.0 ms/call.
**Zisk:** 50–70 ms 🜾.

### Krok 5 — režia: barrier/BDA

`wq_load` 15-cestný reťazec je v 28 shaderoch; BDA (`buffer_reference`) ho mení
na 1 adresu. Mikro: nový `moe_gu_m8b_bda` a `gemv_q4k_bda` proti dnešku.
**Zisk:** 50–100 ms 🜾. Až po krokoch 0–3 (mení ABI).

| krok | zisk | kumulatív | t/s |
|---|---|---:|---:|
| dnes (m8b default) | — | 2420 ms | 225 |
| bm128 / GU fúzia / 2D dp4a mmq / int8 coopmat | zamietnuté | — | — |
| dense direct Q4_K coopmat | zamietnuté (gate 8,76 vs 2,06 ms) | — | — |
| **GU wide-row (m8w1)** | **−70 ms** | 2350 | 232 |
| **DN Q4_K wide-row (m8wd)** | **−218 ms** | 2132 | 245 |
| **DN Q6_K na dp4a m8** | **zamietnuté v modeli** (mikro klamal: cm ~184 vs m8 292 ms) | — | — |
| **ssm qk-norm pre-pass** | **−9 ms** (scan 8,0 → 7,6 ms/layer) | — | — |
| zmerané 2026-11-02 večer (3 behy, pp512) | — | **1757–1795 ms** | **282–288** |
| 2 GU prekrytie váh (double-buffer) | −100 🜾 | ~1700 | 292 |
| 3 dense 2 token-tile/wg | −100 🜾 | ~1600 | 305 |

**Realistické očakávanie po týchto krokoch: ~290–305 t/s.** Na 400 by museli
matricové jednotky (2,13 TMAC/s) ísť do všetkých matmulov a dense by musel
prestať re-čítať váhy 8× — to je iný projekt, nie tweak.

---

## 4. Rust — nie, nezvýši prefill

Merané: `final_gate` dáva **gpu 510.6 ms / cpu 1.9 ms** na 14 decode tokenov
(CPU = 0.37 %). Prefill je horší prípad pre host jazyk: command buffer sa
nahrá **raz** pri loadovaní, na 512-tokenový chunk sa len submitne.

- `perf` čas je v **SPIR-V shaderoch** (GLSL → glslang → driver). Zmena
  host jazyka nemení ani jednu inštrukciu v `m8b`, `gemm_f16_cm` ani `ssm_scan`.
- Rust Vulkan (`ash`) sú len bindings — rovnaké `vkCmdDispatch`, rovnaký driver.
- `rust-gpu`/`wgpu` je iný frontend do toho istého SPIR-V; coopmat, dp4a,
  subgroup width 64 a 16-bit storage sú presne tie veci, ktoré sú tam menej
  zrelé. Riziko vysoké, zisk nulový.
- Jediné CPU miesta, kde by Rust mohol pomôcť: cold start (paralelný GGUF
  parse/repack) a server (async/safety). To je **produktový** zisk, nie t/s.
  A aj tam je to skôr o vláknach než o jazyku.

**Verdikt:** zostať pri C++ hostovi a ísť po GLSL kerneloch. Ak chceš Rust,
patrí do serverovej vrstvy (HTTP, tools, session), nie do compute.

---

## 5. Protokol merania (aby ďalšie rozhodnutia neboli drift)

1. Exkluzívne GPU: žiadny llama-server, žiadny druhý 20 GB model.
   `bench/prefill_arm_ab.ps1` to odmietne, kým nedáš `-Force`.
2. Vždy striedavé poradie armov v kolách (X-Y-X), párové delty, medián.
3. Akceptácia len pri ≥ 3 % a jednoznačnom znamienku vo všetkých kolách.
4. Po každom kroku `--profile --pp 512 --runs 1` a uložiť do
   `bench/results/`, aby budget v §1 nezostarol.
5. Mikro: `build\vk\vk_main.exe <filter>`; `current.json` vs `baseline.json`.
   Nový kernel bez mikro-prípadu sa nepočíta ako hotový.
