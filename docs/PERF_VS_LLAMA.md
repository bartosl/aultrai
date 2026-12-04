# PERF_VS_LLAMA — kde sú diery a kde môžeme llama.cpp rozdrviť

Stav k 2026-10-30. Všetky čísla namerané na produkčnom stroji:
**Ryzen 9 7940HS / Radeon 780M iGPU (UMA, DDR5, KHR_coopmat, driver 32.0.32015)**,
model `Qwen3.8-35B-A3B-Distill.Q4_K_M.gguf` (= štruktúrne Ornith, líšia sa ~384 B)
a referenčný `bench/llamacpp/` build **b11907 Vulkan**.
Opakovať: `bench/speed_distill.ps1`, `tools/prefill_bisect*.py`, `bench/ab.ps1 -Sequential`.

## 1. Meraná realita (nie odhady)

| test | llama.cpp | aultrai | my/llama |
|---|---:|---:|---:|
| prefill pp512 | 490 t/s | 182–188 t/s | **0,38×** ← najväčšia diera |
| prefill 2k prompt | 405 t/s | 135 t/s | **0,33×** |
| decode 2k kontext | 26,1 t/s | 21,2 t/s | **0,81×** |
| decode krátky kontext | 26,5–29,1 t/s | 27–29,5 t/s | 0,9–1,0× |
| cold start (20,2 GB) | 4,6 s | 24,2 s | **0,19×** ← produktovo bolí |
| MTP decode @2k temp1 | 26,1 → 24,1 (s draft-mtp) | 20 → 3,6 (s --mtp) | obe záporné |

Bisekcia prefills (`tools/prefill_bisect2.py`, pp512):
- `SKIP_MOE` 182 → **562 t/s** ⇒ MoE FFN = **65–67 % času**
- `MOE_NO_GROUP` (8× viac byte) len −13 % ⇒ **nie sme bandwidth-bound**
- `NO_MOE_CM` −10 %, `NO_GU` ~0 %, `NO_DN` −13 % ⇒ coopmat MoE takmer nepridáva
- dense zvyšok sám o sebe = 0,98 s/512 tok pri byte-floore ~0,05 s ⇒ **20× dilácia**
- `SKIP_MOE+nobarrier` +12 % ⇒ bariéry nie sú hlavný vinník (a `--nobarrier`
  na plnom grahe zhodí driver — TDR, VkResult -4; nikdy nepoužívať)

### 2026-10-31: izolácia na Qwen3-0.6B (dense, hd128, GQA 16/8) + attn_prefill2

Skip-matica na 4032-tok vstupe (dbg --test-prefill, exkluzívne GPU):
- `SKIP_ATTN` 27 756 → 1 077 ms ⇒ **ATTENTION = 96,1 % prefill** (zvyšok ~3740 t/s)
- `SKIP_MOE`/`SKIP_QUANT` ~0 % (dense FFN nie je MoE cesta; quant free)
- príčina v `attn_prefill.comp`: 1 warp/(riadok×hlava) ⇒ K/V read ×group, LDS
  `scores[4096]` = 16 kB/wg ⇒ obsadenosť ~4 wg/CU, 3 passes, žiadny coopmat

Nový `attn_prefill2.comp` (GQA-fused online softmax, 0 LDS, 1 warp/(riadok×kvh),
default ON, fallback `AULTRAI_ATTN_OLD=1`; group≤8 a hd∈{128,256} inak starý):

| Qwen3-0.6B | starý attn | **fa2** | llama b11907 Vulkan |
|---|---:|---:|---:|
| pp512 | 1060 | **1549** | 4060 |
| pp1024 | 536 | **1099** | — |
| pp2048 | 271 | **711** | 3333 |
| pp4032 reálny text | 144 | **416** | 2587 (pp4096) |
| decode tg | 66 | 66 (nezmenené) | 161 |

Distill (hd256, group8) — tá istá miera, same-session A/B, runs=1:
- pp512 171,4 → **180,4** (+5 %) • pp2048 144,3 → **173,5** (+20 %)
- numerická parita: prefill-logits new-vs-old: argmax zhodný, max|diff| 0,38 nat
  (radovo jednotlivos, online-softmax inde pred elevaciou), reťazec 391 sedí,
  T0–T1 ALL GREEN, decode 21,4–22,4 t/s (bez zmeny — na krátkom KV je attn málo)
- záver: diera voči llamke je stále 2,6–5× → ďalší krok je coopmat FA dlaždice
  (16×16 mma QK/PV + online softmax), nie ďalšie ladenie skaláru

## 1b. Per-kernel profil vrstvy 0 (chunk 256, 256 tok, 23.3 ms/vrstva) — od 09:0x

(`--profile` visel kvôli bugu: dumpovalo sa `cmd_pre_`, ktorý pri tail-decode nikdy
nebehol → WAIT_BIT na nesplnené queries. Opravené: dumpuje sa graf, čo reálne bežal.)

| dispatch | ms | poznámka |
|---|---:|---|
| moe cm gate (Q4_K, 144 MB) | 3.22 | **45 GB/s = BW strop** |
| moe cm up   (Q4_K, 144 MB) | 3.30 | 44 GB/s |
| moe cm down (Q6_K, 210 MB) | 4.40 | 48 GB/s |
| ssm_qkv gemm + q6k dequant staging | 3.30 | dense GEMM má 2-stage cestu |
| ssm_out gemm + staging | 1.98 | |
| attn_gate gemm + staging | 1.88 | |
| ssm scan | 1.36 | |
| ssm conv/norm + rms + kvanty + swiglu + dn sum | ~2.5 | |
| router + shared expert | ~1.1 | |

Bisekcia gates (pp512, `tools/prefill_bisect3.py`, saved s / 512 tok):
MoE 1.91 · SSM vetva 0.87 · Attention vetva 0.44 · quantize 0.45 ·ostatok ~0.1.

### 2026-10-30 večer: korekcia teórií + nález fidelity (merané, nie hádané)

Pôvodná anomália (ck512 nezlepšil pp512) je vysvetlená: kernely s veľkým M
neškálovali BW, ale **prečítavali váhy znova pre každý token**.

- **`gemm_q6k` fix, 1. pokus zlyhal (14.66→14.11 ms):** array registrov indexovaný
  runtime slučkou — SPIR-V necháva private arrays v thread-local scratch, teda
  "register cache" čítala súkromnú pamäť pre každý token. 2. verzia = čisto
  skalárne registre (overuje `bench/prefill_gate.ps1`).
- **`NO_CM` bit-parita drží 0.000** na SSM vrstvách (int8 dense gemm == decode gemv
  pri zachovaní poradia sčítania). Merateľné vždy cez `--test-prefill` + `SKIP_MOE`.
- **Full-model bit-parita prepínačmi nedosiahnuteľná:** aj all-int8 má rel 0.27 na
  40 vrstvách. Zdroje: MoE grouped down (poradie reduce), attention prefill kernel.
- **Cross-cutting objav:** prefill/decode divergencia priamo **mrzí MTP akceptanciu** —
  verify pass porovnáva draft s BATCH logitmi terča; ak sa líšia, sample-and-match
  zahodí aj správne drafty. To (aspoň čiastočne) vysvetľuje 6.6–14.6 % akceptanciu
  pri rank-1 drafteri. → Priorita: zúžiť divergenciu attention/MoE, potom premerať MTP.
- Opakovateľná brána: `bench/prefill_gate.ps1 -Suffix <nazov>` (A bit-parita,
  B int8 speed, C default speed, D per-kernel profile).

Označenie: ✅ dôkaz v kóde/meraní, 🜾 odhad.

| # | časť | llama.cpp | my (dôkaz) | potenciál |
|---|---|---|---|---|
| 1 | **MoE prefill kernely** | `mul_mat_id`: dequant priamo v slučke, dp4a/s8 (RDNA má 2× skrze f16), žiadne LDS stageovanie | ✅ `moe_gemm_q4k_cm.comp`: NK=16 dlaždica (avg 8 tokenov → poloprázdna), ~128 skalárnych f16 store-ov na thread/tile do LDS, namerané cca 1,1 TFLOP/s = ~9 % špičky | **1,83 s → ~0,7 s** = celý prefill ~2,5× |
| 2 | **Attention prefill** | dlaždicové coopmat GEMM (QK^T+softmax+PV, 64-token dlaždice, KV čítané raz pre 64 tokenov) | ✅ `attn_prefill.comp`: „one warp per (token row, head)" — skalárne f16 dotproducty, KV streamované pre každý (tok,head) zvlášť | desiatky MB/tok navyše; časť z 0,98 s |
| 3 | **Dense GEMM staging** | dequant Q4_K→f16 za behu v matmule | ✅ `model.cpp` (`cm_ok` vetva): celá matica sa dequantuje do `wscratch` (64 MB) a `gemm_f16_cm` ju znova číta (a prečítava viackrát, lebo M/64 y-tileov ju zdieľa len cez L2) | 3–5× zbytočný traffic cez dense; ⚠ wscratch je limit aj na 64MB |
| 4 | **SSM scan** | 🜾 (v ref extrakte len `build_recurrent_attn`) | ✅ `ssm_scan.comp`: 1 wgroup = 4 stĺpce state, sériová slučka tokenov s dependent RMW | pp512→pp2048 klesá 182→146 t/s (O(n²)Attention alebo scan); treba gate |
| 5 | **Bariéry** | len závislosti v grafe | ✅ `vk.barrier` po každom dispatchi; bez nich TDR | +12 % namerané na dense; zablokované pamäťovým modelom kernelov |
| 6 | **Re-quant aktivácií** | f32→matmul priamo | ✅ `quantize()` pred každým GEMM (M×E aj M×nact) | drobné, ale barrier-chain |
| 7 | **neutral** | oba prečítajú všetky experte pri 8/256 | ✅ chunk 512 = žiadna zmena | nehnáť |

Chýbajúce meranie na dokončenie tabuľky: gate `SKIP_ATTN` / `SKIP_SSM` /
`SKIP_DENSEGEMM` (štýl `AULTRAI_SKIP_MOE`) + dokončujúci sa `--profile` run
(`bench/results/prefill_profile.txt`).

### 2026-10-30 noc: MoE swap nie je rýchly — presne zmerané, prečo

Loop-swap (vahy staged raz na K-tile pre 4 token-bloky) je **bit-identicky a hotovy**;
pp512 ck512 = 165,9 vs ck256 = 156,7 (**+6 %**, pp2048 +5 %) — reálny ale mierny zisk,
lebo **MoE cas nie je global-read bound**. Z toho priamo
vypliva, co predtym boli len hypotezy:

- MoE grouped kernely **nie su global-BW bound** (inac by polovica passov = ~0.4 s).
  Viazu su na **LDS staging + unpack ALU**: per (block, kb) sa sA/sB pisu skalarnymi
  f16 store-ami a Q4_K/Q6_K sa balia cez kmins — toto je spolocny menovatel vsetkych
  troch variant (grouped/int8/per-token liash 13 % napriek 8x bytes) a konecne mame
  vysvetlenie precio.
- Najdena korektnostna mina v Starym `gemm_q6k`: `ntok = min(dyn[4], 256)` —
  pri chunk > 256 **nepocitalo radky 256..511 vobec** (dlho sme to nemohli najst,
  lebo 512 sa nikedy nebehal). Opraveno na 512 + parity pri ck512 sa meria znova.
- pp2048 ck512 vs ck256: **134,9 vs 128,3 (+5 %)** — jediny druhy zisk z 512,
  ide od dense/scan casti, nie od MoE.
- **FINALNE overene (moe_swap3, default ck512 nasadeny):** pp512 164,6–165,5 (+6,5 %
  oproti ck256 v tom istom behu), pp2048 133,1–133,2 (+8 %), int8-parity ck512
  top1 OK, sanity gen koherentny. ck512 je odteraz default (Code Options,
  ServeOptions, CLI, start_ornith.bat).

**Dalsi velky kus je teda jasny a je to inzia operacia: s8 int8 coopmat pre MoE**
(vagy ekvivalent: priame global→register flow bez LDS f16 stagingu). Odhadovany
strop: 40 GB/s triedy streamingu pri polovici LDS store-ov → MoE 1,8 s → ~1,0-1,2 s,
pp512 **240-290**. Až potom ma zmysel riesit zvysok k 300+. Do tej doby NIE JE
300 na dosah zadenymi drobnymi ladeni — toto je ucetny strop naseho momentalne
najvacsiho kernelu.

### 2026-10-30 final: coopmat je STROP. dp4a je 42x rychlejsia cesta (94.5 TMAC/s)

`--coopmat-bench` rozsireny o s8 a dp4a sondy (kernely coopmat_bench_s8, dp4a_bench):

| cesta | TMAC/s namerane | vyznam |
|---|---:|---|
| coopmat f16 16x16x16 | 2.24 | to, pouziva nas MoE dnes |
| coopmat s8xu8 16x16x16 | 2.27 | **ZIADNY zisk** - "s8 = 2x f16" myth na RDNA3 KOUPIL (emulacia na rovnakom pipe) |
| **dp4a dotPacked4x8EXT** | **94.5** | ALU cesta, 42x strop; vsetky 4 operandy menia sa kazdy iter (ziadny CSE), 8 nezávislych retazci |

Dosledky (prepisuju §1b blueprint):
1. s8 coopmat MoE kernel NIE JE cesta - rovnaky strop ako f16, len iny staging.
2. nase MoE pri 1.1 TFLOP/s docitane je na 25 % coopmat stropu; aj na 100 % coopmat
   je pp512 strop ~2.25 TMAC/s ~ 460 t/s teoreticky... ale llama 486 = to hovori,
   ze llama AMD neni na coopmat ceste vobec - jej mul_mat_id/mmq = dp4a, strop 94.
3. **PRVA velka operacia: GROUPED dp4a MoE kernel** (moe_gemm_q4k_m8): 16-token
   bloky zdiľajú váhové slovo (1 nalozenie na 16 dp4a = 4 MAC/instr), priamy
   global->register flow (ZIADNE LDS, ZIADNE cvt), skala matematika = uplne
   formula z gemv_q4k_moe (asum/asc per-16, d*s/m), teda numericky BLIZSIdecode
   ako f16 coopmat sustava. Traffic: 256 blokov/expert x 1.125 MB = ~0.29 GB
   /chunk/gate (L2), compute ~0.17 s - moe 1.9 s -> ~0.4 s, pp512 potencialne
   **250-300+**. Riziko: ne vieme ci SA 94 TMAC udrzi pri global load mixi
   (sonda bola CISTY ALU) - to je presne druhy meratelny krok.
4. ssm_scan 16.5 ms / attn 16.2 ostavaju dalsie po MoE; dense gemm f16 cm ma
   strop 2.25 a je na 1.7 TFLOP/s (76 %) - dense sa uz "len" zvacsovat da.

### 2026-10-30 noc 2: dual-layer profil + SKEW EXPERIMENT (grid.z)

Profil Teraz zaznava aj prvou attention vrstvu (predtym len layer 0 = SSM).
pp512 ck512, ms/vrstvu:

| dispatch | SSM l0 | attn l1 | vs. |
|---|---:|---:|---|
| moe cm gate (x2) | 16.05 + 13.32 | 6.85 + 6.86 | **2.3x** pri rovnakych maticiach |
| moe cm down | 14.38 | 9.93 | 1.4x |
| ssm scan | 16.49 | — | LDS staging, serializacia ostava |
| attn | — | 16.18 | dlaždicovy kernel uz exists, ale per-block re-read |
| qkv gemm f16 cm | 7.00 | 2.43 (o-proj) | M-re-read (riadek A znova pre kazdu dlaždicu) |

**Skew hypoteza testovana a VYVRATENENA meranim (moe_ab, parovane v tom istom
behu, distribucie sa vôbec neprekrývajú):** variant, kde jeden
workgroup = JEDEN 16-token blok (token-list expertu splitnuty cez grid.z,
`AULTRAI_MOE_SPLITZ=1`, kernely moe_gemm_q4k_cmz/q6k_cmz), je
pp512 **168,9 → 143,4 (-15,1 %)** a pp2048 **137,1 → 120,4 (-12,2 %)**.
Interpretácia: grid uz je saturany (128 expertov x row-tiles >> 12 CU) a split
len 4x zvysi nasobnost weight stagingu (1x za 4 bloky -> 1x za blok) - co sa
prelozi do -15 %. To je presne predpoved staging-bound kernelu, opak
predpovede BW/serializacia-bound. **SMER = LDS staging ALU, NIE serializacia
→ s8 kernel je jediny velky MoE lav.** Default zostava grouped swap; cmz
ostava za env-om ako dokumentovana zasucha.

**s8 blueprint (SUPERSEDOVANYY o hodinu neskôr - viz sekcia vyssie: coopmat s8 ma
rovnaky strop ako f16; tento blueprint mal zmysel iba pri predpoklade 2x mma)**
moe_gemm_q4k_cm8, overitelne s presnou matematikou decode
`gemv_q4k_moe` (riadky 117-147), ktora je bit-exact reference:**
- out[token,row] = sum_g da_g*(d_g*s_g*dot_g - dmin_g*m_g*asum_g), g = 32-value
  subblock; dot_g = s8(aq) x u8(q4 nibble) coopmat 16x16x16 -> s32 (SHAPE DUMP:
  780M has A=s8 B=u8 -> s32 16x16x16, f16 mma namerane 4.46 TFLOP/s, s8 = 2x);
- stage sA = priamy copy aq slov (4 hodnoty na u32 store, ZIADNE cvt/mul);
  sB = nibble plane (mask 0x0F0F0F0F, 1 ALU na 4 hodnoty) ako i8;
- 4 x s32 accumulator (cmA..cmD pre styri subblock-fazy v BK=128), flush 1x/kb:
  store 4 frags (4x256 s32) + combine s da/d*s/asum do f32 acc dlaždice v LDS;
- Q6_K down: (q-32) s8 x da*sc*... sc je per-16-goup => fazy po 16 (K-tile 16?
  nie: 6-bit kvant + 16-group scale sa DA do samostatneho s8 passu len ak sa
  sc nasobi az pri flush po 16-Grupach = 8 accumulatorov/KB128 - drahse;
  ROZHODNUTIE: down nechava f16 path, s8 len pre gate/up Q4_K, ktore su
  29/44 ms SSM MoE; mera sa zas po kroku);
- PRISNA podmienka akceptacie: rovnake s32 scitanie v rovnakom poradi ako gemv
  (kb asc, subblock asc, dot ako 4x8-signed dp4a? NIE - coopmat s8 je mma,
  scitanie po 16-k riadkoch; decode dp4a scita po 4 - PORADIE LISI = nova
  decimalna vaha! => najprv overit --test-prefill rel; ak > 1e-3, s8 MoE sa
  stane defaultom len pre oba (prefill aj decode) a gemv sa tiez prepne na
  coopmat - velky plan, merať, nerozsahovat).

## 3. Kde môžeme byť lepší — a ako na to (poradie podľa bolesti → benefit)
### P0 — prefill (bolesť: agentic = 0,33×; benefit: najväčšie jednorazové číslo)
1. MoE prefill kernel na dp4a/s8 alebo priamy Q4_K dot v regoch (žiadne LDS stageovanie,
   žiadne poloprázdne dlaždice; inšpirácia: náš decode `gemv_q4k_moe` ide ~40 GB/s).
   Akceptácia: pp512 ≥ 350 t/s (0,7× llama) v prvom kroku, ≥ 490 t/s v druhom.
2. Attention prefill dlaždicový (aspoň QK^T cez coopmat, alebo flash s online softmax).
   Akceptácia: pp2048 ≥ 350 t/s a pp512→pp2048 pokles ≤ 15 %.

### P1 — decode na dlhom kontexte (bolesť: 0,81×; benefit: chat/agentic pocit)
3. `attn_decode` split-K (parallelizácia cez KV bloky + redukcia, pre čitateľné
   KV aj pri 8k+). Akceptácia: decode@8k ≥ llama decode@8k.

### P2 — MTP (bolesť: zatiaľ −80 %; benefit: 1,5–2× decode, NIKTO inde nefunkčný)
4. Zistiť, prečo je 3-row verify 5× drahší ako single pass (T-050) — to je chyba,
   nie fyzika. Potom rejection sampling s min(1,p/q) (T-052) → akceptancia ~70 %.
   llama.cpp má draft-mtp +2,6 % (a pri 2k záporné) — tu sa dá výrazne predbehnúť.
   Akceptácia: decode s MTP ≥ 1,4× bez MTP pri temp 1.0, 2k vstup.

### P3 — cold start (bolesť: 24 s vs 4,6 s; benefit: produktový dojem „druhý model načíta okamžite")
5. Zkešovať repakované váhy (wq cache už existuje, `wq_open_cache`) TAK, aby boli
   platné naprieč reštartmi a aby import blobu bejal paralelne so zvyškom
   inicializácie. Akceptácia: druhý start < 8 s (llama je 4,6 s — aspoň porovnateľné).

### P4 — smery, kde llama nemá ani šancu (najlepší benefit na hodiny roboty)
6. **Prompt-prefix cache so SSM state snapshotom** — agenti znova a znova posielajú
   ten istý system prompt + nástrojové definície; my vieme zmraziť (KV+SSM state)
   na konci prefixu a pokračovať. llama.cpp má prompt cache len pre attention KV,
   recurrent state sa mu recykluje ťažko (checkpointuje ho drahými copymi). Toto je
   architektonická výhoda vlastného enginu. Akceptácia: TTFT pri opakovanom 2k prompte < 1 s.
7. **Sub-2-bit quant support (Bonsai Q1_0/Q2_0 + Hadamard)** — llama.cpp to nevie
   vôbec bez forku; my máme IQ1_S/IQ1_M infraštruktúru. To je unikátna predajná
   polička na Windows+AMD. (Vyžaduje nový kernel, ale architekturu už máme: qwen35
   hybrid = identický s Bonsai backbone.)
8. **Kvalita = naše číslo:** Overiť Ornith/Distill chat template oproti oficiálnemu
   `chat_template.jinja` (T-053) — ak je naša šablóna mierne vedľa, trpí tým
   aj akceptancia MTP aj „porovnaj output s llamou" v AB.

### P5 — upratanie (bez nich sa to nevráti)
9. Overiť keepalive na novom builde (`tools/check_keepalive.py` — starý exe
   neobsahoval /api/chat pingy, to bola jediná príčina 0 pingov).
10. MTP default ostáva OFF (`Engine::Options::mtp = false`) až do P2 akceptácie.

## 4. Pravidlo pre ďalšie sessiony

Každú zmenu meriať `bench/ab.ps1 -Sequential -Model <cesta>` +
`tools/prefill_bisect2.py`, a zapísať výsledok sem do tabuľky §1. Hypotézy
bez merania sú zakázané — tento document obsahuje dve vyvrátené (chunk-amortizácia,
tile-fill), obe zneli rozumne.
