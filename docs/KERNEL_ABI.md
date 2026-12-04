# aultrai — kernel ABI (kontrakt C++ ↔ GLSL)

Tento dokument je **referencia pre každého, kto píše alebo volá kernel**.
Dnes je ABI implicitné (dohoda v hlavách + komentáre); cieľom je, aby bolo
explicitné a kontrolované kompilátorom (viď §7).

Všetko nižšie je overené z kódu (`src/vk/vk_ctx.cpp`, `src/model.cpp`,
`src/vk/kernels/*.comp`), nie z dokumentácie Vulkanu.

---

## 1. Descriptor set: 32 bindingov, pevné poradie

Engine má **jeden** descriptor set (`vk.ds`) a naväzuje ho raz pri načítaní
(`bind_all`). Shadery majú `layout(binding = N)` napevno.

| binding | buffer | typ | obsah |
|---:|---|---|---|
| 0 | `wq_` | `uvec4[]` | váhy, **chunk 0** (prvých 2 GiB) |
| 1 | `ws_` | `float16_t[]` | škály váh (Q8_0: 1/32, Q6_K: 1/256) |
| 2 | `wf_` | `float[]` | f32 parametre: rmsnorm, q/k norm, invfreq, SSM, MTP |
| 3 | `act_` | `float[]` | aktivácie = celý „arena" priestor |
| 4 | `aq_` | `uvec4[]` | kvantovaná aktivácia (int8, 16 B = 1 uvec4) |
| 5 | `asc_` | `float16_t[]` | škály aktivácie (1 na 32 hodnôt) |
| 6 | `dyn_` | `uint[]` | runtime parametre (viď §6) |
| 7 | `kc_` | `uint[]` | KV cache — K |
| 8 | `vc_` | `uint[]` | KV cache — V |
| 9..23 | `wqx_[0..14]` | `uvec4[]` | váhy, **chunky 1..15** (2 GiB každý) |
| 24 | `asum_` | `int[]` | blokové sumy aktivácie (1 na 16 hodnôt, Q4_K) |
| 25 | `ssm_state_` | `uint[]` | qwen35 recurrent state |
| 26 | `ssm_conv_` | `uint[]` | qwen35 conv state |
| 27 | `iq3_grid_` | `uint[]` | IQ3_S grid tabuľka |
| 28 | `iq3xxs_tbl_` | `uint[]` | IQ3_XXS tabuľka |
| 29..31 | `dyn_` | — | nevyužité (aby layout sedel) |

**Chunkovanie váh:** `kWqChunks = 16`, `kWqChunkBytes = 1 << 31` (2 GiB, lebo
`maxMemoryAllocationSize = 2048 MB`). Adresa v shaderi je `uint off` v **uvec4
jednotkách** a chunk sa vyberá `off >> 27` (2^27 uvec4 = 2 GiB). Preto má
**28 z 70 shaderov** v hot-loope 15-cestný `if` reťazec (`wq_load`).

> Toto je hlavný kandidát na odstránenie: GPU podporuje `bufferDeviceAddress`,
> takže celý reťazec môže nahradiť jedna 64-bit adresa (`docs/ARCHITECTURE.md §6.2`).

---

## 2. Push-konštanty: 8× `uint`, ale **5 rôznych layoutov**

Všetky jadrá dostávajú 32 B push-konštánt a čítajú ich ako `pc.u[0..7]`.
Význam polí sa však **líši podľa rodiny jadra**:

| layout (poradie polí) | počet shaderov | príklad |
|---|---:|---|
| `wq_off, out_off, cols, rows, ostride, _a` | 21 | `gemm_q4k`, `gemm_*_n2` |
| `wq_off, out_off, cols, rows, accumulate, _a` | 12 | `gemv_q4k`, `gemv_iq2s` |
| `wq_off, ws_off, cols, out_off, rows, accumulate, nslot, stride` | 4 | `gemv_q6k_moe`, `gemv_q8_moe` |
| `wq_off, _ws, cols, out_off, rows, accumulate, nslot, stride` | 2 | `gemv_q4k_moe` |
| `wq_off, ws_off, aq_off, asc_off, cols, out_off, rows, accumulate` | 1 | `gemv_q8_0` |
| `wq_off, out_off, cols, rows, accumulate, ws_off, _b` | 1 | `gemv_q6k` |
| `wq_off, ws_off, out_off, aq_off, asc_off, cols, rows, ostride` | 2 | `gemm_q8_0` |

**Toto je najnebezpečnejšie miesto celého ABI.** Konkrétny incident
(`TODO.md §5.3` bug #1): `gemv_q4k_moe` mal `cols` na indexe 2, host posielal
`cols` na index 1 → jadro čítalo `out_off` ako `cols` a model generoval
„ouisouis…". Odhalilo sa to až po troch hodinách, lebo kompilátor nič neoverí.

Ďalšia pasca: **`ws_off` (offset škál) je raz na indexe 1, raz na 5, raz na 6** —
podľa toho, či je forma natívna (škály v bloku) alebo SoA (škály mimo bloku).

### 2.1 Význam jednotlivých polí (kanonicky)

| pole | jednotka | význam |
|---|---|---|
| `wq_off` | uvec4 | offset prvého bloku váh v rámci blobu (pred chunkovaním) |
| `ws_off` | f16 | offset škál váh v `ws_` (len keď `scale_outside`) |
| `aq_off` | uvec4 | offset kvantovanej aktivácie (int8; 16 hodnôt = 1 uvec4) |
| `asc_off` | f16 | offset škál aktivácie (1 na 32 hodnôt) |
| `cols` | hodnoty | K (šírka matice), násobok 256 pre natívne formáty |
| `rows` | hodnoty | N (počet výstupných riadkov), niekedy s `rows_mul = n_expert` |
| `out_off` | float | offset výstupu v `act_` |
| `ostride` | float | vzdialenosť výstupných riadkov (batch) |
| `accumulate`/`flags` | bitová maska | viď §5 |
| `nslot`, `stride` | počet, uvec4 | MoE: počet aktívnych expertov, vzdialenosť expertov |

---

## 3. Grid a veľkosť workgroup

Predpoklady, na ktorých stoja všetky GEMV jadrá:

| vec | hodnota | kde sa to láme |
|---|---|---|
| subgroup (wave) | **64** (RDNA3) | `lane = gl_SubgroupInvocationID`, `wave = gl_SubgroupID` |
| workgroup | 256 = 4 wave | 4 riadky na workgroup |
| GEMV grid | `(rows + 3) / 4` | 1 wave = 1 výstupný riadok |
| GEMM grid | `(rows + 7) / 8` | 8 riadkov na workgroup, M v `dyn[4]` |
| MoE batch grid | `(M, (rows+3)/4)` | **x = token, y = riadok** (poradie je výkonové!) |
| `cols` GEMV | násobok 1024 (Q8_0) / 2048 (Q4_K) | menšie `cols` potrebuje guard (bug #5) |

> Pozor: `gemv_q8_0` pôvodne **nemal** bounds-check a pre `cols = 768` (MoE down)
> čítal 1024 hodnôt — teda dáta susedného experta. Guard `ci < ucols` je dnes
> v MoE variante; pri písaní nového jadra ho **vždy** pridaj.

---

## 4. Kvantované formáty: `fmt` id, blok, bajty

`fmt` je číslo, ktoré vyberá pipeline (`gemv_pipe`/`gemm_pipe`) a súčasne
hovorí, ako čítať blok. Zdroj pravdy sú **tri funkcie** (a to je problém, viď §7):

```
native_row_bytes(type)   // bajty na 256 hodnôt po repacku
native_fmt_of(type)      // ggml typ -> fmt id
fmt_row_uvec(fmt)        // uvec4 na blok (pre offsety v testoch)
```

| ggml typ | názov | fmt | blok pred | blok po | škály |
|---|---|---:|---:|---:|---|
| 12 | Q4_K | 1 | 144 | 144 | v bloku |
| 14 | Q6_K | 4 | 210 | **208** | **mimo** (f16 v `ws_`) |
| 13 | Q5_K | 2 | 176 | 176 | v bloku |
| 10 | Q2_K | 10 | 84 | 96 | v bloku |
| 16 | IQ2_XXS | 7 | 66 | 80 | v bloku |
| 17 | IQ2_XS | 8 | 74 | 96 | v bloku |
| 22 | IQ2_S | 9 | 82 | 96 | v bloku |
| 18 | IQ3_XXS | 6 | 98 | 128 | v bloku |
| 21 | IQ3_S | 3 | 110 | 128 | v bloku |
| 23 | IQ4_XS | 5 | 136 | 144 | v bloku |
| 19 | IQ1_S | 11 | 50 | 64 | v bloku |
| 29 | IQ1_M | 12 | 56 | 80 | v bloku |
| 8 | Q8_0 | 0 | 34 | 32 + 2 | **mimo** (SoA) |

„Repack" = len preusporiadanie/zarovnanie bajtov v bloku. **Hodnoty sa
neprepočítavajú** (dôkaz: `--selftest` po riadkoch, `worst rel 0.00e+00`).

---

## 5. Aktivácia: tri paralelné polia (a ich jednotky!)

Toto je druhá najčastejšia príčina chýb — **jednotky sa pomýlili trikrát**:

| pole | jednotka | obsah |
|---|---|---|
| `aq[]` | 1 uvec4 = **16** int8 | kvantované hodnoty, blok 32 hodnôt = 2 uvec4 |
| `asc[]` | 1 f16 na **32** hodnôt | škála bloku (amax/127) |
| `asum[]` | 1 int na **16** hodnôt | blokový súčet pre trik Q4_K: `Σ(q·a) = d·s·dot − dmin·m·Σa` |

Indexovanie pri reze (MoE): `aqo = slot * (cols/16)` (uvec4), `asco = slot *
(cols/32)` (f16), `asumo = slot * (cols/16)` (int) — **všetky tri rôzne**.
Bug #9 vznikol tak, že `asum` dostal `/32` a offset sa počítal dvakrát.

### 5.1 `flags` v MoE jadrách (bitová maska — dnes)

| bit | význam | poznámka |
|---:|---|---|
| 0 | pripočítaj (`+=`) namiesto prepisu | down projekcia |
| 1 | aktivácia je po slotoch (`aqo = slot*...`) | down |
| 2 | výstup po slotoch (gate/up) | gate/up |
| 3 | vynásob routing váhou | **len down** (silu je nelineárne) |
| 4 | slot = `grid.y` (jeden dispatch, 8 rezov) | experiment, spomalil |
| 5 | jeden slot, index v `nslot` | experiment, spomalil |

Volanie dnes vyzerá `moe_gemv(..., 11u, ...)` — čitateľ nevidí, čo 11 znamená.
Cieľ: `enum class MoeMode` (§7).

---

## 6. `dyn` — runtime „poštová schránka" (magické indexy)

| index | význam |
|---:|---|
| `dyn[0]` | pozícia (RoPE, KV cache) |
| `dyn[1]` | `n_kv` po tomto chunku (prefill) |
| `dyn[2]` | rezervované |
| `dyn[3]` | riadok posledného tokenu v chunku (prefill head) |
| `dyn[4]` | počet platných riadkov v chunku (`M` pre batch jadrá) |
| `dyn[5]` | `kv_slot` (MTP) |
| `dyn[8]` | argmax tokenu (zapíše `argmax`) |
| `dyn[16 + 2*slot]` | MoE (decode): index experta, `slot` = 0..k-1 |
| `dyn[16 + 2*slot + 1]` | MoE (decode): routing váha (float bity) |
| `dyn[16 + 2*(tok*k+slot)]` | MoE (prefill): index experta pre token `tok` |
| `dyn[16 + 2*(tok*k+slot) + 1]` | MoE (prefill): routing váha |

**Od 2026-10-28 je rozloženie pre decode aj prefill rovnaké (interleaved)** — predtým
mal decode dva bloky (indexy 16..23, váhy 24..31), čo sa rozbilo pri `k > 8`.
S interleaved layoutom je kapacita `dyn` 8 KiB = 2048 u32 → pre decode `k ≤ 16`
(16 + 2·16 = 48) a pre prefill `M·k ≤ 1008`. Toto je príklad „jedného miesta
pravdy": jeden layout, obe cesty, žiadne prekvapenie pri zmene `k`.

Buffer má dnes **8 KiB** (host-visible). Bug #2: pri 64 B routing prepisoval
iné polia a model ticho generoval smeti. Kapacitu treba **hlíadať pri zmene
`k` alebo `M`** (viď `docs/ARCHITECTURE.md §5.5` — cieľom je typovaný
`MoeSlots`, nie magické indexy).

---

## 7. ABI v2 (návrh, súčasť fázy F1)

Cieľ: **jeden struct na triedu kernelov**, generovaný do C++ aj GLSL, aby sa
poradie polí nemohlo rozísť.

```cpp
// kernel_abi.h  (zdroj pravdy; tools/gen_abi.py z neho robí kernel_abi.glsl)
struct alignas(16) MatVecArgs {
    uint64_t w_addr;   // buffer device address váh
    uint32_t cols;     // K
    uint32_t rows;     // N
    uint32_t out;      // float offset
    uint32_t wscale;   // f16 offset (0 = škály v bloku)
    uint32_t aq;       // uvec4 offset
    uint32_t asc;      // f16 offset
    uint32_t mode;     // MatVecMode (enum, nie bitmask)
    uint32_t aux;      // expert index / stride
};
static_assert(sizeof(MatVecArgs) == 48, "push constant layout changed");
```

```cpp
enum class MatVecMode : uint32_t {
    Plain        = 0,  // M=1, jeden výstup
    PlainAccum   = 1,  // += (reziduál)
    MoeGateUp    = 2,  // 8 slotov -> 8 výstupných rezov, bez váhy
    MoeDown      = 3,  // 8 slotov -> akumulácia s routing váhou
    MoeGateUpGrid= 4,  // ako 2, ale slot = grid.y (experiment)
};
```

GLSL strana sa generuje:

```glsl
// kernel_abi.glsl  (auto-generated, needitovať!)
layout(push_constant) uniform PC {
    uint64_t w_addr;
    uint   cols, rows, out, wscale, aq, asc, mode, aux;
} pc;
```

Kontrola: `tools/gen_abi.py` vygeneruje aj `_Static_assert` ekvivalenty pre
`sizeof` a offsety (`offsetof`), takže pri zmene štruktúry build zlyhá, kým sa
neupraví aj GLSL.

### 7.1 Migrácia (bez rizika)

1. Pridať `MatVecArgs` a `kernel_abi.glsl` **vedľa** existujúcich jadier.
2. Prepnúť jednu rodinu (napr. `gemv_q4k` + `gemv_q6k`) a porovnať
   `--selftest` + `--test-prefill` (musí byť rel 0.0) + decode t/s.
3. Po zelenom prepnúť zvyšok mechanicky (rovnaký struct, rovnaké poradie).
4. Zmazať staré layouty a `fmt`-switch nahradiť tabuľkou `QuantFormat`.

**Pravidlo:** každá zmena ABI musí prejsť cez `--selftest-all` (F0), inak sa
vráti — presne tie chyby, ktoré ABI spôsobilo, sa inak vrátia.
