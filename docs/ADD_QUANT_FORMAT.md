# Playbook: pridanie nového kvantizačného formátu

Tento dokument má dve časti: **ako to funguje dnes** (13 dotykových miest —
overené pri pridávaní Q6_K, 2026-10-27) a **ako to má fungovať po refaktore
fázy F1/F5** (3 dotykové miesta).

Referencia: `docs/KERNEL_ABI.md` (ABI, formáty, jednotky), `TODO.md §2`
(zoznam podporovaných formátov a ich blokov).

---

## 0. Požiadavky na formát (musí platiť, inak ho nemožno pridať natívne)

1. Blok = **256 hodnôt** (`cols % 256 == 0`), inak sa formát uloží ako Q8_0.
2. Repacknutý blok = **násobok 16 bajtov** (adresovanie ide po `uvec4`).
3. Riadok = `(cols/256) * block_bytes` a musí byť násobok 16.
4. Dequant musí byť dostupný v llama.cpp (`ggml_get_type_traits(type)->to_float`)
   — používa sa ako **nezávislá referencia** v `--selftest`.
5. Ak sú škály mimo bloku (ako Q6_K), musia sa zmestiť do `ws_` a ich počet
   musí byť `(cols/256)` na riadok (f16).

---

## 1. Dnes: 13 dotykových miest

V poradí, v akom ich treba urobiť (takto vznikol Q6_K):

| # | súbor | čo | poznámka |
|---:|---|---|---|
| 1 | `src/model.cpp` | `native_row_bytes(type)` — nový `case` s bajtmi po repacku | napr. Q6_K: 210 → **208** |
| 2 | `src/model.cpp` | `native_fmt_of(type)` — nové `fmt` id | Q6_K = **4** |
| 3 | `src/model.cpp` | `fmt_row_uvec(fmt)` — počet `uvec4` na blok | Q6_K = 13 (208/16) |
| 4 | `src/model.cpp` | `alloc_buffers()` → `add()` — účtovanie `q8_bytes` (a `s_bytes`, ak sú škály mimo bloku) | Q6_K: `+rows*(cols/256)*2` |
| 5 | `src/model.cpp` | `append_q8()` — repack bloku (dnes `if/else` reťazec) | Q6_K: 208 B copy + `d` do `ws_` |
| 6 | `src/vk/kernels/` | `gemv_<fmt>.comp` — skopírovať najbližší formát | ~150 r. |
| 7 | `src/vk/kernels/` | `gemm_<fmt>.comp` (+ `_n2` úzky variant pre M=2) | ~250 r. |
| 8 | `src/vk/kernels/` | ak sa formát použije v MoE: `gemv_<fmt>_moe.comp` a `_b` variant | ďalšie 2 kópie |
| 9 | `src/model.h` | členy `p_gemv_<fmt>_`, `p_gemm_<fmt>_` | |
| 10 | `src/model.cpp` | `create_pipelines()` — `make_pipeline("<name>", 32)` | |
| 11 | `src/model.cpp` | `gemv_pipe()` a `gemm_pipe()` — `case fmt:` | 2× |
| 12 | `src/model.cpp` | `gemv_impl()`/`gemm()` — ak sú škály mimo bloku, poslať ich offset v PC | dnes `u[5]` (Q6_K) |
| 13 | `src/model.cpp` | `selftest_full_tensor()` — mapovanie mena tenzora na offset | overenie |

Potom **povinná verifikácia** (bez nej sa to nesmie commitnúť):

```bat
:: 1) každý riadok tenzora proti llama.cpp dequantu (formát musí byť natívny)
set AULTRAI_VERIFY_TENSOR=blk.0.attn_q.weight      :: alebo iný tenzor daného typu
aultrai.exe --model <M> --selftest
:: 2) MoE expert cesta
set AULTRAI_VERIFY_MOE=41
set AULTRAI_VERIFY_TENSOR=blk.0.ffn_down_exps.weight
aultrai.exe --model <M> --selftest
:: 3) prefill vs token-by-token (musí byť rel 0.0)
aultrai.exe --model <M> --test-prefill "def fib(n): return 1"
:: 4) koherencia + rýchlosť
aultrai.exe --model <M> --gen-raw "def fib(n):" -n 48
```

**Prečo je toľko miest problém:** pri Q6_K sa stalo, že krok 12 (offset škál)
chýbal v jednej ceste (prefill hlavička) → logity −78 a nikto si to nevšimol,
kým neprišiel `--test-prefill`. Presne tomuto sa chceme vyhnúť.

---

## 2. Po refaktore (F1 + F5): 3 dotykové miesta

### 2.1 Jeden riadok v tabuľke formátov

```cpp
// src/kernel/formats.inc  (súčasť constexpr tabuľky kFormats[])
Q(14, "Q6_K", 256, 208, FmtId::Q6K, /*scale_outside=*/true,
  repack_q6k_ops, std::size(repack_q6k_ops))
```

### 2.2 Jeden `.inc` s makrami pre jadrá

```glsl
// src/kernel/formats/q6k.inc
#define FORMAT_BYTES 208
#define FORMAT_LOAD(off)      /* 3× uvec4: ql, qh, scales */
#define FORMAT_DOT(w, a)      /* 6-bit -> signed bytes -> dotPacked4x8 */
#define FORMAT_SCALE_OUTSIDE  1
```

Jadro `gemv.comp`/`gemm.comp` je jedno; varianty (`gemv_q6k`, `gemv_q6k_moe`,
`gemv_q6k_moe_b`) vzniknú z manifestu:

```toml
[[variant]]
name    = "gemv_q6k"
template= "gemv.comp"
defines = { FORMAT = "q6k", MOE = 0, BATCH = 0 }
```

### 2.3 Jeden test (golden + per-row)

Do `tests/formats.txt` stačí pridať dvojicu (typ, tenzor) a `--selftest-all`
ju vykoná pre každý model, ktorý ten typ obsahuje.

---

## 3. Známe pasce (z reálnej skúsenosti)

| pasca | ako sa prejaví | ako sa to má riešiť |
|---|---|---|
| škály **mimo bloku** | hodnoty „skoro správne", chyba rastie s dĺžkou riadku | `scale_outside` v tabuľke; offset vždy z jedného miesta |
| **6-bit magnitúdy** (Q6_K) | treba previesť `q-32` bez prenosu medzi bajtmi | trik `((q|0x80)-0x20)^0x80` (viď `gemv_q6k.comp`) |
| **per-16 škály** (Q6_K) vs per-32 (Q4_K) | `asum`/`asc` indexy sedia len pre 32 | jednotky v `KERNEL_ABI.md §5` |
| `cols < 1024` v GEMV | čítanie susedného riadku (bug #5) | guard `ci < ucols` |
| blok **nie je násobok 16** | adresovanie po `uvec4` padne | pad na 16 B pri repacku |
| referencia v self-teste | test prejde aj so zlým jadrom (bug #8) | verifier plní `aq/asc/asum` deterministickým vzorom |

---

## 4. Kedy formát **nepridávať** natívne

* Ak sa v modeloch nevyskytuje (ušetríš 3 jadrá).
* Ak je `cols % 256 != 0` pre daný tenzor — vtedy padá na Q8_0 (a je to
  správne, len to zdokumentuj v logu: `[mem] X: Q8_0 expanded from Y`).
* Ak nemá dequant v llama.cpp (nemáš referenciu → nemáš test → nemáš dôveru).
