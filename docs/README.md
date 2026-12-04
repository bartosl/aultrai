# Dokumentácia projektu aultrai

Rozcestník. Cieľ: aby sa dalo **rýchlo zistiť, ako vec funguje**, a aby sa
**architektúra dala rozširovať bez regresií**.

## Kde začať

| chceš… | čítaj |
|---|---|
| pochopiť, ako je engine postavený (vzory, slabiny, kam ide) | [`ARCHITECTURE.md`](ARCHITECTURE.md) |
| písať alebo volať kernel (ABI, bindingy, formáty, jednotky) | [`KERNEL_ABI.md`](KERNEL_ABI.md) |
| pridať kvantizačný formát | [`ADD_QUANT_FORMAT.md`](ADD_QUANT_FORMAT.md) |
| pridať architektúru modelu | [`ADD_ARCH.md`](ADD_ARCH.md) |
| vedieť, čo je hotové / čo je rozbité / čo je mŕtva cesta | [`../TODO.md`](../TODO.md) |
| vidieť merania (hardware, baseline llama.cpp, denník) | [`../README.md`](../README.md) |

## Stav dokumentácie

| dokument | stav | poznámka |
|---|---|---|
| `ARCHITECTURE.md` | **as-is + to-be** | as-is je overené z kódu 2026-10-28; to-be je návrh (fázy F0–F6) |
| `KERNEL_ABI.md` | **as-is** + návrh ABI v2 | tabuľky sú generované z kódu (70 shaderov) |
| `ADD_QUANT_FORMAT.md` | as-is (13 miest) + cieľ (3) | overené na Q6_K |
| `ADD_ARCH.md` | as-is (12 miest) + cieľ (1 súbor) | overené na qwen3moe |
| `TODO.md` | živý dokument | aktualizovať pri každej zmene stavu |
| `README.md` | denník meraní | každý benchmark s dátumom a konfiguráciou |

## Konvencie (platia pre celý projekt)

1. **Meranie pred tvrdením.** Každá zmena výkonu musí mať číslo
   (`--bench-prefill`, `--profile`, `--selftest`), nie odhad.
2. **Test, ktorý pred opravou zlyhá.** Inak netestuje nič (viď `TODO.md §5.3`
   bug #8 — verifier prechádzal so zlým jadrom).
3. **Jedno miesto pravdy.** Formát → `QuantFormat` tabuľka (F1), meno tenzora →
   `manifest()` (F4), ABI → `MatVecArgs` (F1).
4. **Žiadny nový `getenv`.** Debug prepínače patria do `DebugOptions`
   (`--debug=…`), nie do 15 rôznych env premenných.
5. **Žiadna nová magická konštanta v buffery.** Runtime stav → `RunState`,
   MoE routing → `MoeSlots`.
6. **Jadrá sa needitujú ručne.** Varianty vznikajú z `kernel/manifest.toml`
   (F5); dnes platí, že kópia jadra musí mať **rovnaký ABI** a **bounds-check**.
7. **Verifikácia prefillu je brána.** `--test-prefill` musí dať `rel 0.0`
   pre každý model; inak sa zmena necommituje.

## Diagram (skratka)

```
model arch (qwen3 / qwen35 / qwen3moe)
      │  build_layer(Graph&, Layer&, BatchShape)
      ▼
Graph IR ──(F3)──> plánovač: arena · bariéry · fúzia · profily
      │
      ▼
Kernel registry (manifest → SPIR-V, 1 ABI struct)
      │
      ▼
VkCtx: device · 2 queues · arena · descriptor array / BDA
```

Dnes sú vrstvy `model` a `graph` zliate v `Engine` (`src/model.cpp`, 3 671 r.)
a `graph` je ručne zapisovaný `VkCommandBuffer` (2×: decode + prefill).
Cieľom je ich oddeliť — dôvody a postup v [`ARCHITECTURE.md §5–§7`](ARCHITECTURE.md).
