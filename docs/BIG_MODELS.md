# Veľké modely (váhy na disku, RAM cache)

Pre modely, ktoré sa nezmestia do RAM. Engine ich vie prevádzkovať tak, že
**packed váhy zostanú v súbore na disku** a do RAM sa načítava len to, čo si
vyžiada výpočet — s voliteľným stropom `RAM cache`.

## Ako to funguje

1. Prvý štart v tomto režime zapíše vedľa modelu súbor
   `<model>.gguf.aultrai` (packed váhy, približne veľkosť modelu). Je to
   jednorazové; ďalšie štarty ho len použijú (hlavička má `ready` flag, takže
   prerušený zápis sa nikdy nepovažuje za platný cache).
2. Súbor sa namapuje (`CreateFileMapping` + `MapViewOfFile`) a po 2 GiB
   oknách sa importuje do Vulkanu cez `VK_EXT_external_memory_host`. GPU číta
   priamo stránky page cache; nič sa nekopíruje do VRAM.
3. Windows drží v RAM len stránky, ktoré sa používajú. Engine nastaví
   **memory priority = very low** a vlákno každú sekundu skontroluje pracovnú
   sadu; ak prekročí budget, zavolá `SetProcessWorkingSetSize(-1,-1)`, čím
   uvoľní málo použité (váhové) stránky do standby/pagefile. Tie sa pri ďalšom
   použití načítajú z disku.

## Ovládanie

**UI (Windows launcher):** Engine karta → *Limit RAM for AI (auto)* + *RAM
budget* v GB. `0` = polovica fyzickej RAM. Engine sa rozhodne sám:

- ak sa **packed váhy + KV + SSM stav + aktivačná aréna + scales** vmestia do
  budgetu → normálne načítanie do RAM (rýchla cesta),
- ak nie → váhy zostanú na disku a streamujú sa (pomalé, ale beží).

Zmena sa prejaví pri najbližšom štarte AI. Tlačidlo `1/2` vyplní polovicu RAM.

**CLI / server:**

```
aultrai.exe --serve --auto-memory --cache-gb 24 --model big.gguf --ctx 32768
```

- `--auto-memory` = vyššie uvedené automatické rozhodnutie.
- `--cache-gb N` budget; `0`/vynechané = polovica RAM. Samotné `--cache-gb`
  auto režim zapne (ak nie je zadané `--stream-weights`).
- `--stream-weights` (alias `--weights-on-disk`) **vynúti** streaming aj keď
  sa model vmestí — len na testovanie.
- Env: `AULTRAI_AUTO_MEMORY=1`, `AULTRAI_WEIGHT_CACHE_GB=N`
  (`AULTRAI_WEIGHT_CACHE=1` je starý spôsob, vynúti cache bez budgetu).

## Ako to robí Janas (a v čom sa líšime)

Janas drží **trvalé (dense) váhy v RAM** a **expertov streamuje z NVMe** do
explicitnej expert cache s LRU; navyše robí **read-ahead** (router ďalšej
vrstvy vyberie expertov ešte počas výpočtu aktuálnej vrstvy) a
**cache-conditional routing** (expert s nízkou váhou, ktorý by musel ísť na
disk, sa vynechá). Na 32 GB notebooku tak rozbehne 80B model.

Náš engine je jednoduchší: stránkuje **celý packed blob** a cache robí OS page
cache s budgetom. Nemáme explicitný LRU ani prefetch ani vynechávanie
expertov, takže:

- funguje to pre modely, ktoré sa do RAM nezmestia, ale **bez prefetchu** je
  prvý prechod (a každý miss) pomalý;
- kvalita výstupu sa nemení (žiadne vynechávanie expertov);
- strop je **32 GiB packed váh** (16 × 2 GiB okno; viac by vyžadovalo
  buffer_device_address alebo viac bindings v kerneloch).

Pre modely > 32 GiB by ďalší krok bol expert cache na úrovni vrstiev
(explicitné LRU + read-ahead), ako to má Janas — to je samostatná, väčšia
práca.

## Požiadavky a očakávania

- **Disk:** voľných ≈ veľkosť packed modelu (jednorazový zápis). NVMe je
  prakticky nutné; na SATA to pobeží, ale bude to veľmi pomalé.
- **RAM:** budget drží pracovnú sadu; zvyšok zostáva pre iné aplikácie.
- **Rýchlosť:** rátať so sekundami na token pri veľkých modeloch a malom
  budgete. Čím väčší `--cache-gb`, tým viac váh ostane v RAM a tým rýchlejšie.
- **Diagnostika:** `AULTRAI_TRIM_LOG=1` loguje, ako trim znižuje working set.
  Ak driver importované stránky pinuje, engine vypíše varovanie, že budget je
  len odporúčanie (v takom prípade treba windowed cache — ďalší krok).

## Overenie

1. Zastav bežiaci engine (dva 20 GB engine-y súčasne sú zakázané).
2. `aultrai.exe --auto-memory --cache-gb 24 --model <big>.gguf --ctx 4096 -n 8 --temp 0`
   — log musí povedať buď `auto: ... fit ... normal RAM load`, alebo
   `auto: ... exceed ... streaming from disk`.
3. Pri streamovaní prvý štart vypíše `big-model cache: creating …` a po
   dokončení `committed`; druhý štart `weight cache: reusing … (mmap)`.
4. `AULTRAI_TRIM_LOG=1` overí, že working set klesá pod budget.
