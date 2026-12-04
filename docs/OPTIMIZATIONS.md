# OPTIMIZATIONS - merane podkladane menu per subor / kernel (2026-11-01)

Metoda: `tests/vk` (realny VkCtx + produkene tvary, GB/s a ns/dispatch),
`tests/micro` (CPU ns/op), `--profile` (per-dispatch ms na Distill pp512 - od
dneska aj route_b/sort_b), sekvencne modelove A/B. Kazde cislo je namerane na
produkte; ziadne odhady.

Stav: prefill pp512 155 -> **215-230 t/s** (q4k MoE down cez coopmat cmz,
commit 2b19f6c), **2026-11-02: m8b default -> 224-225 t/s** (+4.9 % over the
old m8 arm, see §8). Teplotny rozptyl toho isteho binarny az +-7% -> vzdy 3 behy
+ kontrolny run. Decode: 21.3 t/s - dispatch-bound (~1000 dispatchov/token
x ~47 us; ladenie jednotlivych kernelov decode nezrychli, kym klesne pocet
dispatchov).

## 0. Lekcie tohto cyklu (platia pre dalsie ladenie - NEOPAKOVAT)

1. **Micro tvary musia byt produkene.** NC=64 expertov ukazalo GU cmz rychlejsie
   ako m8; model s 256 expertmi ukazuje OPACNE. => fixnute: NC=256 staticky blob.
1b. **Distribucia routingu tiez.** Uniformny cnt=16 skryval cenu barrierov za
   hot expertov (produkcia 60-128 entry/expert!). Po HOT-skew v build_chain
   (polovica slotov do 16 hot expertov) micro sedelo na vysledok GU arm.
2. **Nikdy nedvat 20GB enginy naraz** a needitovat zdrojak počas buildu -
   kontaminovane cisla (39-144 t/s "regresia") boli presne tento pripad.
2b. **Termicky drift >= 8% po hodine benchov.** A/B musi byt sekvacne s
   kontrolnym runom (X, Y, X); absolutne t/s mimo tejto rady nie su
   porovnatelne. M8B model-A/B bolo takto nejednoznacne (profile riadky
   rychlejsie, total v driftu) -> arm ostava env-gated, domysliť chladene
   back-to-back meranie.
3. **L2 zaze weight re-passes.** gemm_f16_cm128 (BM 128 = polovicne priechody
   vah) je na mikre POMALSIE (3.17 vs 2.74 ms) - paralelizmus > bytes pri
   f16 coopmat. Docemente-verified dead-end; dalsi pokus na dense musi byt
   q4k-coopmat priamo (1x bytes, nie 2.8x expando).
4. **rmsnorm rodina: redukcne triky opatrne.** LDS-tree namiesto width-64
   subgroupAdd vyzeral na M=4 micro vyborne, na M=512 produkte bol POMALSIE
   (2479 vs 2232 ms) - revert. Dnes je rmsnorm pri M=512 na 29.5 GB/s
   (~70% stropu), podiel 15/2261 ms -> uz sa neobra.
5. **quantize_q8_0 vs CPU quantize_row_q8: 1 tie z 1M hodnot** (GLSL
   round = polovica od nuly, lrintf = polovica na parne) - test toleruje
   +-1 LSB, kernel sa nemeni (zhoduje sa s produkcnou cestou).
6. **"Default ON" musi byt na DVOH miestach.** 2026-11-02: `dn_m8wd` mal
   pipeline vytvoreny defaultne (pipes.cpp), ale vetva v graph_pre_moe.cpp
   stale vyzadovala `getenv("AULTRAI_MOE_DN_M8WD")` -> kernel sa NIKDY
   nespustil a profil ukazoval stary `q4k cm down` (351 ms). Preto sa kazdy
   default prepina ako dvojica (vytvorenie pipeline + dispatch podmienka)
   a overuje **profilom**, nie t/s: novy label v `[prof]` je jediny dokaz,
   ze cesta je naozaj zapnuta. Escape je `getenv("AULTRAI_MOE_NO_<X>")`.

## 1. DIery v prefille (rozpocet na 450 t/s = 1137 ms/kusok)

| porcia (ms/chunk) | byte-strop | priestor | akcia |
|---|---|---|---|
| MoE GU `moe_gemm_q4k_m8` **621** | 12.4 GB = 275 ms @45 GB/s | 2.3x | HOT-SKEW micro: `moe_gemm_q4k_m8b` (LDS stage aq 21KB) **6.18 vs 8.57 ms**, bit-identicke - model A/B nejasne (drift), ceká na chladeny run pred default-on |
| dense `gemm_f16_cm` **494+91** | f16 expando = 2.8x bytes, BM=64 -> 8 passov vah | - | BM128 arm MERANE POMALSIE (L2 absorbuje re-passy, vid lekcia 3) => jediny realny smer: q4k-coopmat priamo (1 pass, /2.8 bytes) - vlna 3 |
| MoE DN q4k `cmz` **345** | ~4 GB = 88 ms | 2-4x | **FIXNUTE 2026-11-01:** flat (expert,tile) worklist v sort_b -> ziadne empty z-tiles (micro Z_COST bola 19.6% launch-dan); `moe_dn_cmz_scale` 17.6 ms so skew |
| MoE DN q6k `cm` **228** | ~5 GB | ok (90% stropu) | - |
| ssm scan+conv+norm **170** | ? | ? | `ssm_scan` micro ARM HOT (53. kernels, hlava production 32/hd128/nk16, xor-tree CPU zrkadlo, green) - 7.27 ms/call; dalsie: conv+norm arm + porovnat s produkcnou 4.8 ms/layer |
| attn **35**, route_b+sort_b+quant+rms+cvt **~130** | - | ok | - |

Plan na 450: GU LDS-aq (-250) + dense BM128 (-250) + DN z-tile (-150)
=> ~1550 ms = 330 t/s; q4k-coopmat dense (-350) + ssm => 420-480 t/s.

## 2. Decode (ciel 25 t/s, teraz 21.3 pri kratkom prompte)

- 46.9 ms/token = ~1000 dispatchov x ~47 us -> **dispatch/barrier je strop**.
  JEDINY smer: viac fused. Kandidati: rope+kv_store (spolocny zapis riadku),
  dalsi scatter za rms_q8; swiglu+quant uz fuzovane? (overit v graph_seq).
- MTP/špekulácia: engine vie nextn draft, ale LEN z toho istého GGUF. V
  models/ je **mtp-Qwen_Qwen3.6-35B-A3B-Q4_0.gguf (1.1 GB) = externy nextn
  draft pre 35B-A3B rodinu** (rovnaky hidden 2048 ako Distill) -> external
  nextn draft = jedina velka sansa na vyssi decode ("1 draft pass na 15
  tokenov" miesto 15x) bez boja s dispatch-stropom. Praca: nacist blk.nextn
  z external file (tensor mapping), overit akceptacnu mieru; pri >50% mera.
- gemv rodina je NA strope: q4k 50 GB/s, q8 75, q6k 62 (micro, M=1 produkcny
  tvar). Vahy sa citaju 1x -> nie je co vytlacat, len menej dispatchov.

## 3. CPU vrstva (tests/micro riadky, ns/op)

| subor | merane | poznamka / optimalizacia |
|---|---|---|
| `server/json.cpp` | parse 14.3 us / 4.2 KB tielo; get 1.4 ns; traverse 303 ns/strom | 1 parse per request - pri 20 t/s zanedbatelne; linearny obj-skan staci (323 nodes), hash az pri >1k klicov |
| `server/tools.cpp` | render_xml 5.2 us; parse_call 267 ns | render 1x/request - ok |
| `server/v1_trace.cpp` | off-path 1.9 ns/volanie | getenv raz pri load (fix 2026-10-31) - ok |
| `model/quant.cpp` | q8_row 10.4 us/2048; dq_q4k 1.7 us/2048; dq_q6k ~2.3 us | **T1 priorita pre cold start**: quantize_row_q8 (F32->Q8 repack) je 1-thread - thread-pool pri loadu (dnes 24 s vs llama 4.6 s). Q4_K native = copy, ten je ok |
| `server/gen.cpp` + routes | (unit wave 2) | sse/mock sink; holdback pri velkych deltach |

## 4. Pokrywka kernelov - audit

`python tools/check_kernel_coverage.py` (napojene v run_all T0): kazdy `.comp`
musi byt registrovany + dispatchovany + (micro pripad ALBO EXEMPT s dovodom -
bench/debug shadery a iq*/n2/batch rodiny maju T2 selftest parity na modeloch,
ktore ich pouzivaju). Zoznam EXEMPT + wave-2 plan je v skripte.

## 5. CPU unit testy per subor - wave 2 (tentocykus nestihol)

Funkcne testy mock-vstup/ocakavany-vystup + cas + RSS: tokenizer (BPE + chat
template byte-golden na Qwen3-0.6B), gguf (parse + error vetvy), sampling
(`Engine::sample_row` je CPU-cista, overene - testovatelna na zasobniku),
config (arch detekcia z KV mapy), models (inspect_model na 0.6B), web (cache +
html_to_text offline vetva), cli (fmt_bytes), gen (ctx_check/metrics_json/sse
mock sink). Ucel: lacne ladenie TTFT/cold-start mimo GPU.

## 6. Subory vedomé mimo micro (nie su meritel'ne bez modelu)

`weights.cpp`, `graph*.cpp`, `runtime.cpp`, `vk_ctx.cpp`, `pipes.cpp`,
`mtp.cpp`, `main.cpp`, `server*.cpp`, `routes*.cpp` - jejich test = T2
selftest + `--profile` delty + gate + test_api (T1). Samostatne unit binarky
by boli maketa, nie meranie.

## 7. Datove typy / I/O pravidla (uplatnovat pri dalsom kodeni)

1. Offsety v PC su v **unitoch daneho bindra** (wq=uvec4=bytes/16, ws=f16,
   act=float) - KERNEL_ABI §2; iny rozmer => 16x posun a tichy garbage.
2. Subgroup redukcia pri width 64 na RDNA3 = LDS emulacia; na velkych gridoch
   to NIE je automaticky horsie nez LDS strom (vid lekcia 0.3) - menit len so
   model-meranim.
3. Q6_K SoA scale (210->208 B blok + d do ws_) usetri 1 nabo/load - pri
   novych formatoch robit to iste.
4. KV layout `[layer][kvh][ctx][hd]` f16 ctx-major: decode rata 1 koherentny
   riadok na lane; prehoz na hd-major by zvysil nekoherencie 8x - nemenit bez
   merania.
5. Act arena s pevnymi offsetmi = 1 buffer 1 bind, ziadne dynamicke alokacie
   v grafe. Drzat.

## 8. 2026-11-02 — m8b default (merane, nie odhad)

Metodika: `bench/prefill_arm_ab.ps1` — 5 kol, striedave poradie, 8 behov/arm,
steady = median poslednych 3. Prvy proces po idle je o ~12 % pomalsi (studena
cache + clock ramp), preto sa zahrievacie behy zahadzuju.

| arm | steady t/s | parova delta | verdikt |
|---|---:|---:|---|
| base (m8, stary default) | 203,9 · 203,8 · 200,5 · 199,5 · 194,9 | - | referencia |
| **m8b** | 219,9 · 210,4 · 220,5 · 213,4 · 204,1 | **+4,7 ... +10,0 %** | **WIN, default ON** |
| bm128 (F16_BM128) | 213,2 (2 kola) | -4,7 % median | LOSS, zostava OFF |
| both (m8b+bm128) | 223,4 | -1,6 % | zahodene (kombinacia skodi) |

Po prepnuti defaultu (pipes.cpp) overene novym buildom: base 213,2/210,9/215,4
vs no_m8b 202,9/202,7/201,8 -> **+4,9 %**. Finalny pp512 beh: 224-225 t/s.

### 2026-11-02 (2. vlna) — fresh profil + wide-row GU

**Profil prefillu (KAT-Ornith-HERO, pp512, 2 behy):** 2420 ms kernel z 2522 ms
wall — **žiadna skrytá réžia**, starý „600 ms neúčtovaných" bol artefakt
neúplného zoznamu labelov. Reálne buckety na chunk:

| bucket | ms | podiel |
|---|---:|---:|
| dense (`gemm f16 cm` 623 + `q4k/q6k f16` 131) | 754 | 31 % |
| MoE gate+up | 564 | 23 % |
| **MoE down** (`q4k cm down` 365 + `cm down` 245) | **610** | **25 %** |
| SSM (scan+conv+norm) | 268 | 11 % |
| attention | 37 | 2 % |
| zvyšok (quantize 28, dn sum 28, rmsnorm 19, swiglu 17, cvt 12, …) | ~180 | 8 % |

Dôsledok: down je **horší bucket než gate/up** (0,28 vs 0,61 TMAC/s) a beží na
coopmat f16 ceste. Ďalšia práca ide tam, nie do réžie.

**Wide-row GU (`moe_gemm_q4k_m8w*`)**: m8b má jednu workgroup na 16-riadkový
tile a pre každý tile znovu načíta celý aktivačný blok; pri rows=512 je to 32
tile-ov na experta, teda 1,34 MB aktivačných čítaní proti 590 KB váh. Kernel
drží NLANE pruhov na riadok (NROW = 256/NLANE riadkov/wg), takže register budget
zostáva 16 akumulátorov na pruh a mení sa len delenie K.

Interleaved mikro A/B (9 kôl, vyhodené 2 zahrievacie, medián):

| arm | ms | vs m8b |
|---|---:|---:|
| m8b (16 riadkov) | 6,26 | — |
| m8w4 (64) | 6,05 | −3 % |
| m8w2 (128) | 5,11 | −18 % |
| **m8w1 (256)** | **4,87** | **−22 %** |

Ablácia (rovnaký beh, m8w2): bez LDS čítaní 6,02 (LDS nie je bottleneck), bez
dp4a 4,09 (dp4a ~1,1 ms), **bez globálnych váh 3,02** → váhy stoja ~2,1 ms
(151 MB / ~71 GB/s) a s výpočtom sa **neprekrývajú**. Hoistenie 9 slov
superbloku dopredu nepomohlo (5,225 vs 5,244) → nejde o latenciu, ale o
šírku pásma. Produkčne za `AULTRAI_MOE_M8W=1` (pipes.cpp / graph_pre_moe.cpp,
gy = nfe/256, guard nfe%256 && E%1024).

### 2026-11-02 (3. vlna) — wide-row MoE down: +12 % na modeli

**Myšlienka:** m8b/`cmz` držia jednu workgroup na 16-riadkový tile, takže celý
aktivačný blok sa načíta raz na tile. Pri `rows=512` (GU) je to 32 tile-ov na
experta a pri `rows=2048` (DN) až 128 — aktivačné čítania prevýšia váhy 2,3×.
Kernel preto drží **NLANE pruhov na riadok** (NROW = 256/NLANE riadkov/wg);
register budget zostáva 16 akumulátorov na pruh, mení sa len delenie K.

Mikro (interleaved, medián, rovnaký beh):

| kernel | tvar | ms | vs referencia |
|---|---|---:|---:|
| `moe_gemm_q4k_m8b` | GU 512x2048 | 6,26 | — |
| `moe_gemm_q4k_m8w1` | GU 512x2048, 256 riadkov | **4,87** | **−22 %** |
| `moe_gemm_q4k_cmz` | DN 2048x512 | 18,41 | — |
| `moe_gemm_q4k_m8wd` | DN 2048x512, 256 riadkov | **6,39** | **−65 % (2,88×)** |

Ablácia (m8w2): bez LDS 6,02 (LDS nie je bottleneck), bez dp4a 4,09, **bez
globálnych váh 3,02** → váhy stoja ~2,1 ms (151 MB ≈ 71 GB/s) a s výpočtom sa
neprekrývajú. Hoistenie 9 slov superbloku nepomohlo (5,225 vs 5,244) → je to
šírka pásma, nie latencia.

Model A/B (`prefill_arm_ab.ps1`, 4 kolá, pp512, paired):

| arm | steady t/s | vs base | po kolách |
|---|---:|---:|---|
| base (m8b + cmz down) | 203,9 | — | — |
| m8w (GU) | 208,3 | +2,1 % | +0,5 / +5,4 / +9,0 / +1,4 |
| **dn_m8wd (down)** | **228,7** | **+12,1 %** | +11,9 / +13,5 / +18,6 / +10,7 |

Profil s `dn_m8wd`: `pre moe m8wd down` 4,3–6,2 ms namiesto 11–14,5 ms, celkový
kernel time chunku **2420 → 2202 ms**. Oba wide-row kernely sú **default ON**;
escape `AULTRAI_MOE_NO_M8W=1` / `AULTRAI_MOE_NO_DN_M8WD=1`.

**Zamietnuté: `moe_gemm_q6k_m8wd`** (Q6_K polovica downu, 245 ms). Správny
(ok=1), ale **69,5 vs 10,6 ms** — per-lane sekvenčné prechádzanie 16 blokov
superbloku vydá 32 globálnych loadov na superblok namiesto 9 (každý load = 64
nekoa­lesovaných 16 B kúskov, krok 832 B). `[[dont_unroll]]` nepomohol, žiadne
spilly (148 OpLoad, 0 Function vars). Q6_K zostáva na `moe_gemm_q6k_cm`.

**Dense (2048x2048x512, M=512) — čo nepomohlo:** `gemm_f16_cm32` (BN 64->32,
pracovná sada 8 token-tile-ov 1 MB namiesto 2 MB) je **3,54 vs 2,87 ms
(+23 %)**; teória "L2 thrashing" neplatí, menší tile len zvýši režiu.
`gemm_f16_cm128` (BM=128) dáva v mikre **2,54 vs 2,87 ms (-11,3 %)** a je
korektný, ale na modeli **prehráva -5,1 %** (4 kolá, jednohlasne: -0,2 / -3,2 /
-7,3 / -3,7). Verdikt z 2026-10-31 teda platí: veľké BM vyprázdni grid pri
malých dense tvaroch. Dense zostáva na BM=64.

**Malé LDS pre GU (`moe_gemm_q4k_m8ws`, NW 64->32 = 10,5 KB -> 6 wg/CU):**
3,87 vs 3,75 ms pre m8w1 (+3 %) — obsadenosť nie je limiter GU. Pre DN je
identický s m8wd (3,811 vs 3,815 ms), takže zostáva len m8wd.

**Q6_K down: mikro hovorí `m8`, model hovorí `cm` — vyhráva model.** (pôvodný
záver "m8 je o 11 % rýchlejší" z 6/6 mikro behov neplatí pre produkciu, viď
nižšie).

**Q6_K down: mikro hovorí `m8`, model hovorí `cm` — vyhráva model.** 6/6
interleaved mikro behov dalo `m8` 8,94 vs `cm` 10,04 ms (-11 %), ale **model**
so skew routingom dal pre 20 q6k vrstiev 292 ms (`m8`) vs ~184 ms (`cm` po
prepočte na rovnaký stav stroja). Dôvod: `cm` streamuje experta raz, kým `m8`
ho znovu číta po 16-entry blokoch a produkčný routing je šikmý (hot experti
60-128 entry). Mikro má NC=128 -> 32 entry/expert, čo ten rozdiel skryje.
`m8` zostáva opt-in (`AULTRAI_MOE_DN_M8=1`). **Lekcia: pri skewed routingu
rozhoduje modelový profil, nie mikro s inou distribúciou.**

**SSM: `ssm_qknorm` pre-pass (default ON).** `ssm_scan` (233 ms) počítal L2
normy q/k vo vnútri token-loopu, ale jedna workgroup vlastní len 4 zo 128
stavových stĺpcov hlavy -> 32 wg na hlavu počíta tie isté dve normy 32x
(2x reduce32 = 10 shuffles + 8 mul + 2 inversesqrt na token na wg). Nový
kernel ich zloží do conv výstupu raz na (token, k-head) a scan ich len načíta
(`pc.nk` bit 17 = pre-scaled). Escape `AULTRAI_NO_SSM_QKNORM=1`.

### Zamietnute v tej istej vlne

- **m8b24** (24 tokenov/blok, LDS 32 256 B): spravne, ale +45 % pomalsie
  (8,58 vs 5,92 ms). 32 KiB/workgroup znizi obsadenost z 3 na 2 wg/CU.
  Kernel aj host wiring odstranene; lekcia: LDS <= ~21 KiB.
- **q6k down m8**: nove mikro prípady `moe_dn_q6k_cm_scale` /
  `moe_dn_q6k_m8_scale` -> 10,0-10,6 ms obe, rozdiel v sume. `AULTRAI_MOE_DN_M8`
  zostava OFF.
- **2D dp4a mmq (`moe_gemm_q4k_mm`)**: 32x32x256, 15,4 KB LDS, 2x2 register
  tile. Spravne, ale 7,32 vs 6,09 ms (+20 %) po paddingu, token-major live
  sete a `dont_unroll`. Per-lane dp4a pocet je rovnaky ako m8b -> **dp4a je
  issue-bound**, tiling nepomaha. m8b8 (8 tokenov, 10,5 KB) +1,9 % = sum.
  Oba kernely odstranene; dalsi smer je int8 coopmat (mmq_cm1_int).

### Dalsi krok (poradie, po 3. vlne 2026-11-02)

1. **`ssm_scan` (236 ms)**: q/k normy sa rataju 32x redundantne (32 wg/hlava);
   pre-pas `ssm_qk_norm` + scan bez 2 z 3 redukcii. Odhad -60 ms.
2. **MoE down Q6_K (245 ms)**: wide-row s 1 pruhom na riadok je mrtvy (viac
   nekoa­lesovaných loadov). Skúsiť 2-4 pruhy na riadok (128/64 riadkov/wg).
3. **GU 564 -> ~370 ms**: zvyšok je výpočet (3,0 ms z 3,75 v mikre), váhy sa
   neprekrývajú. Ďalšia páka by bolo prekrytie loadov s výpočtom
   (double-buffer váh) — vyžaduje +36 registrov, riziko poklesu obsadenosti.
4. Dense (754 ms) drží 1,04 TMAC/s pri zmeranom coopmat strope 2,13; BM=128 aj
   BN=32 zmerané a zamietnuté, ďalší krok by musel zmeniť tvar dlaždice
   súčasne s prekrytím (BM=64/BN=64 s 2 token-tile-mi na wg).
