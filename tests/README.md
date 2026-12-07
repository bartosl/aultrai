# aultrai — regresná brána (fáza F0)

Skript `tools/gate.ps1` je **jediné miesto, kde sa rozhoduje, či je zmena OK**.
Bez neho sa architektonický refaktor nedá robiť bezpečne (každá fáza
`docs/ARCHITECTURE.md §7` má túto bránu).

## Čo kontroluje

| krok | čo overuje | prečo |
|---|---|---|
| `selftest` | každý riadok váh proti referenčnému dequantu | odhalí zlý repack / ABI / offset |
| `test-prefill` | batched prefill vs token-by-token = **rel 0.0** | odhalí duplicitu dvoch grafov (`TODO.md §5.1`) |
| `golden` | prvých 8 tokenov pri `--temp 0` (uložené v `tests/golden/`) | odhalí tichú zmenu čísel (routing, škály) |
| `perf` | decode t/s v tolerancii ±10 % voči `tests/perf.txt` | odhalí regresiu výkonu |

## Použitie

```powershell
pwsh tools/gate.ps1                 # všetky modely z tabuľky
pwsh tools/gate.ps1 -Only moe       # len 30B-A3B MoE
pwsh tools/gate.ps1 -UpdateGolden   # prepíše golden súbory (POZOR: len po review!)
pwsh tools/gate.ps1 -UpdatePerf     # prepíše perf baseline
```

Exit kód: `0` = všetko prešlo, `1` = aspoň jedna kontrola zlyhala.

## Baselines

* `tests/golden/<nazov>.txt` — prvých 8 tokenov (text) pre fixný prompt a `--temp 0`.
* `tests/perf.txt` — `nazov decode_tps prefill_tps` (referenčné čísla z 2026-10-28).

**Golden sa neaktualizuje len preto, že sa zmenil výstup.** Ak sa zmení, musí
sa v PR/commite vysvetliť prečo (iné kvantovanie, oprava chyby, …). Presne to
je mechanizmus, ktorý dnes chýba — a preto sa chyby ako „routing váha na
nelineárnom silu" dali nájsť len ručne.

## Známe výnimky (expected-fail)

| model | výnimka | dôvod |
|---|---|---|
| 27B IQ2_S | `test-prefill` | otvorená chyba `TODO.md §5.1` (divergencia na vrstve 7) |
| 27B IQ3_S | `test-prefill` | tá istá chyba (rel 2,6e-01) |
| všetky | `selftest` riadky `fmt 0` pre rekvantizované tenzory | test porovnáva s pôvodným typom z GGUF (`TODO.md §5.4`) |

Skript tieto výnimky **nevypína** — vypíše ich ako `EXPECTED-FAIL`, aby bolo
vidieť, že existujú a že sa nezhoršili.
