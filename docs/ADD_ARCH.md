# Playbook: pridanie novej architektúry modelu

Cieľ: pridať podporu pre novú rodinu modelov (napr. Gemma, Llama, DeepSeek)
**bez toho, aby sa menil engine**. Dnes to znamená ~12 dotykových miest v 4
funkciách (takto pribudol `qwen3moe`, 2026-10-27), po refaktore (F4) jeden
nový súbor.

Referencia: `docs/ARCHITECTURE.md §5.3` (cieľový interface), `TODO.md §4`
(MoE ako príklad).

> **Stav 2026-10-28 (F4-lite):** prvá polovica je hotová. Architektúra sa
> *deklaruje* jedným riadkom v `kArchs[]` (capabilities: `hybrid`, `moe`,
> `shared_expert`) a engine sa potom vetví podľa `caps_`, nie podľa mena.
> Čo ešte zostáva: hook na telo vrstvy (`build_layer`), aby aj graph prestal
> vetviť podľa `cfg.n_expert` (48×). Viď §4 nižšie.

---

## 1. Dnes: čo treba upraviť

| # | miesto | čo | typická práca |
|---:|---|---|---|
| 1 | `load_config()` | povoliť `arch_` a načítať metadáta (`gi()/gd()` s defaultmi) | 10–30 riadkov |
| 2 | `load_config()` | `kind_[]` (ATTN vs SSM), odvodenie `n_layers` (MTP) | 5–10 r. |
| 3 | `src/model.h` | nové polia v `Cfg` a `Layer` (offsety, formáty, rozmery) | 5–15 r. |
| 4 | `alloc_buffers()` | nové oblasti v `act_off_` + ich veľkosti | 10–40 r. |
| 5 | `repack_weights()` | mená tenzorov + formáty (`append_q8`) + špeciálne prípady | 20–60 r. |
| 6 | `create_pipelines()` | jadrá, ktoré arch potrebuje (napr. `split_qg`, `moe_route`) | 2–5 r. |
| 7 | `build_graph()` | telo vrstvy (attention + FFN) pre decode | 50–150 r. |
| 8 | `build_prefill_graph()` | **to isté ešte raz** pre batched prefill | 50–150 r. |
| 9 | `prefill()` / `run_token()` | hooky (MTP, špeciálne stavy) | 5–20 r. |
| 10 | `src/tokenizer.cpp` | chat template (`chat_prompt`) | 10–20 r. |
| 11 | `selftest_full_tensor()` | mapovanie tenzorov pre verifier | 2–5 r. |
| 12 | `src/main.cpp` | prípadne nový prepínač | 1–5 r. |

**Najväčšie riziko je #7 vs #8**: dve nezávislé implementácie toho istého grafu.
Toto je presná príčina otvorenej chyby `TODO.md §5.1` (prefill/decode divergencia
na 27B IQ2_S) — v prefill ceste chýbalo niečo, čo v decode bolo.

**Príklad ceny:** `qwen3moe` = 48 vetiev `cfg.n_expert`, 9 vetiev v grafoch,
~750 riadkov duplicitného wiringu. Každá ďalšia architektúra pridá ďalšie.

---

## 1.5 Čo už dnes stačí na jeden riadok

```cpp
// src/model.cpp
static const ArchDesc kArchs[] = {
    {"qwen3",     false, false, false},
    {"qwen35",    true,  false, false},
    {"qwen3moe",  false, true,  false},
    {"qwen3next", true,  true,  true},   // <-- celá podpora novej rodiny
};
```

Z tohto riadku sa odvodí:
* prijatie architektúry (load failne s pekným zoznamom, ak chýba),
* `caps_.hybrid` → SSM metadáta (`ssm.*`), `split_qg`, `attn_gate`, SSM jadrá,
  `post_attention_norm` namiesto `ffn_norm`, partial RoPE,
* `caps_.moe` → `expert_*` metadáta, router + packed expert tenzory,
* `caps_.shared_expert` → `ffn_*_shexp` + `ffn_gate_inp_shexp` a sigmoid gate.

## 1.6 Čo ešte nie je „jedno miesto"

| vec | dnes | prečo to bolí |
|---|---|---|
| telo vrstvy | `build_graph` / `build_prefill_graph` vetvia `if (L.is_ssm)` + `if (cfg.n_expert)` + `if (q35)` | 750 r. duplicity; nová kombinácia (hybrid+MoE) prejde, ale nová *shape* nie |
| mená tenzorov | `repack_weights` (439 r.) + `selftest_full_tensor` | nová arch = ručné `append_q8` riadky |
| chat template | `tokenizer.cpp` | patrí do `ChatTemplate` registra, nie do enginu |

## 2. Po refaktore (F4): jeden súbor + registrácia

```cpp
// src/model/arch/qwen3moe.cpp
class Qwen3MoE final : public ModelArch {
public:
    const char* name() const override { return "qwen3moe"; }

    Capabilities caps(const GGUF& g) const override {
        return {.moe = true,
                .kv_fused = false, .per_head_norm = true, .partial_rope = false,
                .tied_embedding = !g.find("output.weight"),
                .n_expert = g.i("expert_count"), .n_expert_used = g.i("expert_used_count"),
                .n_ff_exp = g.i("expert_feed_forward_length")};
    }

    TensorManifest manifest(const ModelConfig& c) const override {
        // logické meno -> GGUF meno (toto je jediné miesto, kde sa mená riešia)
        return {{T::AttnQ, "attn_q.weight"}, {T::AttnK, "attn_k.weight"},
                {T::AttnV, "attn_v.weight"}, {T::AttnO, "attn_output.weight"},
                {T::FfnNorm, "ffn_norm.weight"},
                {T::MoeRouter, "ffn_gate_inp.weight"},
                {T::MoeGateExps, "ffn_gate_exps.weight"},
                {T::MoeUpExps, "ffn_up_exps.weight"},
                {T::MoeDownExps, "ffn_down_exps.weight"}};
    }

    // JEDNA cesta pre decode aj prefill; BatchShape rozhodne o jadrách
    void build_layer(Graph& g, const Layer& L, const BatchShape& s) override {
        g.rmsnorm(L.attn_norm, s, "attn_norm");
        g.qkv(L, s);            // rieši fused vs split podľa capabilities
        g.attention(L, s);      // rieši rope/kv/attn (spoločné pre všetky archy)
        g.ffn(L, s);            // hook: MoE alebo dense alebo SSM
    }

    void build_head(Graph& g, bool with_head) override { g.head(with_head); }
};
REGISTER_ARCH(Qwen3MoE);
```

`REGISTER_ARCH` pridá model do registra; `Engine` potom robí len:

```cpp
const ModelArch* arch = ModelArch::find(gguf.arch());   // "qwen3moe"
ModelConfig cfg = arch->config(gguf);
TensorManifest man = arch->manifest(cfg);
```

### 2.1 Čo tým zmizne

| dnes | po |
|---|---|
| `if (q35)` 22×, `cfg.n_expert` 48×, `is_ssm` 8× | `caps().ssm`, `caps().moe` — čítané raz |
| `build_graph` + `build_prefill_graph` (750 r.) | `build_layer(Graph&, Layer&, BatchShape)` jeden raz |
| mená tenzorov na 3 miestach (repack, selftest, graf) | `manifest()` — jedno miesto |
| chat template v tokenizéri miešaný s enginom | samostatný `ChatTemplate` register |

### 2.2 Povinné testy pri novej architektúre

```bat
:: 1) formáty + váhy po riadkoch
aultrai.exe --model <M> --selftest
:: 2) prefill == decode (BIT-IDENTICKÉ, rel 0.0) — toto je brána
aultrai.exe --model <M> --test-prefill "<text>"
:: 3) aktivácie po vrstvách (prvá vrstva musí sedieť na bit)
aultrai.exe --model <M> --cmp-acts "<text>" --layers 1
:: 4) golden logity: prvých 8 top-1 tokenov pre 3 prompty, --temp 0
aultrai.exe --model <M> --gen-raw "def fib(n):" -n 8
:: 5) výkon: decode a prefill t/s zapísať do README.md
aultrai.exe --model <M> --bench-prefill --pp 512
```

**Brána:** bez `--test-prefill` = rel 0.0 sa architektúra neprijíma. Je to
lacnejšie než hľadať divergenciu po týždni (viď `TODO.md §5.1`).

---

## 2.5 Prípadová štúdia: `qwen3next` (Qwen3-Coder-Next, 2026-10-28)

Reálny test architektúry. Model: 79,7 B / 3,56 B aktívnych, 48 vrstiev
(36× GatedDeltaNet + 12× GQA), MoE 512 expertov top-10 + 1 shared expert.

Čo bolo **treba** (a kam to patrilo):

| # | vec | kam | rozsah |
|---:|---|---|---|
| 1 | architektúra `qwen3next` | **1 riadok** v `kArchs[]` | 1 r. |
| 2 | metadáta (hybrid + MoE + shared) | `load_config` podľa `caps_` | ~15 r. |
| 3 | `expert_shared_feed_forward_length` | `Cfg` + parse | 3 r. |
| 4 | **shared expert** (3 GEMV + sigmoid gate) | `Layer` polia, repack, `act_off_`, decode graf | ~80 r. |
| 5 | **top-k ≤ 16** (model má 10) | `moe_route*` polia + jediný `dyn` layout | ~20 r. |
| 6 | `dyn` layout zjednotený (decode = prefill) | `moe_route` + 3 MoE jadrá | ~10 r. |
| 7 | prefill: shared expert zatiaľ len decode | `prefill()` fallback na token-by-token | 2 r. |

**Pozitívum:** body 1–3 sú presne to, čo má byť „jedno miesto" — žiadna zmena
v grafoch, žiadne nové vetvy `arch_ == ...`.
**Zvyšok** (4–6) sú *nové funkcie*, ktoré by bolo treba doplniť pre akýkoľvek
model s shared expertom alebo `k > 8` — nie sú to dotykové miesta „novej
architektúry" v tom zlom zmysle.

**Ešte chýba** (aby bol qwen3next plnohodnotný): batched prefill pre shared
experta (dnes token-by-token), a `build_layer` hook (aby aj `cfg.n_expert`
vetvy zmizli z grafu).

## 2.6 Prípadová štúdia: `lfm2moe` (LiquidAI LFM2.5, 2026-11-02)

Prvý model s **krátkou konvolúciou namiesto lineárnej attention** a s **MoE len
v časti vrstiev**. Model: 24 B / 2 B aktívnych, 40 vrstiev (10× GQA, 30×
shortconv), prvé 2 vrstvy dense FFN, zvyšok 64 expertov top-4, `head_dim` 64.

| # | vec | kam | rozsah |
|---:|---|---|---|
| 1 | architektúra `lfm2moe` | riadok v `kArchs[]` (`shortconv`, `sigmoid_route`, `dense_lead`) | 1 r. |
| 2 | `head_dim` chýba v metadátach | `load_config`: odvodiť z `attn_q` riadkov / `head_count` | 8 r. |
| 3 | `attention.head_count_kv` je pole | `load_config`: max + kontrola konzistencie | 8 r. |
| 4 | `head_count_kv == 0` pre conv vrstvy | nový `LayerKind::CONV` + `moe_[]` | 15 r. |
| 5 | shortconv (in_proj → b*c*x, conv, gate, out_proj) | `Layer` offsety, `act_off_.SC_*`, `shortconv.comp`, grafy | ~120 r. |
| 6 | per-layer dense/MoE FFN | `Layer::is_moe` namiesto `cfg.n_expert` v oboch grafoch | ~20 r. |
| 7 | sigmoid routing + `exp_probs_b` + `norm_topk_prob` | `moe_route{, _b}.comp` flagy + `Layer::exp_b` | ~40 r. |
| 8 | IQ4_XS experti natívne | `gemv_iq4xs_moe{,_b}.comp`, mapovanie fmt 5 | ~200 r. |
| 9 | IQ4_XS GEMM je 32-tokenový | `t_off` v `gemm_iq4xs` + delenie v `graph_pre`; dense IQ4_XS sa ukladá ako Q8_0 | ~15 r. |
| 10 | `token_embd_norm` namiesto `output_norm` | `repack_weights` fallback | 2 r. |
| 11 | `lfm2` pre-tokenizer (`\p{N}{1,3}`) | `tokenizer.cpp` podľa `pre_type` | 5 r. |
| 12 | chat template + `List of tools: [...]` | `tokenizer.cpp` + `tools.cpp` (render/parse) | ~200 r. |

**Pozitívum:** body 1–4 sú „jedno miesto" (tabuľka + metadáta). Zvyšok sú nové
*shape* (conv vrstva, per-layer FFN) a nový tool formát — presne to, čo by
vyžadoval akýkoľvek ďalší model s konvolúciou alebo Python-style tool callmi.

**Testy:** `--selftest` (shortconv CPU ref + chunk continuity, softmax aj
sigmoid routing, IQ4_XS MoE GEMV), `tools/test_tool_parse.bat` (7 LFM case),
`--test-prefill` a end-to-end tool test cez `/v1/chat/completions`.

## 3. Kde čo patrí (rozhodovacie pravidlo)

| zmena | kam patrí |
|---|---|
| nové mená tenzorov | `manifest()` |
| nové metadáta | `config()` |
| iný tvar attention (GQA, MLA, SSM) | `build_layer` → spoločné `g.attention(...)` s `AttentionKind` |
| iný FFN (dense / MoE / gated) | `g.ffn(...)` podľa `caps()` |
| nový chat template | `tokenizer/ChatTemplate`, **nie** engine |
| nové jadro (kernel) | `kernel/manifest.toml` + šablóna (nie kópia) |
| nová kvantizácia | `docs/ADD_QUANT_FORMAT.md` |

**Anti-pravidlo:** ak nová architektúra potrebuje `if (arch_ == "...")` v grafe,
znamená to, že chýba capability alebo hook — doplniť hook, nie vetvu.
