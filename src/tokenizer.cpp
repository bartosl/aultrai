#include "model/ds41_chat.h"
#include "model/hy_v3_chat.h"
#include "tokenizer.h"
#include "lfm_sysprompt.h"
#include "server/json.h"
#include "unicode_tables.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <unordered_set>

namespace aul {

namespace {
inline bool in_ranges(uint32_t cp, const CharRange* r, uint32_t n) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (cp < r[mid].lo) hi = mid;
        else if (cp > r[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}
inline bool is_letter(uint32_t cp) { return in_ranges(cp, kLetterRanges, kLetterRanges_count); }
inline bool is_number(uint32_t cp) { return in_ranges(cp, kNumberRanges, kNumberRanges_count); }
inline bool is_upper(uint32_t cp) { return in_ranges(cp, kUpperRanges, kUpperRanges_count); }
inline bool is_cjk(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x309F) ||
           (cp >= 0x30A0 && cp <= 0x30FF);
}
inline bool is_crlf(uint32_t cp) { return cp == '\r' || cp == '\n'; }
inline bool is_space(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return true;
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680) return true;
    if (cp >= 0x2000 && cp <= 0x200A) return true;
    if (cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) return true;
    return false;
}
inline bool is_not_word(uint32_t cp) { return !is_space(cp) && !is_letter(cp) && !is_number(cp); }

// Unicode categories Mn/Mc/Me (combining marks). The GPT4O pre-tokenizer
// matches \p{M} in its case-split lookahead and excludes marks from the
// punctuation alternative; kLetterRanges does not contain them. Generated from
// the Unicode Mn/Mc/Me ranges; keep in sync with unicode_tables.h.
static const CharRange kMarkRanges[] = {
    {0x300,0x36F},{0x483,0x489},{0x591,0x5BD},{0x5BF,0x5BF},{0x5C1,0x5C2},{0x5C4,0x5C5},
    {0x5C7,0x5C7},{0x610,0x61A},{0x64B,0x65F},{0x670,0x670},{0x6D6,0x6DC},{0x6DF,0x6E4},
    {0x6E7,0x6E8},{0x6EA,0x6ED},{0x711,0x711},{0x730,0x74A},{0x7A6,0x7B0},{0x7EB,0x7F3},
    {0x7FD,0x7FD},{0x816,0x819},{0x81B,0x823},{0x825,0x827},{0x829,0x82D},{0x859,0x85B},
    {0x898,0x89F},{0x8CA,0x8E1},{0x8E3,0x903},{0x93A,0x93C},{0x93E,0x94F},{0x951,0x957},
    {0x962,0x963},{0x981,0x983},{0x9BC,0x9BC},{0x9BE,0x9C4},{0x9C7,0x9C8},{0x9CB,0x9CD},
    {0x9D7,0x9D7},{0x9E2,0x9E3},{0x9FE,0x9FE},{0xA01,0xA03},{0xA3C,0xA3C},{0xA3E,0xA42},
    {0xA47,0xA48},{0xA4B,0xA4D},{0xA51,0xA51},{0xA70,0xA71},{0xA75,0xA75},{0xA81,0xA83},
    {0xABC,0xABC},{0xABE,0xAC5},{0xAC7,0xAC9},{0xACB,0xACD},{0xAE2,0xAE3},{0xAFA,0xAFF},
    {0xB01,0xB03},{0xB3C,0xB3C},{0xB3E,0xB44},{0xB47,0xB48},{0xB4B,0xB4D},{0xB55,0xB57},
    {0xB62,0xB63},{0xB82,0xB82},{0xBBE,0xBC2},{0xBC6,0xBC8},{0xBCA,0xBCD},{0xBD7,0xBD7},
    {0xC00,0xC04},{0xC3C,0xC3C},{0xC3E,0xC44},{0xC46,0xC48},{0xC4A,0xC4D},{0xC55,0xC56},
    {0xC62,0xC63},{0xC81,0xC83},{0xCBC,0xCBC},{0xCBE,0xCC4},{0xCC6,0xCC8},{0xCCA,0xCCD},
    {0xCD5,0xCD6},{0xCE2,0xCE3},{0xD00,0xD03},{0xD3B,0xD3C},{0xD3E,0xD44},{0xD46,0xD48},
    {0xD4A,0xD4D},{0xD57,0xD57},{0xD62,0xD63},{0xD81,0xD83},{0xDCA,0xDCA},{0xDCF,0xDD4},
    {0xDD6,0xDD6},{0xDD8,0xDDF},{0xDF2,0xDF3},{0xE31,0xE31},{0xE34,0xE3A},{0xE47,0xE4E},
    {0xEB1,0xEB1},{0xEB4,0xEBC},{0xEC8,0xECD},{0xF18,0xF19},{0xF35,0xF35},{0xF37,0xF37},
    {0xF39,0xF39},{0xF3E,0xF3F},{0xF71,0xF84},{0xF86,0xF87},{0xF8D,0xF97},{0xF99,0xFBC},
    {0xFC6,0xFC6},{0x102B,0x103E},{0x1056,0x1059},{0x105E,0x1060},{0x1062,0x1064},{0x1067,0x106D},
    {0x1071,0x1074},{0x1082,0x108D},{0x108F,0x108F},{0x109A,0x109D},{0x135D,0x135F},{0x1712,0x1715},
    {0x1732,0x1734},{0x1752,0x1753},{0x1772,0x1773},{0x17B4,0x17D3},{0x17DD,0x17DD},{0x180B,0x180D},
    {0x180F,0x180F},{0x1885,0x1886},{0x18A9,0x18A9},{0x1920,0x192B},{0x1930,0x193B},{0x1A17,0x1A1B},
    {0x1A55,0x1A5E},{0x1A60,0x1A7C},{0x1A7F,0x1A7F},{0x1AB0,0x1ACE},{0x1B00,0x1B04},{0x1B34,0x1B44},
    {0x1B6B,0x1B73},{0x1B80,0x1B82},{0x1BA1,0x1BAD},{0x1BE6,0x1BF3},{0x1C24,0x1C37},{0x1CD0,0x1CD2},
    {0x1CD4,0x1CE8},{0x1CED,0x1CED},{0x1CF4,0x1CF4},{0x1CF7,0x1CF9},{0x1DC0,0x1DFF},{0x20D0,0x20F0},
    {0x2CEF,0x2CF1},{0x2D7F,0x2D7F},{0x2DE0,0x2DFF},{0x302A,0x302F},{0x3099,0x309A},{0xA66F,0xA672},
    {0xA674,0xA67D},{0xA69E,0xA69F},{0xA6F0,0xA6F1},{0xA802,0xA802},{0xA806,0xA806},{0xA80B,0xA80B},
    {0xA823,0xA827},{0xA82C,0xA82C},{0xA880,0xA881},{0xA8B4,0xA8C5},{0xA8E0,0xA8F1},{0xA8FF,0xA8FF},
    {0xA926,0xA92D},{0xA947,0xA953},{0xA980,0xA983},{0xA9B3,0xA9C0},{0xA9E5,0xA9E5},{0xAA29,0xAA36},
    {0xAA43,0xAA43},{0xAA4C,0xAA4D},{0xAA7B,0xAA7D},{0xAAB0,0xAAB0},{0xAAB2,0xAAB4},{0xAAB7,0xAAB8},
    {0xAABE,0xAABF},{0xAAC1,0xAAC1},{0xAAEB,0xAAEF},{0xAAF5,0xAAF6},{0xABE3,0xABEA},{0xABEC,0xABED},
    {0xFB1E,0xFB1E},{0xFE00,0xFE0F},{0xFE20,0xFE2F},{0x101FD,0x101FD},{0x102E0,0x102E0},{0x10376,0x1037A},
    {0x10A01,0x10A03},{0x10A05,0x10A06},{0x10A0C,0x10A0F},{0x10A38,0x10A3A},{0x10A3F,0x10A3F},{0x10AE5,0x10AE6},
    {0x10D24,0x10D27},{0x10EAB,0x10EAC},{0x10F46,0x10F50},{0x10F82,0x10F85},{0x11000,0x11002},{0x11038,0x11046},
    {0x11070,0x11070},{0x11073,0x11074},{0x1107F,0x11082},{0x110B0,0x110BA},{0x110C2,0x110C2},{0x11100,0x11102},
    {0x11127,0x11134},{0x11145,0x11146},{0x11173,0x11173},{0x11180,0x11182},{0x111B3,0x111C0},{0x111C9,0x111CC},
    {0x111CE,0x111CF},{0x1122C,0x11237},{0x1123E,0x1123E},{0x112DF,0x112EA},{0x11300,0x11303},{0x1133B,0x1133C},
    {0x1133E,0x11344},{0x11347,0x11348},{0x1134B,0x1134D},{0x11357,0x11357},{0x11362,0x11363},{0x11366,0x1136C},
    {0x11370,0x11374},{0x11435,0x11446},{0x1145E,0x1145E},{0x114B0,0x114C3},{0x115AF,0x115B5},{0x115B8,0x115C0},
    {0x115DC,0x115DD},{0x11630,0x11640},{0x116AB,0x116B7},{0x1171D,0x1172B},{0x1182C,0x1183A},{0x11930,0x11935},
    {0x11937,0x11938},{0x1193B,0x1193E},{0x11940,0x11940},{0x11942,0x11943},{0x119D1,0x119D7},{0x119DA,0x119E0},
    {0x119E4,0x119E4},{0x11A01,0x11A0A},{0x11A33,0x11A39},{0x11A3B,0x11A3E},{0x11A47,0x11A47},{0x11A51,0x11A5B},
    {0x11A8A,0x11A99},{0x11C2F,0x11C36},{0x11C38,0x11C3F},{0x11C92,0x11CA7},{0x11CA9,0x11CB6},{0x11D31,0x11D36},
    {0x11D3A,0x11D3A},{0x11D3C,0x11D3D},{0x11D3F,0x11D45},{0x11D47,0x11D47},{0x11D8A,0x11D8E},{0x11D90,0x11D91},
    {0x11D93,0x11D97},{0x11EF3,0x11EF6},{0x16AF0,0x16AF4},{0x16B30,0x16B36},{0x16F4F,0x16F4F},{0x16F51,0x16F87},
    {0x16F8F,0x16F92},{0x16FE4,0x16FE4},{0x16FF0,0x16FF1},{0x1BC9D,0x1BC9E},{0x1CF00,0x1CF2D},{0x1CF30,0x1CF46},
    {0x1D165,0x1D169},{0x1D16D,0x1D172},{0x1D17B,0x1D182},{0x1D185,0x1D18B},{0x1D1AA,0x1D1AD},{0x1D242,0x1D244},
    {0x1DA00,0x1DA36},{0x1DA3B,0x1DA6C},{0x1DA75,0x1DA75},{0x1DA84,0x1DA84},{0x1DA9B,0x1DA9F},{0x1DAA1,0x1DAAF},
    {0x1E000,0x1E006},{0x1E008,0x1E018},{0x1E01B,0x1E021},{0x1E023,0x1E024},{0x1E026,0x1E02A},{0x1E130,0x1E136},
    {0x1E2AE,0x1E2AE},{0x1E2EC,0x1E2EF},{0x1E8D0,0x1E8D6},{0x1E944,0x1E94A},{0xE0100,0xE01EF},
};
static const uint32_t kMarkRanges_count = sizeof(kMarkRanges) / sizeof(kMarkRanges[0]);
inline bool is_mark(uint32_t cp) { return in_ranges(cp, kMarkRanges, kMarkRanges_count); }

// ASCII lowercase for the contraction rule
inline uint32_t lower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

// Jinja's `trim` filter (whitespace only, used by the chat templates)
inline std::string trim_ws_tok(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) b++;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) e--;
    return s.substr(b, e - b);
}

struct CP { uint32_t c; uint32_t off; }; // off = byte offset

// ---- GPT4O pre-tokenizer (GPT4O pre-type; "inkling2") ----
// The reference collapses every codepoint to one byte before running the regex, so
// [^a-z] / [^A-Z] mean "not an ASCII lower/upper letter": non-ASCII letters and
// combining marks match both. \p{L}\p{M} is only a lookahead on the runs.
inline bool is_letter_or_mark(uint32_t cp) { return is_letter(cp) || is_mark(cp); }
inline bool not_ascii_lower(uint32_t cp) { return cp < 'a' || cp > 'z'; }
inline bool not_ascii_upper(uint32_t cp) { return cp < 'A' || cp > 'Z'; }
// `[^\s\p{L}\p{N}]` leaves marks out (they are \p{M}, not punctuation).
inline bool is_gpt4o_punct(uint32_t cp) { return is_not_word(cp) && !is_mark(cp); }

// (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?
inline size_t gpt4o_contraction(const std::vector<CP>& cps, size_t n, size_t e) {
    if (e + 1 < n && cps[e].c == '\'') {
        const uint32_t a = lower(cps[e + 1].c);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return e + 2;
        if (e + 2 < n) {
            const uint32_t b = lower(cps[e + 2].c);
            if ((a == 'r' || a == 'v') && b == 'e') return e + 3;
            if (a == 'l' && b == 'l') return e + 3;
        }
    }
    return e;
}

// Alternatives 1 and 2 of the GPT4O regex. Returns the end codepoint index, or
// SIZE_MAX when the position does not start a case-split word. The optional
// lead is only consumed when it belongs to a successful word match.
size_t gpt4o_word_end(const std::vector<CP>& cps, size_t n, size_t pos) {
    size_t lead = pos;
    if (lead < n && !is_crlf(cps[lead].c) && !is_letter(cps[lead].c) && !is_number(cps[lead].c))
        lead++;
    // alternative 1: [^a-z]*[^A-Z]+  (greedy run 1, backtrack until run 2 is non-empty)
    size_t a_end = lead;
    while (a_end < n && is_letter_or_mark(cps[a_end].c) && not_ascii_lower(cps[a_end].c)) a_end++;
    for (size_t p = a_end;; p--) {
        if (p < n && is_letter_or_mark(cps[p].c) && not_ascii_upper(cps[p].c)) {
            size_t e = p;
            while (e < n && is_letter_or_mark(cps[e].c) && not_ascii_upper(cps[e].c)) e++;
            return gpt4o_contraction(cps, n, e);
        }
        if (p == lead) break;
    }
    // alternative 2: [^a-z]+[^A-Z]*
    a_end = lead;
    while (a_end < n && is_letter_or_mark(cps[a_end].c) && not_ascii_lower(cps[a_end].c)) a_end++;
    if (a_end > lead) {
        size_t e = a_end;
        while (e < n && is_letter_or_mark(cps[e].c) && not_ascii_upper(cps[e].c)) e++;
        return gpt4o_contraction(cps, n, e);
    }
    return SIZE_MAX;
}
} // namespace

void Tokenizer::build_byte_map() {
    std::vector<int> bs, cs;
    for (int i = 33; i <= 126; i++) bs.push_back(i);
    for (int i = 161; i <= 172; i++) bs.push_back(i);
    for (int i = 174; i <= 255; i++) bs.push_back(i);
    cs = bs;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            n++;
        }
    }
    for (size_t i = 0; i < bs.size(); i++) {
        b2u_[(size_t)bs[i]] = (uint32_t)cs[i];
        u2b_[(uint32_t)cs[i]] = (uint8_t)bs[i];
    }
    for (auto& v : byte_id_) v = -1;
}

void Tokenizer::load(const GGUF& g) {
    build_byte_map();

    auto* toks = g.find_kv("tokenizer.ggml.tokens");
    if (!toks || toks->type != GGUF_ARRAY) fail("GGUF has no tokenizer.ggml.tokens");
    auto& tv = toks->as_a();
    n_vocab = (int32_t)tv.size();
    tok_.resize(tv.size());
    token_type_.assign(tv.size(), 1);
    tok_id_.reserve(tv.size() * 2);
    for (size_t i = 0; i < tv.size(); i++) {
        tok_[i] = tv[i].as_s();
        if (!tok_id_.count(tok_[i])) tok_id_[tok_[i]] = (int32_t)i;
    }
    if (auto* tt = g.find_kv("tokenizer.ggml.token_type")) {
        for (size_t i = 0; i < tt->as_a().size() && i < token_type_.size(); i++)
            token_type_[i] = (uint8_t)tt->as_a()[i].as_i();
    }
    pre_type = g.get<std::string>("tokenizer.ggml.pre", "qwen2");
    const std::string tok_model = g.get<std::string>("tokenizer.ggml.model", "");
    if (tok_model == "gemma4") pre_type = "gemma4";
    // the reference maps `inkling2` and `llama4` to the GPT4O pre-type.
    // ignore_merges is forced only for inkling2 (llama4 keeps the GGUF value).
    gpt4o = (pre_type == "inkling2" || pre_type == "llama4");
    // inkling2 forces ignore_merges in the reference; llama4 keeps the GGUF value.
    ignore_merges = (pre_type == "inkling2") ||
                    g.get<bool>("tokenizer.ggml.ignore_merges", false);
    add_bos = g.get<bool>("tokenizer.ggml.add_bos_token", false);
    clean_spaces = g.get<bool>("tokenizer.ggml.clean_spaces", false);
    if (gpt4o) clean_spaces = false; // the reference forces this for gpt-4o/llama4
    if (pre_type == "inkling2") add_bos = false; // special_bos_id = null (inkling2 only)
    if (pre_type == "gemma4") { add_bos = true; clean_spaces = false; }
    // Documented fallback for pre types this engine does not model: the GPT-2 /
    // Qwen2 rules below (E-9). Keep the warning so a wrong split is diagnosable.
    static const char* const kKnownPre[] = {
        "default", "qwen2", "qwen3", "qwen4", "qwen35", "llama3", "llama-bpe",
        "llama-v3", "gpt2", "gpt-2", "phi-2", "lfm2", "flint", "inkling2", "joyai-llm", "deepseek3-llm", "minicpm5",
        "granite-docling", "deepseek-r1-qwen", "llama4", "gemma4", "hunyuan-dense",
    };
    bool known_pre = false;
    for (const char* p : kKnownPre) known_pre = known_pre || pre_type == p;
    if (!known_pre) logi("[tok] pre_tokenizer '%s' not modeled, using the gpt2/qwen2 fallback",
                         pre_type.c_str());

    // byte tokens
    for (int b = 0; b < 256; b++) {
        std::string s;
        utf8_append(s, b2u_[(size_t)b]);
        byte_id_[(size_t)b] = token_id(s);
    }

    // merges
    auto* mg = g.find_kv("tokenizer.ggml.merges");
    if (mg && mg->type == GGUF_ARRAY) {
        auto& ma = mg->as_a();
        merge_out_.reserve(ma.size() * 2);
        merge_rank_.reserve(ma.size() * 2);
        int rank = 0;
        int skipped = 0;
        for (auto& m : ma) {
            const std::string& s = m.as_s();
            size_t sp = s.find(' ');
            if (sp == std::string::npos) { skipped++; continue; }
            std::string a = s.substr(0, sp), b = s.substr(sp + 1);
            int32_t ia = token_id(a), ib = token_id(b), io = token_id(a + b);
            if (ia < 0 || ib < 0 || io < 0) { skipped++; rank++; continue; }
            uint64_t k = pair_key(ia, ib);
            merge_out_[k] = io;
            merge_rank_[k] = rank++;
        }
        if (skipped) logi("[tok] %d merges skipped (not in vocab)", skipped);
    }

    qwen35_template = (g.get<std::string>("general.architecture", "") == "qwen35" ||
                       g.get<std::string>("general.architecture", "") == "qwen4exp");
    // Multimodal image parts: Qwen4 renders vision_start/image_pad/vision_end;
    // Muse-Glimmer renders <|patch|> (expanded with <|image_start|>...<|image_end|>).
    {
        const std::string varch = g.get<std::string>("general.architecture", "");
        vision_chat = (varch == "qwen4exp" || varch == "muse-glimmer");
    }
    {
        const std::string arch = g.get<std::string>("general.architecture", "");
        // Qwen3-Coder-Next (and Qwen3.5) emit <tool_call><function=..><parameter=..>,
        // Qwen3 dense emits a JSON object inside <tool_call>.
        xml_tools = (arch == "qwen3next" || arch == "qwen35" || arch == "qwen35moe" ||
                     arch == "qwen4exp");
        qwen35moe = (arch == "qwen35moe");
        lfm2 = (pre_type == "lfm2");
        flint = (pre_type == "flint");
        minicpm5 = (pre_type == "minicpm5");
        llama_bpe = (pre_type == "llama-bpe" || pre_type == "llama3" || pre_type == "llama-v3");
        // Chat-template selection for generic llama files is by the GGUF's own
        // tokenizer.chat_template signature, not by pre alone: llama-bpe files
        // exist with both the DeepSeek <|User|> template (R1 distills) and the
        // llama3 header template (Llama 3.x instruct). The bos_token prefix of
        // both templates is supplied by encode() (add_bos_token), as elsewhere.
        if (llama_bpe && g.get<std::string>("general.architecture", "") == "llama") {
            const std::string tmpl = g.get<std::string>("tokenizer.chat_template", "");
            const std::string ds_user = "<\xEF\xBD\x9C" "User" "\xEF\xBD\x9C" ">";
            if (tmpl.find(ds_user) != std::string::npos)
                ds_chat = true;
            else if (tmpl.find("<|start_header_id|>") != std::string::npos)
                llama3_chat = true;
            else
                llama3_chat = true; // no/foreign template: canonical llama3 header
        }
        inkling = (arch == "inkling2_loop" || pre_type == "inkling2");
        ds41 = (arch == "deepseek41" || pre_type == "joyai-llm");
        hy3_tok = (pre_type == "hunyuan-dense");
        muse = (arch == "muse-glimmer");
        gemma4 = (tok_model == "gemma4" || pre_type == "gemma4" || arch == "gemma4");
        granite = (arch == "granite");
        granite_docling = (pre_type == "granite-docling");
        // DeepSeek-R1 distills on the Qwen2 base ship the R1 GGUF chat template
        // (<｜User｜> turns; bos/eos are the DeepSeek sentence tokens) and their
        // vocab has no <|im_start|> tokens at all. Detect by the template
        // itself, so a plain Qwen2.5 ChatML file keeps the generic path.
        const std::string tmpl = g.get<std::string>("tokenizer.chat_template", "");
        muse15 = muse && (tmpl.find("reasoning_effort_map") != std::string::npos ||
                          tmpl.find("2026-02-28") != std::string::npos);
        r1_qwen_template = (arch == "qwen2" &&
                            tmpl.find("<\xEF\xBD\x9C" "User" "\xEF\xBD\x9C" ">") != std::string::npos);
        // The R1 template itself starts with {{bos_token}}; with add_bos=true
        // encode() would prepend a second BOS. The template carries it.
        if (r1_qwen_template) add_bos = false;
    }
    eos_id = (int32_t)g.get<int64_t>("tokenizer.ggml.eos_token_id", -1);
    bos_id = (int32_t)g.get<int64_t>("tokenizer.ggml.bos_token_id", -1);
    if (pre_type == "inkling2") bos_id = -1; // reference behaviour: special_bos_id = null
    pad_id = (int32_t)g.get<int64_t>("tokenizer.ggml.padding_token_id", -1);
    eot_id = (int32_t)g.get<int64_t>("tokenizer.ggml.eot_token_id", token_id("<|eot|>"));
    if (auto* eog = g.find_kv("tokenizer.ggml.eog_token_ids");
        eog && eog->type == GGUF_ARRAY) {
        for (const auto& e : eog->as_a()) eog_ids_.push_back((int32_t)e.as_i());
    }
    if (eog_ids_.empty() && eos_id >= 0) eog_ids_.push_back(eos_id);
    if (gemma4) {
        // Reference EOG set for Gemma4: <turn|> (eos), <eos>, <|tool_response>.
        for (const char* m : {"<turn|>", "<eos>", "<|tool_response>"}) {
            const int32_t id = token_id(m);
            if (id >= 0 && std::find(eog_ids_.begin(), eog_ids_.end(), id) == eog_ids_.end())
                eog_ids_.push_back(id);
        }
        if (eos_id >= 0 && std::find(eog_ids_.begin(), eog_ids_.end(), eos_id) == eog_ids_.end())
            eog_ids_.push_back(eos_id);
    }
    // Muse ends assistant turns with <|eot|> (200008); <|eom|> ends a message
    // inside a turn and must NOT stop generation.
    if (muse && eot_id >= 0 &&
        std::find(eog_ids_.begin(), eog_ids_.end(), eot_id) == eog_ids_.end())
        eog_ids_.push_back(eot_id);
    im_start_id = token_id("<|im_start|>");
    im_end_id = token_id("<|im_end|>");
    think_open_id = token_id("<think>");
    // MiniCPM5's HF config lists <|im_end|> (130073) in eos_token_id alongside
    // id 1. The GGUF only stores eos=1, so without this the model keeps
    // starting new assistant turns after a tool call until max_tokens.
    if (minicpm5 && im_end_id >= 0 &&
        std::find(eog_ids_.begin(), eog_ids_.end(), im_end_id) == eog_ids_.end())
        eog_ids_.push_back(im_end_id);
    if (llama_bpe) {
        // DeepSeek-R1-Distill-Llama's template ends turns with eos
        // (<｜end▁of▁sentence｜>, 128001 in this file); <|eot_id|> (128009) is
        // the other llama3 turn end, so generation must also stop on it
        // (same extra-eog situation as MiniCPM5's <|im_end|> above).
        const int32_t eot_id = token_id("<|eot_id|>");
        if (eot_id >= 0 &&
            std::find(eog_ids_.begin(), eog_ids_.end(), eot_id) == eog_ids_.end())
            eog_ids_.push_back(eot_id);
    }

    for (int32_t i = 0; i < n_vocab; i++) {
        uint8_t t = token_type_[(size_t)i];
        if (t == 3 || t == 4) specials_.emplace_back(tok_[(size_t)i], i);
    }
    if (gemma4) {
        // Make sure the chat markers are matched as single tokens even if the
        // vocab marks one of them as a normal token.
        for (const char* m : {"<|turn>", "<turn|>", "<|channel>", "<channel|>",
                              "<|think|>", "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>",
                              "<|tool_response>", "<tool_response|>", "<|\"|>", "<|image|>",
                              "<|audio|>", "<|video|>"}) {
            const int32_t id = token_id(m);
            if (id < 0) continue;
            bool have = false;
            for (const auto& s : specials_) if (s.second == id) { have = true; break; }
            if (!have) specials_.emplace_back(m, id);
        }
    }
    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
}

std::string Tokenizer::token_str(int32_t id) const {
    if (id < 0 || id >= n_vocab) return {};
    return tok_[(size_t)id];
}

int32_t Tokenizer::token_id(const std::string& s) const {
    auto it = tok_id_.find(s);
    return it == tok_id_.end() ? -1 : it->second;
}

bool Tokenizer::is_special(int32_t id) const {
    if (id < 0 || id >= n_vocab) return false;
    uint8_t t = token_type_[(size_t)id];
    return t == 3 || t == 4;
}

bool Tokenizer::is_eog(int32_t id) const {
    if (id < 0) return false;
    if (id == eos_id) return true;
    for (int32_t e : eog_ids_)
        if (e == id) return true;
    return false;
}

void Tokenizer::pre_tokenize(const std::string& text, std::vector<std::pair<size_t, size_t>>& spans) const {
    // hy_v3: llama.cpp's HUNYUAN_DENSE shares one regex list with DEEPSEEK3_LLM /
    // JOYAI_LLM (and applies it as the same ordered passes), so it reuses the
    // ds41 implementation without touching it.
    if (pre_type == "hunyuan-dense") { pre_tokenize_ds3(text, spans); return; }
    if (ds41) { pre_tokenize_ds3(text, spans); return; }
    if (gemma4) {
        // SPM-style BPE: only split on newline runs; the whole rest of the text
        // is one span (spaces are replaced with U+2581 before BPE).
        for (size_t i = 0; i < text.size();) {
            size_t j = i;
            if (text[i] == '\n') {
                while (j < text.size() && text[j] == '\n') j++;
            } else {
                while (j < text.size() && text[j] != '\n') j++;
            }
            spans.emplace_back(i, j);
            i = j;
        }
        return;
    }
    // decode to codepoints with byte offsets
    std::vector<CP> cps;
    cps.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        uint32_t cp = 0;
        int n = utf8_decode(text, i, &cp);
        cps.push_back({cp, (uint32_t)i});
        i += (size_t)n;
    }
    cps.push_back({0, (uint32_t)text.size()}); // sentinel
    const size_t n = cps.size() - 1;
    size_t i = 0;
    while (i < n) {
        size_t start = i;
        uint32_t c0 = cps[i].c;
        bool matched = false;

        if (gpt4o) {
            // GPT4O (pre=inkling2):
            //   [^\r\n\p{L}\p{N}]?([^a-z]...)*([^A-Z]...)+(contraction)? |
            //   [^\r\n\p{L}\p{N}]?([^a-z]...)+([^A-Z]...)*(contraction)? |
            //   \p{N}{1,3} | " ?[^\s\p{L}\p{N}]+[\r\n/]*" | \s*[\r\n]+ |
            //   \s+(?!\S) | \s+
            size_t end = gpt4o_word_end(cps, n, i);
            if (end == SIZE_MAX && is_number(c0)) { // \p{N}{1,3}
                size_t j = i;
                int take = 0;
                while (take < 3 && j < n && is_number(cps[j].c)) { j++; take++; }
                end = j;
            }
            if (end == SIZE_MAX) { // " ?[^\s\p{L}\p{N}]+[\r\n/]*"
                size_t j = i;
                if (cps[j].c == ' ') j++;
                if (j < n && is_gpt4o_punct(cps[j].c)) {
                    j++;
                    while (j < n && is_gpt4o_punct(cps[j].c)) j++;
                    while (j < n && (is_crlf(cps[j].c) || cps[j].c == '/')) j++;
                    end = j;
                }
            }
            if (end == SIZE_MAX) { // \s*[\r\n]+: whitespace up to the last newline
                size_t j = i, last_nl = SIZE_MAX;
                while (j < n && is_space(cps[j].c)) {
                    if (is_crlf(cps[j].c)) last_nl = j;
                    j++;
                }
                if (last_nl != SIZE_MAX) end = last_nl + 1;
            }
            if (end == SIZE_MAX) { // \s+(?!\S)
                size_t j = i;
                while (j < n && is_space(cps[j].c)) j++;
                const size_t run = j - i;
                if (j == n) end = j;             // run reaches the end of the text
                else if (run >= 2) end = i + run - 1; // leave one whitespace for the next match
            }
            if (end == SIZE_MAX) { // \s+
                size_t j = i;
                while (j < n && is_space(cps[j].c)) j++;
                if (j > i) end = j;
            }
            if (end == SIZE_MAX) end = i + 1; // regex always consumes at least one codepoint
            i = end;
            spans.emplace_back((size_t)cps[start].off, (size_t)cps[i].off);
            continue;
        }

        if (granite_docling) {
            // Granite-docling is the GPT-2 pre-tokenizer:
            //   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)
            // The differences from the qwen2 fallback are the whole-number run
            // and the optional single leading space on letters/numbers/symbols.
            size_t end = SIZE_MAX;
            if (c0 == '\'' && i + 1 < n) { // contractions (lowercase, as in GPT-2)
                uint32_t a = cps[i + 1].c;
                uint32_t b = (i + 2 < n) ? cps[i + 2].c : 0;
                size_t take = 0;
                if (a == 's' || a == 't' || a == 'm' || a == 'd') take = 2;
                else if ((a == 'r' || a == 'v') && b == 'e') take = 3;
                else if (a == 'l' && b == 'l') take = 3;
                if (take && i + take <= n) end = i + take;
            }
            if (end == SIZE_MAX) { // " ?\p{L}+"
                size_t j = i;
                if (cps[j].c == ' ') j++;
                if (j < n && is_letter(cps[j].c)) {
                    j++;
                    while (j < n && is_letter(cps[j].c)) j++;
                    end = j;
                }
            }
            if (end == SIZE_MAX) { // " ?\p{N}+"
                size_t j = i;
                if (cps[j].c == ' ') j++;
                if (j < n && is_number(cps[j].c)) {
                    j++;
                    while (j < n && is_number(cps[j].c)) j++;
                    end = j;
                }
            }
            if (end == SIZE_MAX) { // " ?[^\s\p{L}\p{N}]+"
                size_t j = i;
                if (cps[j].c == ' ') j++;
                if (j < n && !is_space(cps[j].c) && !is_letter(cps[j].c) &&
                    !is_number(cps[j].c)) {
                    j++;
                    while (j < n && !is_space(cps[j].c) && !is_letter(cps[j].c) &&
                           !is_number(cps[j].c))
                        j++;
                    end = j;
                }
            }
            if (end == SIZE_MAX) { // "\s+(?!\S)": leave one whitespace for the next match
                size_t j = i;
                while (j < n && is_space(cps[j].c)) j++;
                const size_t run = j - i;
                if (j == n) end = j;
                else if (run >= 2) end = i + run - 1;
            }
            if (end == SIZE_MAX) end = i + 1; // the regex always consumes >= 1 codepoint
            i = end;
            spans.emplace_back((size_t)cps[start].off, (size_t)cps[i].off);
            continue;
        }

        if (flint) {
            // Recursive Flint pre-tokenizer ("flint" pre-type):
            //   \p{N}{1,3} | [CJK]+ | [^\r\n\p{L}\p{N}]?\p{Lu}*\p{Ll}+(contraction)? |
            //   [^\r\n\p{L}\p{N}]?\p{Lu}+\p{Ll}*(contraction)? |
            //   ' ?[^\s\p{L}\p{N}]+[\r\n]*' | \s*[\r\n]+ | \s+(?!\S) | \s+
            // The case split matters for code: camelCase becomes "camel" + "Case".
            if (is_number(c0)) {
                i++;
                int take = 1;
                while (take < 3 && i < n && is_number(cps[i].c)) { i++; take++; }
                matched = true;
            }
            if (!matched && is_cjk(c0)) {
                i++;
                while (i < n && is_cjk(cps[i].c)) i++;
                matched = true;
            }
            if (!matched) {
                size_t j = i;
                if (!is_crlf(cps[j].c) && !is_letter(cps[j].c) && !is_number(cps[j].c) &&
                    j + 1 < n && is_letter(cps[j + 1].c))
                    j++;
                if (j < n && is_letter(cps[j].c)) {
                    size_t k = j;
                    bool seen_lower = false;
                    while (k < n && is_letter(cps[k].c)) {
                        const bool up = is_upper(cps[k].c);
                        if (seen_lower && up) break; // camelCase boundary
                        if (!up) seen_lower = true;
                        k++;
                    }
                    if (k < n && cps[k].c == '\'') {
                        uint32_t a = (k + 1 < n) ? lower(cps[k + 1].c) : 0;
                        uint32_t b = (k + 2 < n) ? lower(cps[k + 2].c) : 0;
                        size_t take = 0;
                        if (a == 's' || a == 't' || a == 'm' || a == 'd') take = 2;
                        else if ((a == 'r' || a == 'v') && b == 'e') take = 3;
                        else if (a == 'l' && b == 'l') take = 3;
                        if (take && k + take <= n) k += take;
                    }
                    i = k;
                    matched = true;
                }
            }
            if (!matched) { // punctuation/symbols, optional leading space
                size_t j = i;
                if (cps[j].c == ' ') j++;
                if (j < n && is_not_word(cps[j].c)) {
                    j++;
                    while (j < n && is_not_word(cps[j].c)) j++;
                    while (j < n && is_crlf(cps[j].c)) j++;
                    i = j;
                    matched = true;
                }
            }
            if (!matched) { // \s*[\r\n]+
                size_t j = i;
                while (j < n && is_space(cps[j].c) && !is_crlf(cps[j].c)) j++;
                size_t k = j;
                while (k < n && is_crlf(cps[k].c)) k++;
                if (k > j) { i = k; matched = true; }
            }
            if (!matched) { // \s+(?!\S)
                size_t j = i;
                while (j < n && is_space(cps[j].c)) j++;
                size_t run = j - i;
                size_t take = 0;
                if (j == n) take = run;
                else if (run >= 2) take = run - 1;
                if (take) { i += take; matched = true; }
            }
            if (!matched) { // \s+
                size_t j = i;
                while (j < n && is_space(cps[j].c)) j++;
                if (j > i) { i = j; matched = true; }
            }
            if (!matched) i++;
            spans.emplace_back((size_t)cps[start].off, (size_t)cps[i].off);
            continue;
        }

        // 1) contractions: 's 't 're 've 'm 'll 'd  (case-insensitive)
        if (c0 == '\'' && i + 1 < n) {
            uint32_t a = lower(cps[i + 1].c);
            uint32_t b = (i + 2 < n) ? lower(cps[i + 2].c) : 0;
            size_t take = 0;
            if (a == 's' || a == 't' || a == 'm' || a == 'd') take = 2;
            else if (a == 'r' && b == 'e') take = 3;
            else if (a == 'v' && b == 'e') take = 3;
            else if (a == 'l' && b == 'l') take = 3;
            if (take) { i += take; matched = true; }
        }

        // 2) [^\r\n\p{L}\p{N}]?\p{L}+
        if (!matched) {
            if (is_letter(c0)) {
                i++;
                while (i < n && is_letter(cps[i].c)) i++;
                matched = true;
            } else if (!is_crlf(c0) && !is_letter(c0) && !is_number(c0) &&
                       i + 1 < n && is_letter(cps[i + 1].c)) {
                i += 2;
                while (i < n && is_letter(cps[i].c)) i++;
                matched = true;
            }
        }

        // 3) \p{N}{1,3} (llama3 / llama-bpe / LFM2 / MiniCPM5) or a single digit (Qwen2)
        if (!matched && is_number(c0)) {
            i++;
            if (lfm2 || minicpm5 || llama_bpe) {
                int take = 1;
                while (take < 3 && i < n && is_number(cps[i].c)) {
                    i++;
                    take++;
                }
            }
            matched = true;
        }

        // 4) ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        if (!matched) {
            size_t j = i;
            if (cps[j].c == ' ') j++;
            if (j < n && is_not_word(cps[j].c)) {
                j++;
                while (j < n && is_not_word(cps[j].c)) j++;
                while (j < n && is_crlf(cps[j].c)) j++;
                i = j;
                matched = true;
            }
        }

        // 5) \s*[\r\n]+
        if (!matched) {
            size_t j = i;
            while (j < n && is_space(cps[j].c) && !is_crlf(cps[j].c)) j++;
            size_t k = j;
            while (k < n && is_crlf(cps[k].c)) k++;
            if (k > j) { i = k; matched = true; }
        }

        // 6) \s+(?!\S)  -> greedy run, but with backtracking so the char after it is not \S
        if (!matched) {
            size_t j = i;
            while (j < n && is_space(cps[j].c)) j++;
            size_t run = j - i;
            size_t take = 0;
            if (j == n) take = run;          // whole run reaches end of string
            else if (run >= 2) take = run - 1; // leave one whitespace char for the next match
            if (take) { i += take; matched = true; }
        }

        // 7) \s+
        if (!matched) {
            size_t j = i;
            while (j < n && is_space(cps[j].c)) j++;
            if (j > i) { i = j; matched = true; }
        }

        if (!matched) i++; // safety
        spans.emplace_back((size_t)cps[start].off, (size_t)cps[i].off);
    }
}

std::vector<int32_t> Tokenizer::bpe_span_gemma4(const std::string& word) const {
    // Raw UTF-8 BPE: initial symbols are Unicode codepoints (not GPT-2 bytes);
    // merges are keyed by token ids, identical to the SPM-style BPE reference.
    if (word.empty()) return {};
    if (word.find_first_not_of('\n') == std::string::npos) {
        int32_t id = token_id(word);
        if (id >= 0) return {id};
    }
    struct Sym {
        std::string txt;
        int32_t id;
    };
    std::vector<Sym> syms;
    syms.reserve(word.size());
    for (size_t i = 0; i < word.size();) {
        const unsigned char c = (unsigned char)word[i];
        size_t n = 1;
        if (c >= 0xF0) n = 4;
        else if (c >= 0xE0) n = 3;
        else if (c >= 0xC0) n = 2;
        if (i + n > word.size()) n = 1;
        const std::string ch = word.substr(i, n);
        syms.push_back({ch, token_id(ch)});
        i += n;
    }
    while (syms.size() > 1) {
        int32_t best_rank = INT32_MAX, best_out = -1;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < syms.size(); i++) {
            if (syms[i].id < 0 || syms[i + 1].id < 0) continue;
            const uint64_t k = pair_key(syms[i].id, syms[i + 1].id);
            auto it = merge_rank_.find(k);
            if (it != merge_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
                best_out = merge_out_.at(k);
            }
        }
        if (best_out < 0) break;
        syms[best_i].txt += syms[best_i + 1].txt;
        syms[best_i].id = best_out;
        syms.erase(syms.begin() + (long)best_i + 1);
    }
    std::vector<int32_t> out;
    static const char* hex = "0123456789ABCDEF";
    for (const auto& s : syms) {
        if (s.id >= 0) {
            out.push_back(s.id);
            continue;
        }
        for (unsigned char ch : s.txt) {
            const char buf[7] = {'<', '0', 'x', hex[ch >> 4], hex[ch & 15], '>', 0};
            const int32_t id = token_id(std::string(buf, 6));
            if (id >= 0) out.push_back(id);
        }
    }
    return out;
}

std::vector<int32_t> Tokenizer::bpe_span(const std::string& text, size_t begin, size_t end) const {
    std::vector<int32_t> syms;
    syms.reserve(end - begin);
    for (size_t i = begin; i < end; i++) {
        int32_t id = byte_id_[(size_t)(uint8_t)text[i]];
        if (id < 0) return {}; // unknown byte, caller falls back
        syms.push_back(id);
    }
    while (syms.size() > 1) {
        int32_t best_rank = INT32_MAX, best_out = -1;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < syms.size(); i++) {
            auto it = merge_rank_.find(pair_key(syms[i], syms[i + 1]));
            if (it != merge_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
                best_out = merge_out_.at(pair_key(syms[i], syms[i + 1]));
            }
        }
        if (best_out < 0) break;
        syms[best_i] = best_out;
        syms.erase(syms.begin() + (long)best_i + 1);
    }
    return syms;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool allow_special) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 8);
    // GGUF add_bos_token: the reference prepends BOS to the prompt. Only
    // minicpm5 among the supported families sets it; every other file keeps
    // the historical BOS-free encode (their chat templates add it themselves).
    if (add_bos && bos_id >= 0) out.push_back(bos_id);

    auto emit_plain = [&](size_t b, size_t e) {
        if (b >= e) return;
        std::vector<std::pair<size_t, size_t>> spans;
        pre_tokenize(text.substr(b, e - b), spans);
        for (auto& sp : spans) {
            const size_t sb = b + sp.first, se = b + sp.second;
            if (gemma4) {
                // Replace ASCII spaces by U+2581 (SPM-style BPE) before merging.
                std::string piece;
                piece.reserve((se - sb) + 4);
                for (size_t k = sb; k < se; k++) {
                    if (text[k] == ' ') piece += "\xE2\x96\x81";
                    else piece.push_back(text[k]);
                }
                auto ids = bpe_span_gemma4(piece);
                if (ids.empty()) {
                    for (size_t k = sb; k < se; k++) {
                        const int32_t id = byte_id_[(size_t)(uint8_t)text[k]];
                        if (id >= 0) out.push_back(id);
                    }
                } else {
                    out.insert(out.end(), ids.begin(), ids.end());
                }
                continue;
            }
            if (ignore_merges) {
                // reference behaviour: if the whole pre-token (in GPT-2 byte-encoded form)
                // is a vocab entry, emit that id without running BPE.
                std::string word;
                word.reserve(se - sb);
                for (size_t i = sb; i < se; i++) utf8_append(word, b2u_[(size_t)(uint8_t)text[i]]);
                auto it = tok_id_.find(word);
                if (it != tok_id_.end()) { out.push_back(it->second); continue; }
            }
            auto ids = bpe_span(text, sb, se);
            if (ids.empty()) {
                for (size_t i = sb; i < se; i++) {
                    int32_t id = byte_id_[(size_t)(uint8_t)text[i]];
                    if (id >= 0) out.push_back(id);
                }
            } else {
                out.insert(out.end(), ids.begin(), ids.end());
            }
        }
    };

    if (!allow_special || specials_.empty()) {
        emit_plain(0, text.size());
        return out;
    }

    size_t plain_start = 0;
    size_t i = 0;
    while (i < text.size()) {
        int32_t hit = -1;
        size_t hit_len = 0;
        for (auto& sp : specials_) {
            if (sp.first.size() && i + sp.first.size() <= text.size() &&
                memcmp(text.data() + i, sp.first.data(), sp.first.size()) == 0) {
                hit = sp.second;
                hit_len = sp.first.size();
                break;
            }
        }
        if (hit >= 0) {
            emit_plain(plain_start, i);
            out.push_back(hit);
            i += hit_len;
            plain_start = i;
        } else {
            i++;
        }
    }
    emit_plain(plain_start, text.size());
    return out;
}

std::vector<int32_t> Tokenizer::raw_prompt_ids(const std::string& text) const {
    std::vector<int32_t> ids = encode(text);
    // LFM2 family: the reference tokenizer starts every sequence with BOS. The
    // GGUF may omit add_bos_token (LFM2.5-8B-A1B does), and the chat template
    // already emits BOS itself, so this only applies to raw prompts. A file
    // that sets add_bos_token already produced it in encode(): no duplicate.
    if (lfm2 && bos_id >= 0 && (ids.empty() || ids.front() != bos_id))
        ids.insert(ids.begin(), bos_id);
    return ids;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    out.reserve(ids.size() * 4);
    if (gemma4) {
        // Raw UTF-8 vocab: bypass the GPT-2 byte map and unescape U+2581 -> space.
        for (int32_t id : ids) {
            if (id < 0 || id >= n_vocab) continue;
            if (skip_special && is_special(id)) continue;
            const std::string& s = tok_[(size_t)id];
            if (s.size() == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
                auto hex = [](char c) -> int {
                    if (c >= '0' && c <= '9') return c - '0';
                    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                    return -1;
                };
                const int hi = hex(s[3]), lo = hex(s[4]);
                if (hi >= 0 && lo >= 0) {
                    out.push_back((char)(hi * 16 + lo));
                    continue;
                }
            }
            for (size_t i = 0; i < s.size();) {
                if (i + 2 < s.size() && (unsigned char)s[i] == 0xE2 &&
                    (unsigned char)s[i + 1] == 0x96 && (unsigned char)s[i + 2] == 0x81) {
                    out.push_back(' ');
                    i += 3;
                } else {
                    out.push_back(s[i]);
                    i++;
                }
            }
        }
        return out;
    }
    for (int32_t id : ids) {
        if (id < 0 || id >= n_vocab) continue;
        if (skip_special && is_special(id)) continue;
        const std::string& s = tok_[(size_t)id];
        // Qwen byte-level fallback: a token spelled "<0xC3>" carries the raw byte
        // 0xC3. Without this the bytes show up as U+FFFD in the UI.
        if (s.size() == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            const int hi = hex(s[3]), lo = hex(s[4]);
            if (hi >= 0 && lo >= 0) {
                out.push_back((char)(hi * 16 + lo));
                continue;
            }
        }
        for (size_t i = 0; i < s.size();) {
            uint32_t cp = 0;
            int n = utf8_decode(s, i, &cp);
            if (n <= 0 || cp == 0xFFFDu) { // raw byte inside the token text
                out.push_back(s[i]);
                i++;
                continue;
            }
            auto it = u2b_.find(cp);
            if (it != u2b_.end()) out.push_back((char)it->second);
            else utf8_append(out, cp);
            i += (size_t)n;
        }
    }
    return out;
}

std::string Tokenizer::decode_stream(int32_t id) const {
    if (id < 0 || id >= n_vocab) return {};
    const std::string& s = tok_[(size_t)id];
    if (inkling) {
        // Inkling control tokens are delimiters: the payload is the following
        // text tokens. Hide every structural/content marker even if a GGUF marks
        // one as a normal token. content_text/content_thinking are hidden too;
        // M1 emits the thinking payload inline (INK-040 may split it by id).
        if (s.rfind("<|message_", 0) == 0 || s == "<|end_message|>" ||
            s.rfind("<|content_", 0) == 0 || s.rfind("<|unused_", 0) == 0)
            return {};
    }
    if (muse) {
        // Muse Onyx turn delimiters are handled by token id in gen_run; hide
        // them here so they never leak into visible text even if non-control.
        if (s == "<|start|>" || s == "<|message|>" || s == "<|eom|>" || s == "<|eot|>")
            return {};
    }
    if (gemma4) {
        if (s == "<|turn>" || s == "<turn|>" || s == "<|channel>" || s == "<channel|>" ||
            s == "<|think|>")
            return {};
    }
    if (token_type_[(size_t)id] == 3) {
        // CONTROL tokens are normally invisible, but reasoning and tool-call markers
        // are marked CONTROL in several GGUF conversions (Qwen4/Qwen3.5, DS41, LFM2,
        // MiniCPM5, Gemma4). Hiding </think> or <tool_call> would trap the entire
        // answer and all tool calls inside ThinkStreamSplitter::IN_THINK.
        const bool think_tag = !inkling && !muse && !gemma4 &&
                               (s == "<think>" || s == "</think>");
        const bool xml_tc_tag = !inkling && !muse && !gemma4 &&
                                (s == "<tool_call>" || s == "</tool_call>" ||
                                 s == "<function" || s == "</function>" ||
                                 s == "<parameter" || s == "</parameter>");
        const bool lfm_marker = s == "<|tool_call_start|>" || s == "<|tool_call_end|>";
        const bool minicpm5_tag = minicpm5 && (s == "<function" || s == "</function>" ||
                                               s == "<param" || s == "</param>");
        const bool ds41_tag = ds41 && (s == "<think>" || s == "</think>" || s.find("DSML") != std::string::npos);
        const bool gemma4_tag = gemma4 && (s == "<|tool_call>" || s == "<tool_call|>" || s == "<|\"|>");
        if (!think_tag && !xml_tc_tag && !lfm_marker && !minicpm5_tag && !ds41_tag && !gemma4_tag)
            return {};
    }
    return decode({id}, false);
}

// Native qwen35moe (Ornith) template, taken from the model's GGUF
// `tokenizer.chat_template`: JSON tools + XML call instruction, assistant
// history wrapped in  thinking...</think>, generation prompt opens  thinking.
static std::string chat_prompt_qwen35moe(const std::vector<ChatMsg>& msgs, bool gen, bool thinking,
                                         const std::string& system_block) {
    std::string out;
    size_t start = 0;
    std::string merged;
    if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
        merged = trim_ws_tok(msgs[0].content);
        start = 1;
        if (msgs.size() > 1 && (msgs[1].role == "system" || msgs[1].role == "developer")) {
            merged += "\n" + trim_ws_tok(msgs[1].content);
            start = 2;
        }
    }
    if (!system_block.empty()) {
        out += system_block; // already <|im_start|>system ... <|im_end|>\n
    } else if (!merged.empty()) {
        out += "<|im_start|>system\n" + merged + "<|im_end|>\n";
    }
    for (size_t i = start; i < msgs.size(); i++) {
        const ChatMsg& m = msgs[i];
        if (m.role == "system" || m.role == "developer") continue;
        if (m.role == "user") {
            out += "<|im_start|>user\n" + trim_ws_tok(m.content) + "<|im_end|>\n";
        } else if (m.role == "assistant") {
            std::string content = m.content, reasoning = trim_ws_tok(m.reasoning_content);
            size_t p = content.find("</think>");
            if (p != std::string::npos) {
                reasoning = content.substr(0, p);
                size_t q = reasoning.find("<think>");
                if (q != std::string::npos) reasoning.erase(0, q + 7);
                reasoning = trim_ws_tok(reasoning);
                content = trim_ws_tok(content.substr(p + 8));
            }
            out += "<|im_start|>assistant\n<think>\n" + reasoning + "\n</think>\n\n" + content;
            out += m.tool_calls;
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            if (i == start || msgs[i - 1].role != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n" + m.content + "\n</tool_response>";
            if (i + 1 >= msgs.size() || msgs[i + 1].role != "tool") out += "<|im_end|>\n";
        }
    }
    if (gen) {
        out += "<|im_start|>assistant\n";
        out += thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
    }
    return out;
}

// LiquidAI LFM2 / LFM2.5: plain ChatML, tools listed as `List of tools: [json, ...]`
// in the system message, assistant tool calls wrapped in
// <|tool_call_start|>[name(arg=value, ...)]<|tool_call_end|>, and the generation
// prompt opens  thinking. Mirrors the GGUF's own chat template.
static std::string chat_prompt_lfm(const std::vector<ChatMsg>& msgs, bool gen, bool thinking,
                                   const std::string& system_block, const std::string& bos) {
    std::string out;
    out += bos; // the template starts with bos_token
    size_t start = 0;
    std::string sys;
    if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
        sys = trim_ws_tok(msgs[0].content);
        start = 1;
        if (msgs.size() > 1 && (msgs[1].role == "system" || msgs[1].role == "developer")) {
            sys += "\n" + trim_ws_tok(msgs[1].content);
            start = 2;
        }
    }
    if (!system_block.empty()) {
        out += system_block; // already <|im_start|>system ... <|im_end|>\n
    } else {
        // The GGUF template always injects the reasoning instructions, even when
        // the client sends no system message.
        std::string sysout;
        const char* instr = thinking ? kLfmSysHigh : kLfmSysInstruct;
        static const bool no_instr = getenv("AULTRAI_LFM_NO_SYSINSTR") != nullptr;
        if (instr && *instr && !no_instr) {
            sysout = std::string("CRITICAL INSTRUCTIONS (follow exactly):\n\n") + instr;
            if (!sys.empty()) sysout += "\n\n" + sys;
        } else {
            sysout = sys;
        }
        if (!sysout.empty()) out += "<|im_start|>system\n" + sysout + "<|im_end|>\n";
    }
    long last_asst = -1;
    for (size_t i = start; i < msgs.size(); i++)
        if (msgs[i].role == "assistant") last_asst = (long)i;
    for (size_t i = start; i < msgs.size(); i++) {
        const ChatMsg& m = msgs[i];
        std::string content = m.content;
        if (m.role == "assistant") {
            // the template keeps  thinking only on the final assistant message
            if ((long)i != last_asst) {
                size_t p = content.rfind("</think>");
                if (p != std::string::npos) content = trim_ws_tok(content.substr(p + 8));
            }
            out += "<|im_start|>assistant\n" + content + m.tool_calls + "<|im_end|>\n";
        } else {
            out += "<|im_start|>" + m.role + "\n" + content + "<|im_end|>\n";
        }
    }
    if (gen) out += "<|im_start|>assistant\n<think>";
    return out;
}

const char* Tokenizer::lfm_instructions(bool thinking) const {
    return thinking ? kLfmSysHigh : kLfmSysInstruct;
}

// Recursive Flint: plain special-token turns with no separators, as rendered by
// the GGUF chat template (<|system|>…<|user|>…<|assistant|>…). Tool results are
// observations: <|observation|><tool_response>…</tool_response>.
static std::string chat_prompt_flint(const std::vector<ChatMsg>& msgs, bool gen,
                                     const std::string& system_block) {
    std::string out;
    size_t start = 0;
    if (!system_block.empty()) {
        if (system_block.rfind("<|system|>", 0) == 0) out += system_block;
        else out += "<|system|>" + system_block;
        if (!msgs.empty() && msgs[0].role == "system") start = 1;
    } else if (!msgs.empty() && msgs[0].role == "system") {
        out += "<|system|>" + msgs[0].content;
        start = 1;
    }
    for (size_t i = start; i < msgs.size(); i++) {
        const ChatMsg& m = msgs[i];
        if (m.role == "user") {
            out += "<|user|>" + m.content;
        } else if (m.role == "assistant") {
            out += "<|assistant|>" + m.content + m.tool_calls;
        } else if (m.role == "tool") {
            out += "<|observation|><tool_response>" + m.content + "</tool_response>";
        } else if (m.role == "developer") {
            out += "<|developer|>" + m.content;
        } else {
            out += "<|system|>" + m.content;
        }
    }
    if (gen) out += "<|assistant|>";
    return out;
}

// ---- DeepSeek-R1-Distill-Llama (`llama-bpe`) chat template ----
// Hardcoded port of this file's GGUF `tokenizer.chat_template` (the DeepSeek
// <|User|>/<|Assistant|> template, not the llama3 header template):
//   bos_token + system_prompt (LAST system message, raw, no separator), then
//   per message: user -> <|User|>content; assistant -> <|Assistant|>content
//   <|end_of_sentence|> with any <think>...</think> prefix stripped (content
//   after the last </think>); tool -> <|tool_outputs_begin|><|tool_output_begin|>
//   content<|tool_output_end|> (later outputs newline-joined), closed by
//   <|tool_outputs_end|> after the loop or before a following assistant turn.
// Generation prompt is just <|Assistant|>: the template appends no <think>
// (the model emits its own think block), so enable_thinking has no switch to
// flip here. The bos_token prefix is NOT emitted: encode() prepends it (this
// GGUF sets add_bos_token=true), which yields the identical token stream.
// Markers are spelled with hex escapes: ｜ = U+FF5C, ▁ = U+2581.
static const char kDsUser[] = "<\xEF\xBD\x9C" "User" "\xEF\xBD\x9C" ">";
static const char kDsAssistant[] = "<\xEF\xBD\x9C" "Assistant" "\xEF\xBD\x9C" ">";
static const char kDsEndSentence[] =
    "<\xEF\xBD\x9C" "end" "\xE2\x96\x81" "of" "\xE2\x96\x81" "sentence" "\xEF\xBD\x9C" ">";
static const char kDsToolOutputsBegin[] =
    "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "outputs" "\xE2\x96\x81" "begin" "\xEF\xBD\x9C" ">";
static const char kDsToolOutputBegin[] =
    "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "output" "\xE2\x96\x81" "begin" "\xEF\xBD\x9C" ">";
static const char kDsToolOutputEnd[] =
    "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "output" "\xE2\x96\x81" "end" "\xEF\xBD\x9C" ">";
static const char kDsToolOutputsEnd[] =
    "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "outputs" "\xE2\x96\x81" "end" "\xEF\xBD\x9C" ">";

static std::string chat_prompt_llama_bpe(const std::vector<ChatMsg>& msgs, bool gen,
                                         const std::string& system_block = std::string()) {
    std::string out = system_block;
    // The template scans every message for the system prompt first; the last
    // system message wins and is emitted raw right after the (encode-side) BOS.
    if (out.empty())
        for (const ChatMsg& m : msgs)
            if (m.role == "system" || m.role == "developer") out = m.content;
    bool is_tool = false, output_first = true;
    for (const ChatMsg& m : msgs) {
        if (m.role == "user") {
            is_tool = false;
            out += kDsUser;
            out += m.content;
        } else if (m.role == "assistant") {
            if (m.content.empty() && !m.tool_calls.empty()) {
                // Template tool-call branch. This engine hands us the calls
                // pre-rendered by the caller (m.tool_calls), so they are
                // inserted verbatim after the Assistant header.
                is_tool = false;
                out += kDsAssistant;
                out += m.tool_calls;
                out += kDsEndSentence;
            } else {
                std::string content = m.content;
                const size_t p = content.rfind("</think>");
                if (p != std::string::npos) content = content.substr(p + 8);
                if (is_tool) out += kDsToolOutputsEnd;
                else out += kDsAssistant;
                is_tool = false;
                out += content;
                out += m.tool_calls;
                out += kDsEndSentence;
            }
        } else if (m.role == "tool") {
            is_tool = true;
            if (output_first) {
                out += kDsToolOutputsBegin;
                out += kDsToolOutputBegin;
                output_first = false;
            } else {
                out += "\n";
                out += kDsToolOutputBegin;
            }
            out += m.content;
            out += kDsToolOutputEnd;
        }
        // system/developer were handled above; unknown roles render nothing,
        // matching the template (which has no branch for them).
    }
    if (is_tool) out += kDsToolOutputsEnd;
    if (gen && !is_tool) out += kDsAssistant;
    return out;
}

// ---- Llama 3.x header chat template (`llama` arch, by GGUF signature) ----
// Canonical core of the llama3 instruct template: every message renders as
// <|start_header_id|>role<|end_header_id|>\n\n{trimmed content}<|eot_id|>, and
// the generation prompt is the assistant header. (File-specific extras some
// GGUF templates add - date/tool blocks inside the system turn - are the
// caller's system_block, which this renderer deliberately does not splice in
// ChatML form.) The bos_token prefix comes from encode(), as for DeepSeek.
static std::string chat_prompt_llama3(const std::vector<ChatMsg>& msgs, bool gen,
                                      const std::string& system_block = std::string()) {
    std::string out;
    bool replaced_sys = false;
    if (!system_block.empty()) {
        out += "<|start_header_id|>system<|end_header_id|>\n\n";
        out += trim_ws_tok(system_block);
        out += "<|eot_id|>";
        replaced_sys = true;
    }
    for (const ChatMsg& m : msgs) {
        std::string role = (m.role == "developer") ? "system" : m.role;
        if (replaced_sys && role == "system") {
            replaced_sys = false;
            continue;
        }
        if (role != "system" && role != "user" && role != "assistant" && role != "tool")
            role = "user";
        out += "<|start_header_id|>" + role + "<|end_header_id|>\n\n";
        out += trim_ws_tok(m.content);
        out += m.tool_calls;
        out += "<|eot_id|>";
    }
    if (gen) out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
    return out;
}

// ---- Inkling (`inkling2_loop`) chat template ----
// Hardcoded port of the GGUF `tokenizer.chat_template` (design Q7: no Jinja).
// Keys in tool declarations are sorted recursively and separators are compact,
// matching `tojson(sort_keys=true, separators=(",", ":"))`; tool-call argument
// values keep their object key order, matching `value | tojson(separators=(",", ":"))`.
static void inkling_json_canon(const JV& v, std::string& o) {
    switch (v.type) {
        case JV::NUL: o += "null"; break;
        case JV::BOOL: o += v.b ? "true" : "false"; break;
        case JV::NUM: {
            char b[40];
            snprintf(b, sizeof(b), "%.15g", v.num);
            o += b;
            break;
        }
        case JV::STR: o += jstr(v.str); break;
        case JV::ARR:
            o += '[';
            for (size_t i = 0; i < v.arr.size(); i++) {
                if (i) o += ',';
                inkling_json_canon(v.arr[i], o);
            }
            o += ']';
            break;
        case JV::OBJ: {
            std::vector<size_t> idx(v.obj.size());
            for (size_t i = 0; i < idx.size(); i++) idx[i] = i;
            std::sort(idx.begin(), idx.end(),
                      [&](size_t a, size_t b) { return v.obj[a].first < v.obj[b].first; });
            o += '{';
            for (size_t i = 0; i < idx.size(); i++) {
                if (i) o += ',';
                o += jstr(v.obj[idx[i]].first);
                o += ':';
                inkling_json_canon(v.obj[idx[i]].second, o);
            }
            o += '}';
            break;
        }
    }
}

static std::string inkling_canon_json(const std::string& text, const char* what) {
    if (text.empty()) return "{}";
    JV v;
    if (!json_parse_full(text, v)) fail("Inkling %s is not valid JSON", what);
    std::string o;
    inkling_json_canon(v, o);
    return o;
}

static std::string inkling_compact_json(const std::string& text, const char* what) {
    JV v;
    if (!json_parse_full(text, v)) fail("Inkling %s is not valid JSON", what);
    return jv_json(v); // compact, preserves object key order
}

static double inkling_effort(const std::string& effort) {
    static const struct { const char* name; double value; } kMap[] = {
        {"none", 0.0}, {"minimal", 0.1}, {"low", 0.2}, {"medium", 0.7},
        {"high", 0.9}, {"xhigh", 0.99}, {"max", 0.99},
    };
    const std::string s = trim_ws(effort);
    if (s.empty()) return 0.9;
    for (const auto& m : kMap)
        if (s == m.name) return m.value;
    char* end = nullptr;
    const double v = strtod(s.c_str(), &end);
    if (!end || end == s.c_str() || *end != '\0') fail("Unknown reasoning_effort: %s", effort.c_str());
    if (v < 0.0 || v > 0.99) fail("reasoning_effort must be in [0.0, 0.99]");
    return v;
}

static std::string inkling_effort_block(const std::string& effort) {
    const double v = inkling_effort(effort);
    std::string num;
    if (v == 0.0) {
        num = "0";
    } else {
        char b[40];
        snprintf(b, sizeof(b), "%.15g", v);
        num = b;
    }
    return "<|message_system|><|content_text|>Thinking effort level: " + num + "<|end_message|>";
}

static const char* inkling_role_token(const std::string& role) {
    if (role == "user") return "<|message_user|>";
    if (role == "assistant") return "<|message_model|>";
    if (role == "system") return "<|message_system|>";
    if (role == "tool") return "<|message_tool|>";
    return nullptr;
}

static std::string inkling_tool_call_name(const std::vector<ChatMsg>& msgs, const std::string& id) {
    if (id.empty()) return {};
    for (const ChatMsg& m : msgs) {
        if (m.role != "assistant") continue;
        for (const ChatToolCall& c : m.calls)
            if (c.id == id) return c.name;
    }
    return {};
}

static std::string chat_prompt_inkling(const std::vector<ChatMsg>& msgs,
                                       const std::vector<ChatTool>& tools,
                                       const std::string& reasoning_effort) {
    std::string out;
    if (!tools.empty()) {
        out += "<|message_system|>tool_declare<|content_xml|>[";
        for (size_t i = 0; i < tools.size(); i++) {
            const ChatTool& t = tools[i];
            if (i) out += ',';
            out += "{\"description\":" + jstr(t.description) +
                   ",\"name\":" + jstr(t.name) +
                   ",\"parameters\":" + inkling_canon_json(t.parameters_json, "tool parameters") +
                   ",\"type\":" + jstr(t.type.empty() ? "function" : t.type) + "}";
        }
        out += "]<|end_message|>";
    }

    bool effort_emitted = false;
    for (const ChatMsg& m : msgs) {
        const char* role = inkling_role_token(m.role);
        if (!role) fail("Unknown message role: %s", m.role.c_str());
        if (!effort_emitted && m.role != "system") {
            out += inkling_effort_block(reasoning_effort);
            effort_emitted = true;
        }

        std::string header = role;
        if (m.role == "tool") {
            if (!m.name.empty()) header += m.name;
            else header += inkling_tool_call_name(msgs, m.tool_call_id);
        } else if (m.role == "assistant" && !m.name.empty()) {
            header += m.name;
        }

        if (m.role == "assistant" && !m.reasoning_content.empty())
            out += header + "<|content_thinking|>" + m.reasoning_content + "<|end_message|>";

        if (!m.parts.empty()) {
            for (const ChatPart& p : m.parts) {
                if (p.type.empty() || p.type == "text" || p.type == "input_text") {
                    out += header + "<|content_text|>" + p.text + "<|end_message|>";
                } else if (p.type == "image" || p.type == "input_image" || p.type == "image_url") {
                    if (m.role != "user" && m.role != "tool")
                        fail("Image content is only supported for user and tool messages");
                    out += header + "<|content_image|><|unused_200054|><|end_message|>";
                } else if (p.type == "audio" || p.type == "input_audio" || p.type == "audio_url") {
                    fail("Inkling 2 does not accept audio input");
                } else {
                    fail("Unsupported content part type: %s", p.type.c_str());
                }
            }
        } else if (m.role != "assistant" ||
                   !m.content.empty() || (m.calls.empty() && m.reasoning_content.empty())) {
            out += header + "<|content_text|>" + m.content + "<|end_message|>";
        }

        if (m.role == "assistant" && !m.calls.empty()) {
            for (const ChatToolCall& c : m.calls) {
                if (!m.name.empty() && m.name != c.name)
                    fail("assistant name %s does not match its tool call %s",
                         m.name.c_str(), c.name.c_str());
                std::vector<const ChatToolArg*> args;
                for (const ChatToolArg& a : c.args) args.push_back(&a);
                std::stable_sort(args.begin(), args.end(),
                                 [](const ChatToolArg* a, const ChatToolArg* b) { return a->key < b->key; });
                out += "<|message_model|>" + c.name + "<|content_invoke_tool_json|>{\"name\":" +
                       jstr(c.name) + ",\"args\":{";
                for (size_t k = 0; k < args.size(); k++) {
                    if (k) out += ',';
                    out += jstr(args[k]->key) + ":" +
                           inkling_compact_json(args[k]->value_json, "tool call argument");
                }
                out += "}}<|end_message|>";
            }
        }

        if (m.role == "assistant") out += "<|content_model_end_sampling|>";
    }

    // All-system conversations (or no messages) still carry exactly one effort block.
    if (!effort_emitted) out += inkling_effort_block(reasoning_effort);
    return out;
}

// ---- Meta Muse Glimmer (`muse-glimmer`) Onyx/ATEM chat template ----
// Clean C++ port of the GGUF `tokenizer.chat_template`:
//   [bos] + default-or-custom system block + turns (<|start|>role<|message|>...)
//   + generation prompt `<|start|>assistant`.
// When `add_bos` is true (Muse GGUF default), `encode()` prepends BOS 200000,
// so `bos_prefix` is empty and BOS is never duplicated.
static thread_local std::string g_muse_date_override;

void set_muse_prompt_date_override(const std::string& date) {
    g_muse_date_override = date;
}

static std::string muse_current_date() {
    if (!g_muse_date_override.empty()) {
        if (g_muse_date_override == "none") return {};
        return g_muse_date_override;
    }
    if (const char* env = getenv("AULTRAI_MUSE_DATE")) {
        if (!*env || std::strcmp(env, "none") == 0) return {};
        return std::string(env);
    }
    const std::time_t now = std::time(nullptr);
    std::tm tmv{};
#ifdef _WIN32
    localtime_s(&tmv, &now);
#else
    localtime_r(&now, &tmv);
#endif
    char buf[32];
    if (std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tmv) == 0)
        return "2026-12-15";
    return std::string(buf);
}

static std::string muse_render_content(const ChatMsg& m) {
    if (m.parts.empty()) return m.content;
    std::string o;
    for (const ChatPart& p : m.parts) {
        if (p.type.empty() || p.type == "text" || p.type == "input_text") {
            o += p.text;
        } else if (p.type == "image" || p.type == "input_image" || p.type == "image_url") {
            o += "<|patch|>";
        } else if (p.type == "video" || p.type == "input_video" || p.type == "video_url") {
            o += "<|video|>";
        } else {
            fail("Unsupported Muse content part type: %s", p.type.c_str());
        }
    }
    return o;
}

static std::vector<std::string> muse_tool_namespaces(const std::vector<ChatTool>& tools) {
    std::vector<std::string> seen;
    for (const ChatTool& t : tools) {
        const size_t dot = t.name.find('.');
        const std::string tns = (dot == std::string::npos) ? t.name : t.name.substr(0, dot);
        if (std::find(seen.begin(), seen.end(), tns) == seen.end())
            seen.push_back(tns);
    }
    return seen;
}

static std::string muse_render_tool_defs(const std::vector<ChatTool>& tools) {
    std::string o;
    o += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
    o += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
    o += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n";
    o += "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n";
    o += "</atem:invoke>\n</atem:function_calls>\n\n";
    o += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
         "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
         "parsed with regular expressions.\n";
    o += "Here are the functions available in JSONSchema format:\n";
    o += "// Tool metadata\n";
    for (const std::string& tns : muse_tool_namespaces(tools))
        o += "{\"name\": " + jstr(tns) + ", \"description\": \"\"}\n";
    o += "// Function schemas";
    for (const ChatTool& t : tools) {
        const std::string params = t.parameters_json.empty() ? "{}" : t.parameters_json;
        o += "\n{\"name\": " + jstr(t.name) + ", \"description\": " + jstr(t.description) +
             ", \"parameters\": " + params + "}";
    }
    o += "\n\nHere's an example of how to call a function in the tool set:\n";
    o += "(If the tool namespace is not specified, invoke the function directly as `example_function_name` "
         "rather than `example_tool_name.example_function_name`)\n\n";
    o += "to=example_tool_name.example_function_name\n\n";
    o += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name.example_function_name\">\n";
    o += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n";
    o += "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
         "that can span\n\"multiple\" lines\n</atem:parameter>\n";
    o += "</atem:invoke>\n</atem:function_calls>";
    return o;
}

static std::string muse_render_system_meta(const std::vector<ChatTool>& tools) {
    std::string o = "# Valid recipients: \"self\"";
    if (!tools.empty()) {
        for (const std::string& tns : muse_tool_namespaces(tools))
            o += ", \"" + tns + ".*\"";
    }
    o += ", \"user\".";
    return o;
}

static std::string muse_render_atem(const ChatToolCall& tc) {
    std::string o = "<atem:function_calls>\n<atem:invoke name=\"" + tc.name + "\">\n";
    for (const ChatToolArg& a : tc.args) {
        o += "<atem:parameter name=\"" + a.key + "\">";
        JV v;
        if (json_parse_full(a.value_json, v)) {
            if (v.type == JV::STR) o += v.str;
            else if (v.type == JV::BOOL) o += v.b ? "true" : "false";
            else if (v.type == JV::NUL) o += "null";
            else o += jv_json(v);
        } else {
            o += a.value_json;
        }
        o += "</atem:parameter>\n";
    }
    o += "</atem:invoke>\n</atem:function_calls>";
    return o;
}

static std::string muse_resolve_tool_name(const std::vector<ChatMsg>& msgs, const ChatMsg& m) {
    if (!m.name.empty()) return m.name;
    if (m.tool_call_id.empty()) return {};
    std::string resolved = m.tool_call_id;
    for (const ChatMsg& prev : msgs) {
        for (const ChatToolCall& tc : prev.calls) {
            if (!tc.id.empty() && tc.id == m.tool_call_id)
                resolved = tc.name;
        }
    }
    return resolved;
}

static std::string chat_prompt_muse(const std::vector<ChatMsg>& msgs,
                                    bool add_generation_prompt,
                                    bool enable_thinking,
                                    const std::vector<ChatTool>& tools,
                                    const std::string& reasoning_effort,
                                    const std::string& bos_prefix) {
    const std::string eff = trim_ws_tok(reasoning_effort);
    const std::string rs = !eff.empty() ? eff : (enable_thinking ? "high" : "none");
    const std::string reasoning_line = "Reasoning strength: " + rs + ".";

    bool has_system = false;
    for (const ChatMsg& m : msgs) {
        if (m.role == "system" || m.role == "developer") {
            has_system = true;
            break;
        }
    }

    std::string out = bos_prefix;
    if (!has_system) {
        out += "<|start|>system<|message|>You are a helpful AI assistant.\n"
               "Knowledge cutoff: 2026-01-04.";
        const std::string cd = muse_current_date();
        if (!cd.empty()) out += "\nCurrent date: " + cd + ".";
        out += "\n\n" + reasoning_line;
        if (!tools.empty()) out += "\n\n" + muse_render_tool_defs(tools);
        out += "\n\n" + muse_render_system_meta(tools) + "<|eot|>";
    }

    for (size_t i = 0; i < msgs.size(); i++) {
        const ChatMsg& m = msgs[i];
        const std::string role = (m.role == "developer") ? "system" : m.role;
        const std::string next_role =
            (i + 1 < msgs.size())
                ? (msgs[i + 1].role == "developer" ? std::string("system") : msgs[i + 1].role)
                : std::string();
        const char* end_token = (i + 1 < msgs.size() && next_role == role) ? "<|eom|>" : "<|eot|>";

        if (role == "system") {
            out += "<|start|>system<|message|>" + muse_render_content(m);
            out += "\n\n" + reasoning_line;
            if (!tools.empty()) out += "\n\n" + muse_render_tool_defs(tools);
            out += "\n\n" + muse_render_system_meta(tools) + "<|eot|>";
        } else if (role == "user") {
            out += "<|start|>user<|message|>" + muse_render_content(m) + "<|eot|>";
        } else if (role == "tool") {
            const std::string tname = muse_resolve_tool_name(msgs, m);
            out += "<|start|>tool " + tname + "<|message|><tool_output name=\"" + tname + "\">\n";
            out += muse_render_content(m);
            out += "\n</tool_output><|eot|>";
        } else if (role == "assistant") {
            if (!m.reasoning_content.empty())
                out += "<|start|>assistant to=self<|message|>" + m.reasoning_content + "<|eom|>";
            if (!m.calls.empty()) {
                for (size_t k = 0; k < m.calls.size(); k++) {
                    const ChatToolCall& tc = m.calls[k];
                    out += "<|start|>assistant to=" + tc.name + "<|message|>";
                    out += muse_render_atem(tc);
                    out += (k + 1 == m.calls.size()) ? end_token : "<|eom|>";
                }
            } else {
                out += "<|start|>assistant to=user<|message|>" + muse_render_content(m) + "<|eot|>";
            }
        }
    }

    if (add_generation_prompt)
        out += "<|start|>assistant";
    return out;
}

static std::string muse15_esc(const std::string& v) {
    std::string o;
    o.reserve(v.size() + 8);
    for (size_t i = 0; i < v.size();) {
        if (i + 2 <= v.size() && v.compare(i, 2, "<|") == 0) {
            o += "< |";
            i += 2;
        } else if (i + 7 <= v.size() && v.compare(i, 7, "<image>") == 0) {
            o += "< image>";
            i += 7;
        } else if (i + 7 <= v.size() && v.compare(i, 7, "<video>") == 0) {
            o += "< video>";
            i += 7;
        } else {
            o.push_back(v[i++]);
        }
    }
    return o;
}

static std::string muse15_replace_ci_effort(const std::string& s) {
    std::string o = s;
    const struct { const char* from; const char* to; } kRep[] = {
        {"Reasoning effort", "Reasoning strength"},
        {"Reasoning Effort", "Reasoning Strength"},
        {"reasoning effort", "reasoning strength"},
        {"REASONING EFFORT", "REASONING STRENGTH"},
    };
    for (const auto& r : kRep) {
        const size_t fl = std::strlen(r.from), tl = std::strlen(r.to);
        size_t pos = 0;
        while ((pos = o.find(r.from, pos)) != std::string::npos) {
            o.replace(pos, fl, r.to);
            pos += tl;
        }
    }
    return o;
}

static bool muse15_has_reasoning_strength(const std::string& s) {
    std::string low = s;
    for (char& c : low)
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return low.find("reasoning strength:") != std::string::npos;
}

static std::string muse15_render_content(const ChatMsg& m) {
    if (m.parts.empty()) return muse15_esc(m.content);
    std::string o;
    for (const ChatPart& p : m.parts) {
        if (p.type.empty() || p.type == "text" || p.type == "input_text" || p.type == "output_text") {
            o += muse15_esc(p.text);
        } else if (p.type == "image" || p.type == "input_image" || p.type == "image_url") {
            o += "<|patch|>";
        } else if (p.type == "video" || p.type == "input_video" || p.type == "video_url") {
            o += "<|video|>";
        } else {
            fail("Unsupported Muse content part type: %s", p.type.c_str());
        }
    }
    return o;
}

static std::string muse15_schema_params(const std::string& raw) {
    const std::string t = trim_ws_tok(raw);
    if (t.empty() || t == "{}")
        return "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    JV v;
    if (json_parse_full(t, v) && v.type == JV::OBJ) {
        if (!v.get("additionalProperties")) {
            std::string j = jv_json(v);
            if (!j.empty() && j.back() == '}') {
                j.pop_back();
                if (j.size() > 1) j += ", ";
                j += "\"additionalProperties\": false}";
                return muse15_esc(j);
            }
        }
        return muse15_esc(jv_json(v));
    }
    return muse15_esc(t);
}

static std::string muse15_render_tool_defs(const std::vector<ChatTool>& tools) {
    std::string o;
    o += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
    o += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
    o += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n";
    o += "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n";
    o += "</atem:invoke>\n</atem:function_calls>\n\n";
    o += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
         "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
         "parsed with regular expressions.\n";
    o += "Here are the functions available in JSONSchema format:\n";
    o += "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
    for (const ChatTool& t : tools) {
        o += "\n{\"name\": " + muse15_esc(jstr(t.name)) +
             ", \"description\": " + muse15_esc(jstr(t.description)) +
             ", \"parameters\": " + muse15_schema_params(t.parameters_json) + "}";
    }
    o += "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each "
         "call as its own message (one tool call per message) in consecutive messages, as shown below:\n";
    o += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` "
         "rather than `example_tool_name_1.example_function_name_1`)\n\n";
    o += "to=example_tool_name_1.example_function_name_1\n\n";
    o += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n";
    o += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n";
    o += "</atem:invoke>\n</atem:function_calls>\n\n";
    o += "to=example_tool_name_2.example_function_name_2\n\n";
    o += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n";
    o += "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
         "that can span\n\"multiple\" lines\n</atem:parameter>\n";
    o += "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n";
    o += "</atem:invoke>\n</atem:function_calls>\n\n";
    o += "Tool Use Constraints:\n";
    o += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them "
         "across separate messages in the same assistant turn, one per message.";
    return o;
}

static std::string muse15_render_valid_recipients(const std::vector<ChatTool>& tools) {
    std::string o = "Use the appropriate recipient for each message:\n\n"
                    "- \"self\": private reasoning and tool planning.\n"
                    "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
                    "including messages sent to the user before or between tool calls.\n";
    std::string rec = "\"self\", \"commentary\"";
    if (!tools.empty()) {
        o += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
        rec += ", \"[func_name] (e.g., " + tools.front().name + ")\"";
    }
    o += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question "
         "that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n";
    o += "# Valid recipients: " + rec + ", \"user\".";
    return o;
}

static std::string chat_prompt_muse15(const std::vector<ChatMsg>& msgs,
                                      bool add_generation_prompt,
                                      bool enable_thinking,
                                      const std::vector<ChatTool>& tools,
                                      const std::string& reasoning_effort,
                                      const std::string& bos_prefix) {
    const std::string eff = trim_ws_tok(reasoning_effort);
    std::string rs = enable_thinking ? "256" : "8";
    if (eff == "none" || eff == "minimal" || eff == "low" || eff == "8") rs = "8";
    else if (eff == "medium" || eff == "32") rs = "32";
    else if (eff == "high" || eff == "256") rs = "256";
    else if (eff == "xhigh" || eff == "max" || eff == "512") rs = "512";

    size_t rest_start = 0;
    std::string instructions;
    if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
        instructions = muse15_replace_ci_effort(muse15_render_content(msgs[0]));
        rest_start = 1;
    }

    std::string sys = "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                      "Knowledge cutoff: 2026-02-28.";
    const std::string cd = muse_current_date();
    if (!cd.empty()) sys += "\n\nCurrent date: " + cd + ".";
    if (!instructions.empty()) sys += "\n\n" + instructions;
    if (!tools.empty()) sys += "\n\n" + muse15_render_tool_defs(tools);
    if (!muse15_has_reasoning_strength(instructions))
        sys += "\n\nReasoning strength: " + rs + ".";
    sys += "\n\n" + muse15_render_valid_recipients(tools);

    std::string out = bos_prefix + "<|start|>system<|message|>" + sys + "<|eot|>";

    for (size_t i = rest_start; i < msgs.size(); i++) {
        const ChatMsg& m = msgs[i];
        const std::string& role = m.role;
        const char* end_token =
            (i + 1 < msgs.size() && msgs[i + 1].role == role) ? "<|eom|>" : "<|eot|>";

        if (role == "system" || role == "developer") {
            out += "<|start|>" + role + "<|message|>" + muse15_render_content(m) + "<|eot|>";
        } else if (role == "user") {
            out += "<|start|>user<|message|>" + muse15_render_content(m) + "<|eot|>";
        } else if (role == "tool") {
            const std::string tname = muse_resolve_tool_name(msgs, m);
            out += "<|start|>tool " + tname + "<|message|><tool_output name=\"" + tname + "\">\n";
            out += muse15_render_content(m);
            out += "\n</tool_output><|eot|>";
        } else if (role == "assistant") {
            if (!m.reasoning_content.empty())
                out += "<|start|>assistant to=self<|message|>" + muse15_esc(m.reasoning_content) + "<|eom|>";
            const std::string body = muse15_render_content(m);
            if (!m.calls.empty()) {
                if (!body.empty())
                    out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                for (size_t k = 0; k < m.calls.size(); k++) {
                    const ChatToolCall& tc = m.calls[k];
                    out += "<|start|>assistant to=" + tc.name + "<|message|>";
                    out += muse_render_atem(tc);
                    out += (k + 1 == m.calls.size()) ? end_token : "<|eom|>";
                }
            } else if (!body.empty() || m.reasoning_content.empty()) {
                out += "<|start|>assistant to=user<|message|>" + body + "<|eot|>";
            }
        }
    }

    if (add_generation_prompt)
        out += "<|start|>assistant";
    return out;
}

// IBM Granite 4.x: <|start_of_role|>role<|end_of_role|>content<|end_of_text|>
// turns (the GGUF's own template). A system turn is always present; the
// template supplies its default text when the caller did not set one.
static std::string chat_prompt_granite(const std::vector<ChatMsg>& msgs, bool gen,
                                       const std::string& system_block) {
    static const char* kDefaultSystem =
        "You are a helpful assistant. Please ensure responses are professional, accurate, and safe.";
    std::string sys = system_block;
    for (const ChatMsg& m : msgs) {
        if (m.role != "system" && m.role != "developer") continue;
        if (!sys.empty()) sys += "\n";
        sys += m.content;
    }
    if (sys.empty()) sys = kDefaultSystem;
    std::string out = "<|start_of_role|>system<|end_of_role|>" + sys + "<|end_of_text|>\n";
    for (const ChatMsg& m : msgs) {
        if (m.role == "system" || m.role == "developer") continue;
        std::string role = (m.role == "tool") ? "user" : m.role;
        if (role != "user" && role != "assistant") role = "user";
        out += "<|start_of_role|>" + role + "<|end_of_role|>" + m.content;
        if (!m.tool_calls.empty()) out += m.tool_calls;
        out += "<|end_of_text|>\n";
    }
    if (gen) out += "<|start_of_role|>assistant<|end_of_role|>";
    return out;
}

// DeepSeek-R1-distill template (the GGUF `tokenizer.chat_template` of the
// R1-Distill-Qwen files): bos + raw system prompt, <｜User｜> turns with no
// trailing marker, assistant content stripped to after </think> and closed by
// <｜end▁of▁sentence｜>, tool outputs wrapped in tool▁outputs markers. The
// generation prompt is a bare <｜Assistant｜> - the distill emits <think> as
// its first tokens by training, so no think prefill is added. One deviation:
// the GGUF template emits <｜tool▁calls▁end｜> only from the second call on
// (upstream quirk); here the block is closed once after all calls.
static std::string chat_prompt_r1_qwen(const std::vector<ChatMsg>& msgs, bool gen,
                                       const std::string& system_block, const std::string& bos) {
    // UTF-8 bytes: ｜ = EF BD 9C, ▁ = E2 96 81. Split literals so a hex escape
    // never runs into a following hex letter.
    static const char* const kUser = "<\xEF\xBD\x9C" "User" "\xEF\xBD\x9C" ">";
    static const char* const kAssistant = "<\xEF\xBD\x9C" "Assistant" "\xEF\xBD\x9C" ">";
    static const char* const kEnd = "<\xEF\xBD\x9C" "end" "\xE2\x96\x81" "of" "\xE2\x96\x81" "sentence" "\xEF\xBD\x9C" ">";
    static const char* const kCallsBegin = "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "calls" "\xE2\x96\x81" "begin" "\xEF\xBD\x9C" ">";
    static const char* const kCallsEnd = "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "calls" "\xE2\x96\x81" "end" "\xEF\xBD\x9C" ">";
    static const char* const kCallBegin = "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "call" "\xE2\x96\x81" "begin" "\xEF\xBD\x9C" ">";
    static const char* const kCallEnd = "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "call" "\xE2\x96\x81" "end" "\xEF\xBD\x9C" ">";
    static const char* const kToolSep = "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "sep" "\xEF\xBD\x9C" ">";
    static const char* const kOutputsBegin = "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "outputs" "\xE2\x96\x81" "begin" "\xEF\xBD\x9C" ">";
    static const char* const kOutputsEnd = "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "outputs" "\xE2\x96\x81" "end" "\xEF\xBD\x9C" ">";
    static const char* const kOutputBegin = "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "output" "\xE2\x96\x81" "begin" "\xEF\xBD\x9C" ">";
    static const char* const kOutputEnd = "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "output" "\xE2\x96\x81" "end" "\xEF\xBD\x9C" ">";
    std::string out = bos; // the template starts with {{bos_token}}
    std::string sys = system_block; // caller-rendered tools system, verbatim
    if (sys.empty())
        for (const ChatMsg& m : msgs)
            if (m.role == "system" || m.role == "developer") sys = m.content; // last wins, as in the template
    out += sys;
    bool is_tool = false, is_output_first = true;
    for (const ChatMsg& m : msgs) {
        if (m.role == "system" || m.role == "developer") continue;
        if (m.role == "user") {
            is_tool = false;
            out += kUser;
            out += m.content;
        } else if (m.role == "assistant") {
            if (!m.calls.empty()) {
                is_tool = false;
                out += kAssistant;
                out += kCallsBegin;
                bool first = true;
                for (const ChatToolCall& c : m.calls) {
                    if (!first) out += "\n";
                    first = false;
                    std::vector<const ChatToolArg*> args;
                    for (const ChatToolArg& a : c.args) args.push_back(&a);
                    std::stable_sort(args.begin(), args.end(),
                                     [](const ChatToolArg* a, const ChatToolArg* b) {
                                         return a->key < b->key;
                                     });
                    std::string argjson = "{";
                    for (size_t k = 0; k < args.size(); k++) {
                        if (k) argjson += ',';
                        argjson += jstr(args[k]->key) + ":" + args[k]->value_json;
                    }
                    argjson += '}';
                    out += kCallBegin;
                    out += "function"; // tool['type'] in the GGUF template
                    out += kToolSep;
                    out += c.name + "\n```json\n" + argjson + "\n```";
                    out += kCallEnd;
                }
                out += kCallsEnd;
                out += kEnd;
            } else if (m.content.empty() && !m.tool_calls.empty()) {
                is_tool = false;
                out += kAssistant;
                out += m.tool_calls;
                out += kEnd;
            } else if (is_tool) {
                out += kOutputsEnd;
                out += m.content;
                out += kEnd;
                is_tool = false;
            } else {
                std::string content = m.content;
                const size_t p = content.rfind("</think>");
                if (p != std::string::npos) content = content.substr(p + 8); // split('</think>')[-1]
                out += kAssistant;
                out += content;
                out += kEnd;
            }
        } else if (m.role == "tool") {
            is_tool = true;
            if (is_output_first) {
                out += kOutputsBegin;
                is_output_first = false;
            } else {
                out += "\n";
            }
            out += kOutputBegin;
            out += m.content;
            out += kOutputEnd;
        }
    }
    if (is_tool) out += kOutputsEnd;
    if (gen && !is_tool) out += kAssistant;
    return out;
}

// Google Gemma 4 (`gemma4`) chat template (<|turn>roles, thinking channel,
// Gemma tool DSL). BOS is supplied by encode() (add_bos_token=true).
static std::string chat_prompt_gemma4(const std::vector<ChatMsg>& msgs,
                                      bool add_generation_prompt, bool enable_thinking,
                                      const std::string& system_block,
                                      const std::vector<ChatTool>& tools) {
    std::string out;
    size_t start = 0;
    const bool has_sys = !msgs.empty() &&
                         (msgs[0].role == "system" || msgs[0].role == "developer");
    if (enable_thinking || !tools.empty() || has_sys) {
        out += "<|turn>system\n";
        if (enable_thinking) out += "<|think|>\n";
        if (has_sys) {
            out += trim_ws_tok(msgs[0].content);
            start = 1;
        } else if (!system_block.empty()) {
            out += trim_ws_tok(system_block);
        }
        // Tool declarations use the Gemma <|tool>name{...}<tool|> DSL.
        for (const auto& t : tools) {
            out += "<|tool>" + t.name + "{";
            if (!t.description.empty()) out += "description:<|\"|>" + t.description + "<|\"|>";
            const std::string& pj = t.parameters_json;
            if (!pj.empty() && pj != "{}") {
                if (!t.description.empty() && pj.size() > 2) out += ",";
                std::string body = pj;
                size_t a = body.find_first_not_of(" \t\r\n");
                size_t b = body.find_last_not_of(" \t\r\n");
                if (a != std::string::npos) body = body.substr(a, b - a + 1);
                if (body.size() >= 2 && body.front() == '{' && body.back() == '}')
                    body = body.substr(1, body.size() - 2);
                out += body;
            }
            out += "}<tool|>";
        }
        out += "<turn|>\n";
    }
    bool prev_non_tool_assistant = false;
    for (size_t i = start; i < msgs.size(); i++) {
        const ChatMsg& m = msgs[i];
        if (m.role == "tool") {
            std::string body = trim_ws_tok(m.content);
            std::string name = m.name.empty() ? "unknown" : m.name;
            out += "<|tool_response>response:" + name + "{value:<|\"|>" + body + "<|\"|>}";
            out += "<tool_response|>";
            if (i + 1 >= msgs.size() || msgs[i + 1].role != "tool") {
                out += "<turn|>\n";
                prev_non_tool_assistant = false;
            }
            continue;
        }
        if (m.role == "system" || m.role == "developer") continue;
        const std::string role = (m.role == "assistant") ? "model" : m.role;
        const bool continue_same =
            (role == "model" && prev_non_tool_assistant);
        if (!continue_same) out += "<|turn>" + role + "\n";
        if (!m.reasoning_content.empty()) {
            out += "<|channel>thought\n" + trim_ws_tok(m.reasoning_content) + "\n<channel|>";
        }
        if (!m.tool_calls.empty()) {
            out += m.tool_calls;
            if (!m.content.empty()) out += trim_ws_tok(m.content);
            if (i + 1 >= msgs.size() || msgs[i + 1].role != "tool") {
                out += "<turn|>\n";
                prev_non_tool_assistant = false;
            } else {
                prev_non_tool_assistant = true;
            }
            continue;
        }
        if (!m.parts.empty()) {
            std::string body;
            for (const auto& p : m.parts) {
                if (p.type.empty() || p.type == "text" || p.type == "input_text") body += p.text;
                else if (p.type == "image" || p.type == "image_url") body += "<|image|>";
                else if (p.type == "audio" || p.type == "input_audio") body += "<|audio|>";
                else if (p.type == "video") body += "<|video|>";
                else body += p.text;
            }
            out += trim_ws_tok(body);
        } else {
            out += trim_ws_tok(m.content);
        }
        out += "<turn|>\n";
        prev_non_tool_assistant = (m.role == "assistant");
    }
    if (add_generation_prompt) {
        out += "<|turn>model\n";
        if (!enable_thinking) out += "<|channel>thought\n<channel|>";
    }
    return out;
}

std::string Tokenizer::chat_prompt(const std::vector<ChatMsg>& msgs, bool add_generation_prompt,
                                  bool enable_thinking, const std::string& system_block,
                                  const std::vector<ChatTool>& tools,
                                  const std::string& reasoning_effort) const {
    if (gemma4)
        return chat_prompt_gemma4(msgs, add_generation_prompt, enable_thinking, system_block, tools);
    if (ds41)
        return chat_prompt_ds41(msgs, add_generation_prompt, enable_thinking, system_block, tools, reasoning_effort);
    if (inkling)
        return chat_prompt_inkling(msgs, tools, reasoning_effort);
    if (muse15)
        return chat_prompt_muse15(msgs, add_generation_prompt, enable_thinking, tools,
                                  reasoning_effort,
                                  (!add_bos && bos_id >= 0) ? token_str(bos_id) : std::string());
    if (muse)
        return chat_prompt_muse(msgs, add_generation_prompt, enable_thinking, tools,
                                reasoning_effort,
                                (!add_bos && bos_id >= 0) ? token_str(bos_id) : std::string());
    if (granite) return chat_prompt_granite(msgs, add_generation_prompt, system_block);
    if (r1_qwen_template)
        return chat_prompt_r1_qwen(msgs, add_generation_prompt, system_block,
                                   bos_id >= 0 ? token_str(bos_id) : std::string());
    if (flint)
        return chat_prompt_flint(msgs, add_generation_prompt, system_block);
    if (lfm2)
        return chat_prompt_lfm(msgs, add_generation_prompt, enable_thinking, system_block,
                               bos_id >= 0 ? token_str(bos_id) : std::string());
    if (qwen35moe)
        return chat_prompt_qwen35moe(msgs, add_generation_prompt, enable_thinking, system_block);
    if (ds_chat)
        return chat_prompt_llama_bpe(msgs, add_generation_prompt, system_block);
    if (llama3_chat)
        return chat_prompt_llama3(msgs, add_generation_prompt, system_block);
    if (hy3_tok)
        return chat_prompt_hy_v3(msgs, add_generation_prompt, enable_thinking, system_block,
                                 tools, reasoning_effort);
    std::string out;
    // MiniCPM5's chat template begins with {{- bos_token }}. 15B sets add_bos_token=true
    // (handled in encode()), whereas 2B sets add_bos_token=false and emits BOS here.
    if (minicpm5 && !add_bos && bos_id >= 0) out += token_str(bos_id);
    size_t start = 0;
    // NOTE: the GGUF chat template has no reasoning-effort block. Injecting an
    // "xhigh" system prompt here made small models deliberate for thousands of
    // tokens on trivial questions (minutes of visible "thinking" before any
    // answer), so the system message is passed through unchanged.
    if (!system_block.empty()) {
        // Fully rendered system message (used when the client sends tools, whose
        // rendering depends on the model family).
        out += system_block;
        if (!msgs.empty() && msgs[0].role == "system") start = 1;
    } else if (!msgs.empty() && msgs[0].role == "system") {
        out += "<|im_start|>system\n" + msgs[0].content + "<|im_end|>\n";
        start = 1;
    }
    for (size_t i = start; i < msgs.size(); i++) {
        const auto& m = msgs[i];
        if (m.role == "assistant" && !m.tool_calls.empty()) {
            out += "<|im_start|>assistant";
            const std::string c = trim_ws_tok(m.content);
            if (!c.empty()) out += "\n" + c + "\n";
            out += m.tool_calls;
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            // Consecutive tool results share one user turn, wrapped in <tool_response>.
            if (i == start || msgs[i - 1].role != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n" + m.content + "\n</tool_response>";
            if (i + 1 >= msgs.size() || msgs[i + 1].role != "tool") out += "<|im_end|>\n";
        } else if (vision_chat && !m.parts.empty()) {
            // Qwen4 render_content: text and media stay in request order.
            out += "<|im_start|>" + m.role + "\n";
            for (const ChatPart& p : m.parts) {
                if (p.type.empty() || p.type == "text" || p.type == "input_text") {
                    out += p.text;
                } else if (p.type == "image" || p.type == "input_image" || p.type == "image_url") {
                    out += "<|vision_start|><|image_pad|><|vision_end|>";
                } else {
                    fail("Unsupported content part type: %s", p.type.c_str());
                }
            }
            out += "<|im_end|>\n";
        } else {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
        if (!enable_thinking) out += "<think>\n\n</think>\n\n";
        else if (qwen35_template || minicpm5) out += "<think>\n";
    }
    return out;
}

} // namespace aul
#include "model/ds41_chat.inc"
#include "model/hy_v3_chat.inc"
