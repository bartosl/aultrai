#include "tokenizer.h"
#include "lfm_sysprompt.h"
#include "unicode_tables.h"
#include <algorithm>
#include <cstdlib>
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

// ASCII lowercase for the contraction rule
inline uint32_t lower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

// Jinja's `trim` filter (whitespace only, used by the chat templates)
inline std::string trim_ws(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) b++;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) e--;
    return s.substr(b, e - b);
}

struct CP { uint32_t c; uint32_t off; }; // off = byte offset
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
    {
        const std::string arch = g.get<std::string>("general.architecture", "");
        // Qwen3-Coder-Next (and Qwen3.5) emit <tool_call><function=..><parameter=..>,
        // Qwen3 dense emits a JSON object inside <tool_call>.
        xml_tools = (arch == "qwen3next" || arch == "qwen35" || arch == "qwen35moe" ||
                     arch == "qwen4exp");
        qwen35moe = (arch == "qwen35moe");
        lfm2 = (pre_type == "lfm2");
        flint = (pre_type == "flint");
    }
    eos_id = (int32_t)g.get<int64_t>("tokenizer.ggml.eos_token_id", -1);
    bos_id = (int32_t)g.get<int64_t>("tokenizer.ggml.bos_token_id", -1);
    pad_id = (int32_t)g.get<int64_t>("tokenizer.ggml.padding_token_id", -1);
    if (auto* eog = g.find_kv("tokenizer.ggml.eog_token_ids");
        eog && eog->type == GGUF_ARRAY) {
        for (const auto& e : eog->as_a()) eog_ids_.push_back((int32_t)e.as_i());
    }
    if (eog_ids_.empty() && eos_id >= 0) eog_ids_.push_back(eos_id);
    im_start_id = token_id("<|im_start|>");
    im_end_id = token_id("<|im_end|>");
    think_open_id = token_id("<think>");

    for (int32_t i = 0; i < n_vocab; i++) {
        uint8_t t = token_type_[(size_t)i];
        if (t == 3 || t == 4) specials_.emplace_back(tok_[(size_t)i], i);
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

        if (flint) {
            // Recursive Flint pre-tokenizer ("flint" in llama.cpp):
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

        // 3) \p{N}{1,3} (llama3 / LFM2) or a single digit (Qwen2)
        if (!matched && is_number(c0)) {
            i++;
            if (lfm2) {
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

    auto emit_plain = [&](size_t b, size_t e) {
        if (b >= e) return;
        std::vector<std::pair<size_t, size_t>> spans;
        pre_tokenize(text.substr(b, e - b), spans);
        for (auto& sp : spans) {
            auto ids = bpe_span(text, b + sp.first, b + sp.second);
            if (ids.empty()) {
                for (size_t i = b + sp.first; i < b + sp.second; i++) {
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

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    out.reserve(ids.size() * 4);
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
    if (token_type_[(size_t)id] == 3) {
        // CONTROL tokens are normally invisible, but LFM2's tool-call markers are
        // control tokens too and the server needs to see them to parse the call.
        const std::string& s = tok_[(size_t)id];
        if (s != "<|tool_call_start|>" && s != "<|tool_call_end|>") return {};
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
        merged = trim_ws(msgs[0].content);
        start = 1;
        if (msgs.size() > 1 && (msgs[1].role == "system" || msgs[1].role == "developer")) {
            merged += "\n" + trim_ws(msgs[1].content);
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
            out += "<|im_start|>user\n" + trim_ws(m.content) + "<|im_end|>\n";
        } else if (m.role == "assistant") {
            std::string content = m.content, reasoning;
            size_t p = content.find("</think>");
            if (p != std::string::npos) {
                reasoning = content.substr(0, p);
                size_t q = reasoning.find("<think>");
                if (q != std::string::npos) reasoning.erase(0, q + 7);
                reasoning = trim_ws(reasoning);
                content = trim_ws(content.substr(p + 8));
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
        sys = trim_ws(msgs[0].content);
        start = 1;
        if (msgs.size() > 1 && (msgs[1].role == "system" || msgs[1].role == "developer")) {
            sys += "\n" + trim_ws(msgs[1].content);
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
                if (p != std::string::npos) content = trim_ws(content.substr(p + 8));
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
        out += system_block; // already <|system|>… (tools preamble included)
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

std::string Tokenizer::chat_prompt(const std::vector<ChatMsg>& msgs, bool add_generation_prompt,
                                  bool enable_thinking, const std::string& system_block) const {
    if (flint)
        return chat_prompt_flint(msgs, add_generation_prompt, system_block);
    if (lfm2)
        return chat_prompt_lfm(msgs, add_generation_prompt, enable_thinking, system_block,
                               bos_id >= 0 ? token_str(bos_id) : std::string());
    if (qwen35moe)
        return chat_prompt_qwen35moe(msgs, add_generation_prompt, enable_thinking, system_block);
    std::string out;
    size_t start = 0;
    // Qwen3.5/3.8 default (thinking) template injects the reasoning-effort system prompt.
    static const char* kReasoning =
        "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
        "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
    if (!system_block.empty()) {
        // Fully rendered system message (used when the client sends tools, whose
        // rendering depends on the model family).
        out += system_block;
        if (!msgs.empty() && msgs[0].role == "system") start = 1;
    } else if (enable_thinking && qwen35_template) {
        out += "<|im_start|>system\n";
        out += kReasoning;
        if (!msgs.empty() && msgs[0].role == "system") {
            out += "\n\n" + msgs[0].content;
            start = 1;
        }
        out += "<|im_end|>\n";
    } else if (!msgs.empty() && msgs[0].role == "system") {
        out += "<|im_start|>system\n" + msgs[0].content + "<|im_end|>\n";
        start = 1;
    }
    for (size_t i = start; i < msgs.size(); i++) {
        const auto& m = msgs[i];
        if (m.role == "assistant" && !m.tool_calls.empty()) {
            out += "<|im_start|>assistant";
            const std::string c = trim_ws(m.content);
            if (!c.empty()) out += "\n" + c + "\n";
            out += m.tool_calls;
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            // Consecutive tool results share one user turn, wrapped in <tool_response>.
            if (i == start || msgs[i - 1].role != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n" + m.content + "\n</tool_response>";
            if (i + 1 >= msgs.size() || msgs[i + 1].role != "tool") out += "<|im_end|>\n";
        } else {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
        if (!enable_thinking) out += "<think>\n\n</think>\n\n";
        else if (qwen35_template) out += "<think>\n";
    }
    return out;
}

} // namespace aul
