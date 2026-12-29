#include "model/ds41_chat.h"
// Generated module split from server.cpp (2026-10-31 refactor); edit as a normal module.
#include "server/routes.h"
#include "server/app.h"
#include "server/chats.h"
#include "server/gen.h"
#include "server/image_input.h"
#include "server/model_caps.h"
#include "server/json.h"
#include "server/models.h"
#include "model/sampling_defaults.h"
#include "server/sampling_gguf.h"
#include "server/tools.h"
#include "server/v1_trace.h"
#include "model.h"
#include <httplib.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ctime>

namespace aul {

static bool reject_loading_or_unloaded(App& app, httplib::Response& res) {
    if (app.load_state.load() == 1) {
        res.status = 503;
        res.set_content("{\"error\":{\"message\":\"model is loading\"}}", "application/json");
        return true;
    }
    if (!app.engine) {
        res.status = 503;
        res.set_content("{\"error\":{\"message\":\"no model loaded\"}}", "application/json");
        return true;
    }
    return false;
}

// Resolve one request's sampling values: the architecture table fills every
// field the JSON omits, AULTRAI_REPEAT_PENALTY overrides the table value, and an
// explicit request field always wins. Pure apart from the env override + log.
struct ResolvedSampling {
    float temp = 0.7f;
    float top_p = 0.9f;
    int top_k = 40;
    float presence = 0.0f;
    float frequency = 0.0f;
    float repetition = 1.0f;
};

static ResolvedSampling resolve_sampling(const std::string& arch, bool thinking, const JV& j,
                                         const VendorSampling* vs = nullptr) {
    SamplingDefaults d = sampling_defaults_for(arch, thinking);
    if (vs) apply_vendor_sampling(*vs, d);
    ResolvedSampling r;
    r.temp = d.temp;
    r.top_p = d.top_p;
    r.top_k = d.top_k;
    r.presence = d.presence_penalty;
    r.frequency = d.frequency_penalty;
    r.repetition = d.repetition_penalty;
    if (auto* v = j.get("temperature")) r.temp = (float)v->n(r.temp);
    if (auto* v = j.get("top_p")) r.top_p = (float)v->n(r.top_p);
    if (auto* v = j.get("top_k")) r.top_k = (int)v->n(r.top_k);
    if (auto* v = j.get("presence_penalty")) r.presence = (float)v->n(r.presence);
    if (auto* v = j.get("frequency_penalty")) r.frequency = (float)v->n(r.frequency);
    if (const char* rp = getenv("AULTRAI_REPEAT_PENALTY")) r.repetition = (float)atof(rp);
    if (auto* v = j.get("repeat_penalty")) r.repetition = (float)v->n(r.repetition);
    if (auto* v = j.get("repetition_penalty")) r.repetition = (float)v->n(r.repetition);
    // One line per request: what the request actually resolved to after the
    // vendor table and the request fields. This is the audit trail for the
    // "penalties are on" check.
    logi("[sampling] arch=%s thinking=%d temp=%.2f top_p=%.2f top_k=%d presence=%.2f "
         "frequency=%.2f repetition=%.3f",
         arch.c_str(), thinking ? 1 : 0, (double)r.temp, (double)r.top_p, r.top_k,
         (double)r.presence, (double)r.frequency, (double)r.repetition);
    return r;
}


namespace {

struct MuseDateGuard {
    bool active = false;
    void set(const std::string& d) {
        set_muse_prompt_date_override(d);
        active = true;
    }
    ~MuseDateGuard() {
        if (active) set_muse_prompt_date_override("");
    }
};

static bool is_iso_date_10(const std::string& s, size_t pos) {
    if (pos + 10 > s.size()) return false;
    auto dig = [&](size_t k) { return s[pos + k] >= '0' && s[pos + k] <= '9'; };
    return dig(0) && dig(1) && dig(2) && dig(3) && s[pos + 4] == '-' &&
           dig(5) && dig(6) && s[pos + 7] == '-' && dig(8) && dig(9);
}

static bool looks_like_date_val(const std::string& v) {
    if (v.size() < 6 || v.size() > 48) return false;
    if (v.find('\n') != std::string::npos || v.find('\r') != std::string::npos) return false;
    // Must contain a 4-digit year (e.g. 2026)
    for (size_t i = 0; i + 4 <= v.size(); i++) {
        if (v[i] == '2' && v[i + 1] == '0' &&
            v[i + 2] >= '0' && v[i + 2] <= '9' &&
            v[i + 3] >= '0' && v[i + 3] <= '9')
            return true;
    }
    return false;
}

static bool extract_line_after_prefix(const std::string& text, const char* prefix,
                                      size_t& val_pos, size_t& val_len, std::string& val_out) {
    const size_t plen = std::strlen(prefix);
    size_t p = text.find(prefix);
    while (p != std::string::npos) {
        size_t vs = p + plen;
        size_t ve = vs;
        while (ve < text.size() && text[ve] != '\n' && text[ve] != '\r') ve++;
        std::string cand = trim_ws(text.substr(vs, ve - vs));
        // Trim trailing period only if it matches a full sentence date
        if (looks_like_date_val(cand)) {
            val_pos = vs;
            val_len = ve - vs;
            val_out = cand;
            return true;
        }
        p = text.find(prefix, vs);
    }
    return false;
}

static bool replace_date_line(std::string& dst, const std::string& saved_head,
                              const char* prefix, std::string& old_v, std::string& new_v) {
    size_t sp = 0, sl = 0, dp = 0, dl = 0;
    std::string sval, dval;
    if (!extract_line_after_prefix(saved_head, prefix, sp, sl, sval)) return false;
    if (!extract_line_after_prefix(dst, prefix, dp, dl, dval)) return false;
    if (sval == dval) return false;
    dst.replace(dp, dl, sval);
    old_v = dval;
    new_v = sval;
    return true;
}

// Before encoding a prompt, peek the existing context checkpoint's first 4096
// tokens and pin midnight-sensitive dates (Muse's `Current date: YYYY-MM-DD.`
// and OpenCode's `Today's date: ...` in the system prompt) so long sessions
// keep 100% KV cache reuse across midnight. Opt-out: AULTRAI_NO_DATE_PIN=1.
static void pin_prompt_dates_from_checkpoint(const std::string& context_ckpt, const Engine& e,
                                             std::vector<ChatMsg>& msgs, std::string* system_block,
                                             MuseDateGuard& muse_guard) {
    if (context_ckpt.empty() || getenv("AULTRAI_NO_DATE_PIN") != nullptr) return;
    std::vector<int32_t> head_ids;
    std::string matched;
    if (!context_checkpoint_peek_ids(context_ckpt, e.arch(), 4096u, head_ids, &matched)) return;
    const std::string saved_head = e.tok.decode(head_ids, false);
    if (saved_head.empty()) return;

    // 1. Muse template `Current date: YYYY-MM-DD.` (lives near token ~20 right after Knowledge cutoff)
    if (e.tok.muse && getenv("AULTRAI_MUSE_DATE") == nullptr) {
        const size_t kc = saved_head.find("Knowledge cutoff:");
        const size_t scan_end = std::min<size_t>(saved_head.size(), kc == std::string::npos ? 320u : kc + 160u);
        const std::string hdr_slice = saved_head.substr(0, scan_end);
        const size_t cd = hdr_slice.find("Current date: ");
        if (cd != std::string::npos && is_iso_date_10(hdr_slice, cd + 14)) {
            const std::string pinned = hdr_slice.substr(cd + 14, 10);
            muse_guard.set(pinned);
            // Log only when different from today's local date
            const std::time_t now = std::time(nullptr);
            std::tm tmv{};
#ifdef _WIN32
            localtime_s(&tmv, &now);
#else
            localtime_r(&now, &tmv);
#endif
            char today[32] = {};
            std::strftime(today, sizeof(today), "%Y-%m-%d", &tmv);
            if (pinned != today) {
                logi("[ckpt] pinned Muse date %s -> %s from %s", today, pinned.c_str(), matched.c_str());
            }
        } else if (kc != std::string::npos) {
            // Checkpoint was built with AULTRAI_MUSE_DATE=none (no Current date line after cutoff)
            muse_guard.set("none");
        }
    }

    // 2. Client system prompt date lines (e.g. OpenCode's `Today's date: Mon Dec 28 2026`)
    static const char* kDatePrefixes[] = {"Today's date: ", "Today is ", "Current date: "};
    if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
        for (const char* pref : kDatePrefixes) {
            std::string old_v, new_v;
            if (replace_date_line(msgs[0].content, saved_head, pref, old_v, new_v)) {
                for (ChatPart& p : msgs[0].parts) {
                    if (p.type.empty() || p.type == "text" || p.type == "input_text") {
                        std::string po, pn;
                        replace_date_line(p.text, saved_head, pref, po, pn);
                    }
                }
                if (system_block && !system_block->empty()) {
                    std::string so, sn;
                    replace_date_line(*system_block, saved_head, pref, so, sn);
                }
                logi("[ckpt] pinned system date '%s' -> '%s' from %s",
                     old_v.c_str(), new_v.c_str(), matched.c_str());
                break;
            }
        }
    }
}

} // namespace

static JV canonicalize_jv_schema(const JV& in) {
    JV out = in;
    if (out.type == JV::OBJ) {
        std::stable_sort(out.obj.begin(), out.obj.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        for (auto& kv : out.obj) {
            kv.second = canonicalize_jv_schema(kv.second);
            if (kv.first == "required" && kv.second.type == JV::ARR) {
                bool all_str = true;
                for (const JV& it : kv.second.arr)
                    if (it.type != JV::STR) { all_str = false; break; }
                if (all_str) {
                    std::sort(kv.second.arr.begin(), kv.second.arr.end(),
                              [](const JV& a, const JV& b) { return a.str < b.str; });
                }
            }
        }
    } else if (out.type == JV::ARR) {
        for (JV& item : out.arr) item = canonicalize_jv_schema(item);
    }
    return out;
}

static bool is_one_shot_utility_request(bool tools_enabled, const std::string& chat_id,
                                        const std::vector<ChatMsg>& msgs, size_t prompt_tokens) {
    if (tools_enabled || !chat_id.empty()) return false;
    if (prompt_tokens >= 1024u) return false;
    size_t turns = 0u;
    for (const ChatMsg& m : msgs) {
        if (m.role == "user" || m.role == "assistant") turns++;
    }
    return turns <= 1u;
}

static std::string strip_volatile_reminders(const std::string& s) {
    static const std::string kOpen = "<system-reminder>";
    static const std::string kClose = "</system-reminder>";
    std::string out = s;
    size_t p = 0;
    while ((p = out.find(kOpen, p)) != std::string::npos) {
        size_t q = out.find(kClose, p + kOpen.size());
        if (q == std::string::npos) break;
        out.erase(p, (q + kClose.size()) - p);
    }
    return trim_ws(out);
}

static std::string messages_context_basis(const std::vector<ChatMsg>& msgs) {
    for (const auto& m : msgs) {
        if (m.role != "user") continue;
        const std::string clean = strip_volatile_reminders(m.content);
        if (!clean.empty()) return clean;
        for (const ChatPart& p : m.parts) {
            if (!p.text.empty()) {
                const std::string ct = strip_volatile_reminders(p.text);
                if (!ct.empty()) return ct;
            }
            if (!p.image_url.empty()) return p.image_url.substr(0, std::min<size_t>(p.image_url.size(), 256u));
        }
    }
    return msgs.empty() ? std::string() : strip_volatile_reminders(msgs[0].content);
}

static std::string request_session_key(const httplib::Request& req, const JV& j) {
    if (auto* v = j.get("prompt_cache_key"); v && v->type == JV::STR && !v->str.empty())
        return v->str;
    if (auto* v = j.get("session_id"); v && v->type == JV::STR && !v->str.empty())
        return v->str;
    if (auto* md = j.get("metadata"); md && md->type == JV::OBJ) {
        if (auto* v = md->get("session_id"); v && v->type == JV::STR && !v->str.empty())
            return v->str;
        if (auto* v = md->get("conversation_id"); v && v->type == JV::STR && !v->str.empty())
            return v->str;
    }
    for (const char* hdr : {"x-session-id", "x-opencode-session-id", "x-conversation-id", "session-id"}) {
        if (req.has_header(hdr)) {
            const std::string hv = trim_ws(req.get_header_value(hdr));
            if (!hv.empty()) return hv;
        }
    }
    return {};
}

static bool model_requests_nothink(const std::string& m) {
    auto ends_with = [&](const char* suf) {
        const size_t sl = std::strlen(suf);
        return m.size() >= sl && m.compare(m.size() - sl, sl, suf) == 0;
    };
    return ends_with(":nothink") || ends_with("-nothink") || ends_with(":compact");
}

static bool is_compaction_request(const std::vector<ChatMsg>& msgs, bool has_req_tools) {
    // Real OpenCode compaction requests never ask for tool calls and place the
    // summary-template instruction in the FINAL user message. Scanning earlier
    // messages caused a nasty false-positive: once a long session compacted once,
    // the stored summary (`## Goal` + `## Accomplished` + `## Relevant files`)
    // stayed in `msgs`, tripping compaction_req on EVERY subsequent turn and
    // calling `tools.clear()` (disabling all tool-call parsing!).
    if (has_req_tools) return false;
    const ChatMsg* last_user = nullptr;
    for (size_t i = msgs.size(); i > 0; i--) {
        if (msgs[i - 1].role == "user") {
            last_user = &msgs[i - 1];
            break;
        }
    }
    if (!last_user) return false;
    const std::string& c = last_user->content;
    if (c.empty()) return false;
    if (c.find("Provide a detailed prompt for continuing our conversation") != std::string::npos ||
        c.find("When constructing the summary, try to stick to this template") != std::string::npos ||
        c.find("Compaction summary") != std::string::npos ||
        c.find("summary template") != std::string::npos)
        return true;
    const bool has_goal_or_obj =
        c.find("## Goal") != std::string::npos || c.find("## Objective") != std::string::npos;
    const bool has_instr_or_req =
        c.find("## Instructions") != std::string::npos || c.find("## Requirements") != std::string::npos;
    const bool has_acc_or_files =
        c.find("## Accomplished") != std::string::npos || c.find("## Relevant files") != std::string::npos ||
        c.find("## Discoveries") != std::string::npos;
    return has_goal_or_obj && (has_instr_or_req || has_acc_or_files);
}

void route_v1_models(App& app, const httplib::Request&, httplib::Response& res) {
        std::string cur_name, cur_path;
        int cur_state = 0;
        {
            std::lock_guard<std::mutex> lk(app.load_mu);
            cur_name = app.load_current;
            cur_path = app.load_path;
            cur_state = app.load_state.load();
        }
        auto models = list_models(app.models_dir_get());
        bool has_live = false;
        ModelCaps live_caps;
        {
            std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock);
            if (lk.try_lock_for(std::chrono::milliseconds(0)) && app.engine) {
                live_caps = model_caps_for_engine(*app.engine);
                has_live = true;
            }
        }
        const std::string live_arch = has_live && !live_caps.arch.empty() ? live_caps.arch : "generic";
        const std::string live_caps_j = has_live ? model_caps_json(live_caps)
                                                 : model_caps_json(model_caps_for_arch("generic"));
        std::string out = "{\"object\":\"list\",\"data\":[";
        bool first = true, have_current = false;
        if (!cur_name.empty() && cur_state == 0) {
            // Stable alias for OpenAI-compatible clients (OpenCode/Continue):
            // the loaded model is advertised as "aultrai" as well as its file name.
            out += std::string("{\"id\":\"aultrai\",\"object\":\"model\",\"created\":0,\"owned_by\":\"aultrai\"") +
                   ",\"context_length\":" + std::to_string(app.opt.ctx) +
                   ",\"architecture\":" + jstr(live_arch) + ",\"quantization\":\"\",\"size_gb\":0" +
                   ",\"supported\":true,\"reason\":\"alias for the loaded model\"" +
                   ",\"capabilities\":" + live_caps_j +
                   ",\"loaded\":true}" +
                   ",{\"id\":\"aultrai:nothink\",\"object\":\"model\",\"created\":0,\"owned_by\":\"aultrai\"" +
                   ",\"context_length\":" + std::to_string(app.opt.ctx) +
                   ",\"architecture\":" + jstr(live_arch) + ",\"quantization\":\"\",\"size_gb\":0" +
                   ",\"supported\":true,\"reason\":\"non-thinking alias (ideal for compaction)\"" +
                   ",\"capabilities\":" + live_caps_j +
                   ",\"loaded\":true}";
            first = false;
        }
        auto emit = [&](const ModelInfo& m) {
            if (!first) out += ",";
            first = false;
            char gb[32];
            snprintf(gb, sizeof(gb), "%.2f", m.gb);
            const ModelCaps mc = (has_live && m.name == cur_name)
                                     ? live_caps
                                     : model_caps_for_arch(m.arch, false, 0, false);
            out += "{\"id\":" + jstr(m.name) +
                   ",\"object\":\"model\",\"created\":0,\"owned_by\":\"aultrai\"" +
                   ",\"context_length\":" + std::to_string(app.opt.ctx) +
                   ",\"architecture\":" + jstr(m.arch) + ",\"quantization\":" + jstr(m.quant) +
                   ",\"size_gb\":" + gb + ",\"supported\":" + (m.supported ? "true" : "false") +
                   ",\"reason\":" + jstr(m.reason) +
                   ",\"capabilities\":" + model_caps_json(mc) +
                   ",\"loaded\":" + (m.name == cur_name ? "true" : "false") + "}";
            have_current = have_current || m.name == cur_name;
        };
        for (auto& m : models)
            if (m.name == cur_name) emit(m);
        for (auto& m : models)
            if (m.name != cur_name) emit(m);
        if (!have_current && cur_state == 0 && !cur_name.empty()) {
            // started with --model outside models/ - still advertise it, and
            // inspect the loaded path so arch/quant/supported/reason stay real.
            ModelInfo cur;
            if (!cur_path.empty()) cur = inspect_model(cur_path);
            cur.name = cur_name;
            if (cur.arch.empty()) cur.supported = true;
            emit(cur);
        }
        out += "]}";
        res.set_content(out, "application/json");
}

void route_api_v1_models(App& app, const httplib::Request&, httplib::Response& res) {
        auto models = list_models(app.models_dir_get());
        bool has_live = false;
        ModelCaps live_caps;
        {
            std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock);
            if (lk.try_lock_for(std::chrono::milliseconds(0)) && app.engine) {
                live_caps = model_caps_for_engine(*app.engine);
                has_live = true;
            }
        }
        std::string out = "{\"models\":[";
        bool first = true;
        auto emit = [&](const ModelInfo& m, bool loaded, uint64_t bytes) {
            if (!first) out += ",";
            first = false;
            std::string stem = m.name;
            size_t dot = stem.rfind(".gguf");
            if (dot != std::string::npos) stem.erase(dot);
            const ModelCaps mc = (has_live && loaded)
                                     ? live_caps
                                     : model_caps_for_arch(m.arch, false, 0, false);
            out += "{\"type\":\"llm\",\"publisher\":\"aultrai\",\"key\":" + jstr(m.name) +
                   ",\"display_name\":" + jstr(stem) + ",\"architecture\":" + jstr(m.arch) +
                   ",\"quantization\":{\"name\":" + jstr(m.quant) + ",\"bits_per_weight\":null}" +
                   ",\"size_bytes\":" + std::to_string((long long)bytes) +
                   ",\"params_string\":null,\"loaded_instances\":";
            if (loaded)
                out += "[{\"id\":" + jstr(m.name) + ",\"config\":{\"context_length\":" +
                       std::to_string(app.opt.ctx) + "}}]";
            else
                out += "[]";
            out += ",\"max_context_length\":" + std::to_string(app.opt.ctx) +
                   ",\"format\":\"gguf\",\"capabilities\":" + model_caps_api_v1_json(mc) +
                   ",\"description\":null}";
        };
        for (auto& m : models) {
            std::error_code ec;
            uint64_t bytes = 0;
            auto sz = fs::file_size(m.path, ec);
            if (!ec) bytes = (uint64_t)sz;
            emit(m, m.name == app.current_model(), bytes);
        }
        out += "]}";
        res.set_content(out, "application/json");
}

void route_v1_chat(App& app, const httplib::Request& req, httplib::Response& res,
                   int lock_wait_s) {
        if (reject_loading_or_unloaded(app, res)) return;
        JV j;
        if (!json_parse(req.body, j)) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"invalid JSON\"}}", "application/json");
            return;
        }
        std::vector<ChatMsg> msgs;
        // Snapshot immutable model flags under load_mu (never contends on app.eng,
        // so parallel OpenCode sub-agents queue cleanly instead of failing with 503).
        // If the server booted via CLI --model without going through load_impl(),
        // lazily publish the snapshot on the very first request.
        App::LoadedModelMeta mm = app.model_meta();
        if (!mm.ready) {
            std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock);
            if (lk.try_lock_for(std::chrono::milliseconds(0)) && app.engine) {
                std::lock_guard<std::mutex> mlk(app.load_mu);
                app.publish_model_meta_locked(app.engine.get());
                mm = app.loaded_meta_;
            }
        }
        if (!mm.ready) {
            res.status = 503;
            res.set_content("{\"error\":{\"message\":\"model is not ready\"}}",
                            "application/json");
            return;
        }
        const bool xml_tools = mm.xml_tools;
        const bool lfm_tools = mm.lfm2;
        const bool inkling = mm.inkling;
        const bool muse = mm.muse;
        const bool ds41 = mm.ds41;
        const bool lfm2 = mm.lfm2;
        const bool qwen35moe = mm.qwen35moe;
        const bool qwen35_template = mm.qwen35_template;
        const bool minicpm5 = mm.minicpm5;
        const bool vision = mm.vision_chat;
        const bool r1_qwen = mm.r1_qwen_template;
        const bool gemma4 = mm.gemma4;
        const bool granite = mm.granite;
        const bool flint = mm.flint;
        const bool llama3_chat = mm.llama3_chat;
        const bool ds_chat = mm.ds_chat;
        const bool hy3_tok = mm.hy3_tok;
        const std::string arch = mm.arch;
        parse_chat_messages(j, msgs, lfm_tools, xml_tools, inkling || muse, minicpm5, vision, r1_qwen, ds41, gemma4);
        int max_tokens = 4096;
        if (auto* v = j.get("max_completion_tokens")) max_tokens = (int)v->n(4096);
        else if (auto* v = j.get("max_tokens")) max_tokens = (int)v->n(4096);
        { const int cap = app.opt.ctx > 0 ? app.opt.ctx : 100000;
          max_tokens = std::max(1, std::min(cap, max_tokens)); }
        bool stream = false;
        if (auto* v = j.get("stream")) stream = v->flag(false);
        bool include_usage = false;
        if (auto* so = j.get("stream_options"))
            if (auto* iu = so->get("include_usage")) include_usage = iu->flag(false);
        std::string req_model;
        if (auto* v = j.get("model")) req_model = v->s();
        const JV* raw_tools_v = j.get("tools");
        const bool has_req_tools = (raw_tools_v && raw_tools_v->type == JV::ARR && !raw_tools_v->arr.empty());
        const bool compaction_req = !getenv("AULTRAI_NO_COMPACTION_GUARD") &&
                                    is_compaction_request(msgs, has_req_tools);
        // Thinking is ON by default; the server-wide --no-think (app.opt) is the
        // only other default. Per-request no_think / enable_thinking=false / :nothink wins.
        bool no_think = app.opt.no_think || model_requests_nothink(req_model) || compaction_req;
        if (auto* v = j.get("no_think")) no_think = v->flag(false);
        if (auto* k = j.get("chat_template_kwargs"))
            if (auto* e2 = k->get("enable_thinking")) no_think = !e2->flag(true);
        if (compaction_req) no_think = true;
        std::string reasoning_effort;
        if (auto* v = j.get("reasoning_effort")) reasoning_effort = v->s();
        else if (auto* k = j.get("chat_template_kwargs"))
            if (auto* v = k->get("reasoning_effort")) reasoning_effort = v->s();
        int reason_budget = 0;
        if (auto* v = j.get("reason_budget")) reason_budget = (int)v->n(0);
        else if (auto* v = j.get("reasoning_budget")) reason_budget = (int)v->n(0);
        else if (auto* v = j.get("thinking_budget")) reason_budget = (int)v->n(0);
        if (reason_budget < 0) reason_budget = 0;
        if (!inkling && !ds41 && !muse && !hy3_tok && !reasoning_effort.empty()) {
            if (reasoning_effort == "none" || reasoning_effort == "off") {
                no_think = true;
            } else if (reason_budget == 0 && !no_think) {
                if (reasoning_effort == "low" || reasoning_effort == "minimal") reason_budget = 1024;
                else if (reasoning_effort == "medium") reason_budget = 4096;
                else if (reasoning_effort == "high") reason_budget = 8192;
            }
        }
        if (compaction_req && max_tokens < 2048) {
            const int cap = app.opt.ctx > 0 ? app.opt.ctx : 100000;
            max_tokens = std::min(cap, 2048);
        }
        auto resolve_req_sampling = [no_think, compaction_req, max_tokens](
                                        Engine& e, const JV& jreq, float& temp, float& top_p,
                                        int& top_k, float& presence, float& frequency,
                                        float& repetition) {
            VendorSampling vs;
            const std::string ea = e.arch();
            if (ea == "granite" || ea == "muse-glimmer") vs = read_vendor_sampling(e.gguf);
            const ResolvedSampling sp = resolve_sampling(ea, !no_think, jreq, &vs);
            temp = sp.temp;
            top_p = sp.top_p;
            top_k = sp.top_k;
            presence = sp.presence;
            frequency = sp.frequency;
            repetition = sp.repetition;
            if (compaction_req) {
                temp = std::min(temp, 0.3f);
                presence = 0.0f;
                frequency = 0.0f;
                repetition = 1.0f;
                logi("[v1] compaction request detected -> no_think=1 temp=%.2f presence=0 max_tokens=%d",
                     (double)temp, max_tokens);
            }
        };
        std::string context_chat_id;
        if (auto* v = j.get("chat_id")) {
            const std::string cid = v->s();
            if (chat_id_valid(cid)) context_chat_id = cid;
        }
        uint64_t seed = 1234;
        if (auto* v = j.get("seed")) seed = (uint64_t)v->n(1234);
        std::vector<std::string> stops;
        if (auto* v = j.get("stop")) {
            if (v->type == JV::STR) stops.push_back(v->str);
            else if (v->type == JV::ARR)
                for (auto& e2 : v->arr) stops.push_back(e2.s());
        }
        const bool sort_tools = (getenv("AULTRAI_NO_SORT_TOOLS") == nullptr);
        std::vector<ToolSpec> tools;
        if (auto* tv = j.get("tools"); tv && tv->type == JV::ARR) {
            for (const auto& t_raw : tv->arr) {
                JV t_norm = sort_tools ? canonicalize_jv_schema(t_raw) : t_raw;
                const JV* f = t_norm.get("function");
                if (!f) f = &t_norm;
                const JV* nm = f->get("name");
                if (!nm || nm->s().empty()) continue;
                ToolSpec ts;
                ts.name = nm->s();
                if (auto* d = f->get("description")) ts.desc = d->s();
                if (auto* p = f->get("parameters")) ts.params = jv_json(*p);
                ts.raw = tojson_hf_str(t_norm); // deterministic HF-tojson shape
                tools.push_back(std::move(ts));
            }
            if (sort_tools && tools.size() > 1u) {
                std::stable_sort(tools.begin(), tools.end(),
                                 [](const ToolSpec& a, const ToolSpec& b) { return a.name < b.name; });
            }
            if (auto* tc = j.get("tool_choice")) {
                if (tc->type == JV::STR && tc->str == "none") tools.clear();
                else if (tc->type == JV::OBJ) {
                    const JV* f = tc->get("function");
                    const JV* nm = f ? f->get("name") : nullptr;
                    if (nm && !nm->s().empty()) {
                        std::vector<ToolSpec> keep;
                        for (auto& ts : tools)
                            if (ts.name == nm->s()) keep.push_back(ts);
                        tools.swap(keep);
                    }
                }
            }
        }
        if (compaction_req) tools.clear();
        const bool tools_enabled = !tools.empty();
        if (getenv("AULTRAI_LOG_TOOLS")) {
            logi("[v1-tools] req_tools=%zu active_tools=%zu tools_enabled=%d compaction=%d muse=%d arch=%s",
                 has_req_tools ? raw_tools_v->arr.size() : (size_t)0, tools.size(),
                 tools_enabled ? 1 : 0, compaction_req ? 1 : 0, muse ? 1 : 0, arch.c_str());
        }
        const bool save_ctx = !compaction_req;
        const std::string session_key = request_session_key(req, j);
        const std::string context_basis =
            !session_key.empty() ? ("session:" + session_key) : messages_context_basis(msgs);
        const std::string context_ckpt =
            !context_chat_id.empty()
                ? chat_context_path(context_chat_id, tools_enabled, app.current_model())
                : context_api_path(app.current_model(), context_basis, tools_enabled);
        const bool native_chat_tools = inkling || ds41 || muse || gemma4 || hy3_tok;
        std::vector<ChatTool> chat_tools;
        if (native_chat_tools) {
            for (const auto& ts : tools) {
                ChatTool ct;
                ct.name = ts.name;
                ct.description = ts.desc;
                ct.parameters_json = ts.params;
                ct.type = "function";
                chat_tools.push_back(std::move(ct));
            }
        }
        std::string system_block;
        if (tools_enabled && !native_chat_tools) {
            std::string sys;
            if (!msgs.empty() && msgs[0].role == "system") sys = msgs[0].content;
            if (lfm2) {
                const std::string& lfm_ins = no_think ? mm.lfm_instr_nothink : mm.lfm_instr_think;
                system_block = system_block_lfm(sys, tools, lfm_ins.c_str());
            } else if (r1_qwen || granite || flint || llama3_chat || ds_chat) {
                system_block = render_tools_plain_block(sys, tools);
            } else if (minicpm5) {
                system_block = system_block_minicpm5(sys, tools);
            } else if (qwen35moe || qwen35_template) {
                system_block = system_block_qwen35moe(sys, tools);
            } else {
                system_block = system_block_with_tools(sys, tools, xml_tools);
            }
        }
        const int req_priority = (tools_enabled && !compaction_req) ? 1 : 0;
        if (!stream) {
            auto lk = app.acquire_engine_priority(
                req_priority, std::chrono::seconds(std::max(lock_wait_s, 180)));
            if (!lk.owns_lock()) {
                res.status = 429;
                res.set_content("{\"error\":{\"message\":\"engine busy\"}}", "application/json");
                return;
            }
            if (app.load_state.load() != 0 || !app.engine) {
                res.status = 503;
                res.set_content("{\"error\":{\"message\":\"model is not ready\"}}",
                                "application/json");
                return;
            }
            Engine& e = *app.engine;
            const ModelCaps caps = model_caps_for_engine(e);
            std::vector<ImageInput> images;
            std::string ierr;
            if (!prepare_chat_media_and_files(msgs, caps, images, ierr)) {
                res.status = 400;
                res.set_content("{\"error\":{\"message\":" + jstr(ierr) + "}}", "application/json");
                return;
            }
            MuseDateGuard muse_date_guard;
            std::string sys_blk_ns = system_block;
            pin_prompt_dates_from_checkpoint(context_ckpt, e, msgs, &sys_blk_ns, muse_date_guard);
            std::string prompt =
                (inkling || e.tok.ds41 || e.tok.muse || e.tok.gemma4 || e.tok.hy3_tok)
                    ? e.tok.chat_prompt(msgs, true, !no_think, "", chat_tools, reasoning_effort)
                    : e.tok.chat_prompt(msgs, true, !no_think, sys_blk_ns);
            if (getenv("AULTRAI_DBG_PROMPT")) logi("[prompt]\n%s\n[/prompt]", prompt.c_str());
            v1_trace_request(req.body, prompt);  // no-op unless AULTRAI_V1_TRACE
            std::vector<int32_t> ids = e.tok.encode(prompt);
            if (!images.empty() && !e.prepare_image_prompt(ids, images, ierr)) {
                res.status = 400;
                res.set_content("{\"error\":{\"message\":" + jstr(ierr) + "}}", "application/json");
                return;
            }
            if (ids.empty()) {
                res.status = 400;
                res.set_content("{\"error\":{\"message\":\"empty prompt\"}}", "application/json");
                return;
            }
            logi("[api] chat: prompt=%zu ctx=%d max=%d", ids.size(), app.opt.ctx, max_tokens);
            if (std::string ce = ctx_check(app, ids.size(), max_tokens); !ce.empty()) {
                res.status = 400;
                res.set_content("{\"error\":{\"message\":" + jstr(ce) + "}}", "application/json");
                return;
            }
            float temp = 0.7f, top_p = 0.9f, presence = 0.0f, frequency = 0.0f, repetition = 1.0f;
            int top_k = 40;
            resolve_req_sampling(e, j, temp, top_p, top_k, presence, frequency, repetition);
            const bool one_shot_util =
                is_one_shot_utility_request(tools_enabled, context_chat_id, msgs, ids.size());
            const std::string eff_ckpt = one_shot_util ? std::string() : context_ckpt;
            const bool eff_save = save_ctx && !one_shot_util;
            GenOut g;
            gen_run(app, ids, max_tokens, temp, top_k, top_p, seed, stops, nullptr, g, tools_enabled,
                    nullptr, nullptr, nullptr, presence, frequency, repetition, reason_budget,
                    eff_ckpt, eff_save, &tools);
            note_gen_stats(app, g);  // /v1 must update /metrics too (UI context panel)
            const long long ts = (long long)std::time(nullptr);
            const long long tid = (long long)now_ms();
            std::string content = g.text;
            std::string reasoning = trim_ws(g.reasoning);
            if (reasoning.empty()) {
                size_t tp = content.find("</think>");
                if (tp != std::string::npos) {
                    reasoning = content.substr(0, tp);
                    size_t tq = reasoning.find("<think>");
                    if (tq != std::string::npos) reasoning.erase(0, tq + 7);
                    reasoning = trim_ws(reasoning);
                    content = trim_ws(content.substr(tp + 8));
                }
            } else {
                content = trim_ws(content);
            }
            std::string msg = "{\"role\":\"assistant\",\"content\":";
            msg += (content.empty() && !g.calls.empty()) ? std::string("null") : jstr(content);
            if (!reasoning.empty()) msg += ",\"reasoning_content\":" + jstr(reasoning);
            if (!g.calls.empty()) {
                msg += ",\"tool_calls\":[";
                for (size_t i = 0; i < g.calls.size(); i++) {
                    if (i) msg += ",";
                    msg += "{\"id\":" + jstr(g.calls[i].id) +
                           ",\"type\":\"function\",\"function\":{\"name\":" + jstr(g.calls[i].name) +
                           ",\"arguments\":" + jstr(g.calls[i].arguments) + "}}";
                }
                msg += "]";
            }
            msg += "}";
            const char* fin = !g.calls.empty() ? "\"tool_calls\"" : (g.hit_limit ? "\"length\"" : "\"stop\"");
            std::string out =
                "{\"id\":\"chatcmpl-" + std::to_string(tid) +
                "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(ts) +
                ",\"model\":" + jstr(app.current_model()) + ",\"choices\":[{\"index\":0,\"message\":" + msg +
                ",\"finish_reason\":" + fin + "}],\"usage\":{\"prompt_tokens\":" + std::to_string(ids.size()) +
                ",\"completion_tokens\":" + std::to_string(g.n_out) + ",\"total_tokens\":" +
                std::to_string(ids.size() + (size_t)g.n_out) + "},\"aultrai\":" + metrics_json(g) + "}";
            res.set_content(out, "application/json");
            return;
        }
        // streaming: OpenAI SSE chunks
        auto st = std::make_shared<std::vector<ChatMsg>>(msgs);
        auto stops_p = std::make_shared<std::vector<std::string>>(stops);
        auto tools_p = std::make_shared<std::vector<ToolSpec>>(tools);
        auto j_p = std::make_shared<JV>(std::move(j));
        const std::string rid = "chatcmpl-" + std::to_string((long long)now_ms());
        const std::string mdl = app.current_model();
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream",
            [&app, st, stops_p, tools_p, j_p, resolve_req_sampling, rid, mdl, max_tokens, seed,
             no_think, system_block, tools_enabled, inkling, include_usage, chat_tools,
             reasoning_effort, reason_budget, context_ckpt, context_chat_id, save_ctx, req_priority](
                size_t, httplib::DataSink& sink) {
                auto chunk = [&sink, rid, mdl](const std::string& delta, const char* fin,
                                               const std::string& extra = std::string()) {
                    const std::string line = oai_chunk(rid, mdl, delta, fin, extra);
                    return sink.write(line.data(), line.size());
                };
                // Send the role delta right away, then keep the SSE connection alive
                // while we wait for the engine and during the prefill. A 7000-token
                // prompt takes ~50 s with no bytes on the wire; clients (OpenCode)
                // then drop the request and the answer never arrives.
                chunk(R"({"role":"assistant","content":""})", nullptr);
                std::atomic<bool> ka_on{true};
                std::thread ka([&sink, &ka_on]() {
                    for (int i = 0; i < 7200 && ka_on.load(); i++) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(500));
                        if (!ka_on.load()) break;
                        if ((i % 10) == 9) { // every 5 s
                            static const char k[] = ": ping\n\n";
                            if (!sink.write(k, sizeof(k) - 1)) break;
                        }
                    }
                });
                auto ka_stop = [&]() {
                    ka_on = false;
                    if (ka.joinable()) ka.join();
                };
                struct KaGuard {
                    std::thread& t;
                    std::atomic<bool>& on;
                    ~KaGuard() {
                        on = false;
                        if (t.joinable()) t.join();
                    }
                } ka_guard{ka, ka_on};
                auto lk = app.acquire_engine_priority(req_priority, std::chrono::minutes(30));
                if (!lk.owns_lock()) {
                    ka_stop();
                    chunk("{\"content\":\"engine busy\"}", "stop");
                    return finish_stream(sink);
                }
                if (app.load_state.load() != 0 || !app.engine) {
                    chunk("{\"content\":\"model is not ready\"}", "stop");
                    return finish_stream(sink);
                }
                Engine& e = *app.engine;
                const ModelCaps caps = model_caps_for_engine(e);
                std::vector<ImageInput> images;
                std::string ierr;
                if (!prepare_chat_media_and_files(*st, caps, images, ierr)) {
                    ka_stop();
                    chunk(std::string("{\"content\":") + jstr(ierr) + "}", "stop");
                    return finish_stream(sink);
                }
                MuseDateGuard muse_date_guard;
                std::string sys_blk_st = system_block;
                pin_prompt_dates_from_checkpoint(context_ckpt, e, *st, &sys_blk_st, muse_date_guard);
                std::string pr =
                    (inkling || e.tok.ds41 || e.tok.muse || e.tok.gemma4 || e.tok.hy3_tok)
                        ? e.tok.chat_prompt(*st, true, !no_think, "", chat_tools, reasoning_effort)
                        : e.tok.chat_prompt(*st, true, !no_think, sys_blk_st);
                if (getenv("AULTRAI_DBG_PROMPT")) logi("[prompt]\n%s\n[/prompt]", pr.c_str());
                std::vector<int32_t> ids = e.tok.encode(pr);
                if (!images.empty() && !e.prepare_image_prompt(ids, images, ierr)) {
                    ka_stop();
                    chunk(std::string("{\"content\":") + jstr(ierr) + "}", "stop");
                    return finish_stream(sink);
                }
                if (ids.empty()) {
                    chunk("{\"content\":\"empty prompt\"}", "stop");
                    return finish_stream(sink);
                }
                int mt = max_tokens; // lambda capture is const; ctx_check clamps in place
                logi("[api] chat(stream): prompt=%zu ctx=%d max=%d", ids.size(), app.opt.ctx, mt);
                if (std::string ce = ctx_check(app, ids.size(), mt); !ce.empty()) {
                    std::string ev = "data: {\"error\":{\"message\":" + jstr(ce) + "}}\n\n";
                    sink.write(ev.data(), ev.size());
                    const char d[] = "data: [DONE]\n\n";
                    sink.write(d, sizeof(d) - 1);
                    return finish_stream(sink);
                }
                try {
                    float temp = 0.7f, top_p = 0.9f, presence = 0.0f, frequency = 0.0f, repetition = 1.0f;
                    int top_k = 40;
                    resolve_req_sampling(e, *j_p, temp, top_p, top_k, presence, frequency, repetition);
                    GenOut g;
                    auto on_d = [&](const std::string& d) {
                        ka_stop();
                        return chunk(std::string(R"({"content":)") + jstr(d) + R"(})", nullptr);
                    };
                    auto on_t = [&](const ToolCallOut& tc) {
                        ka_stop();
                        std::string delta = "{\"tool_calls\":[{\"index\":" +
                                            std::to_string(g.calls.size() - 1) + ",\"id\":" + jstr(tc.id) +
                                            ",\"type\":\"function\",\"function\":{\"name\":" + jstr(tc.name) +
                                            ",\"arguments\":" + jstr(tc.arguments) + "}}]}";
                        return chunk(delta, nullptr);
                    };
                    auto on_reason = [&](const std::string& r) {
                        ka_stop();
                        return chunk(std::string(R"({"reasoning_content":)") + jstr(r) + R"(})", nullptr);
                    };
                    const bool one_shot_util =
                        is_one_shot_utility_request(tools_enabled, context_chat_id, *st, ids.size());
                    const std::string eff_ckpt = one_shot_util ? std::string() : context_ckpt;
                    const bool eff_save = save_ctx && !one_shot_util;
                    gen_run(app, ids, mt, temp, top_k, top_p, seed, *stops_p, on_d, g, tools_enabled, on_t,
                            [&sink] { return sink.is_writable(); }, on_reason, presence, frequency,
                            repetition, reason_budget, eff_ckpt, eff_save, tools_p.get());
                    note_gen_stats(app, g);  // UI context panel reads /metrics
                    logi("[gen] stream: prompt=%zu gen=%d calls=%zu finish=%s chars=%zu reason=%zu",
                         ids.size(), g.n_out, g.calls.size(),
                         !g.calls.empty() ? "tool_calls" : (g.hit_limit ? "length" : "stop"),
                         g.text.size(), g.reasoning.size());
                    chunk(R"({})", !g.calls.empty() ? "tool_calls" : (g.hit_limit ? "length" : "stop"),
                          metrics_json(g));
                    if (include_usage) {
                        std::string u = "data: {\"id\":" + jstr(rid) +
                                        ",\"object\":\"chat.completion.chunk\",\"model\":" + jstr(mdl) +
                                        ",\"choices\":[],\"usage\":{\"prompt_tokens\":" +
                                        std::to_string(ids.size()) + ",\"completion_tokens\":" +
                                        std::to_string(g.n_out) + ",\"total_tokens\":" +
                                        std::to_string(ids.size() + (size_t)g.n_out) + "}}\n\n";
                        sink.write(u.data(), u.size());
                    }
                } catch (const std::exception& ex) {
                    chunk(std::string(R"({"content":)") + jstr(std::string("\n[error] ") + ex.what()) +
                              R"(})",
                          "stop");
                }
                const char kDone[] = "data: [DONE]\n\n";
                sink.write(kDone, sizeof(kDone) - 1);
                return finish_stream(sink);
            });
}

void route_v1_completions(App& app, const httplib::Request& req, httplib::Response& res) {
        if (reject_loading_or_unloaded(app, res)) return;
        JV j;
        if (!json_parse(req.body, j)) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"invalid JSON\"}}", "application/json");
            return;
        }
        std::string prompt;
        if (auto* p = j.get("prompt")) {
            if (p->type == JV::STR) prompt = p->str;
            else if (p->type == JV::ARR && !p->arr.empty()) prompt = p->arr[0].s();
        }
        int max_tokens = 512;
        if (auto* v = j.get("max_tokens")) max_tokens = (int)v->n(512);
        else if (auto* v = j.get("n_predict")) max_tokens = (int)v->n(512);
        { const int cap = app.opt.ctx > 0 ? app.opt.ctx : 100000;
          max_tokens = std::max(1, std::min(cap, max_tokens)); }
        std::string arch;
        VendorSampling vs; // GGUF general.sampling.* (granite only)
        {
            // Copy the arch under the same brief try-lock discipline as chat:
            // never wait for a multi-GB load just to pick defaults.
            std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock);
            if (lk.try_lock_for(std::chrono::milliseconds(0)) && app.engine) arch = app.engine->arch();
            if ((arch == "granite" || arch == "muse-glimmer") && app.engine) vs = read_vendor_sampling(app.engine->gguf);
        }
        bool no_think = app.opt.no_think;
        if (auto* v = j.get("no_think")) no_think = v->flag(false);
        if (auto* k = j.get("chat_template_kwargs"))
            if (auto* e2 = k->get("enable_thinking")) no_think = !e2->flag(true);
        if (arch.empty()) logi("[sampling] arch unavailable; using legacy defaults");
        const ResolvedSampling sp = resolve_sampling(arch, !no_think, j, &vs);
        const float temp = sp.temp, top_p = sp.top_p;
        const int top_k = sp.top_k;
        const float presence = sp.presence, frequency = sp.frequency, repetition = sp.repetition;
        int reason_budget = 0;
        if (auto* v = j.get("reason_budget")) reason_budget = (int)v->n(0);
        else if (auto* v = j.get("reasoning_budget")) reason_budget = (int)v->n(0);
        else if (auto* v = j.get("thinking_budget")) reason_budget = (int)v->n(0);
        if (reason_budget < 0) reason_budget = 0;
        std::string context_chat_id;
        if (auto* v = j.get("chat_id")) {
            const std::string cid = v->s();
            if (chat_id_valid(cid)) context_chat_id = cid;
        }
        const std::string context_ckpt =
            !context_chat_id.empty()
                ? chat_context_path(context_chat_id, false, app.current_model())
                : context_api_path(app.current_model(), prompt, false);
        bool stream = false;
        if (auto* v = j.get("stream")) stream = v->flag(false);
        uint64_t seed = 1234;
        if (auto* v = j.get("seed")) seed = (uint64_t)v->n(1234);
        std::vector<std::string> stops;
        if (auto* v = j.get("stop")) {
            if (v->type == JV::STR) stops.push_back(v->str);
            else if (v->type == JV::ARR)
                for (auto& e2 : v->arr) stops.push_back(e2.s());
        }
        if (!stream) {
            std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock);
            if (!lk.try_lock_for(std::chrono::minutes(30))) {
                res.status = 429;
                res.set_content("{\"error\":{\"message\":\"engine busy\"}}", "application/json");
                return;
            }
            if (app.load_state.load() != 0 || !app.engine) {
                res.status = 503;
                res.set_content("{\"error\":{\"message\":\"model is not ready\"}}",
                                "application/json");
                return;
            }
            Engine& e = *app.engine;
            std::vector<int32_t> ids = e.tok.encode(prompt);
            if (ids.empty()) {
                res.status = 400;
                res.set_content("{\"error\":{\"message\":\"empty prompt\"}}", "application/json");
                return;
            }
            logi("[api] completions: prompt=%zu ctx=%d max=%d", ids.size(), app.opt.ctx, max_tokens);
            if (std::string ce = ctx_check(app, ids.size(), max_tokens); !ce.empty()) {
                res.status = 400;
                res.set_content("{\"error\":{\"message\":" + jstr(ce) + "}}", "application/json");
                return;
            }
            GenOut g;
            gen_run(app, ids, max_tokens, temp, top_k, top_p, seed, stops, nullptr, g, false, nullptr,
                    nullptr, nullptr, presence, frequency, repetition, reason_budget, context_ckpt);
            note_gen_stats(app, g);  // /v1 must update /metrics too
            const long long ts = (long long)std::time(nullptr);
            std::string out =
                "{\"id\":\"cmpl-" + std::to_string((long long)now_ms()) +
                "\",\"object\":\"text_completion\",\"created\":" + std::to_string(ts) +
                ",\"model\":" + jstr(app.current_model()) +
                ",\"choices\":[{\"index\":0,\"text\":" + jstr(g.text) +
                ",\"logprobs\":null,\"finish_reason\":" +
                (g.hit_limit ? "\"length\"" : "\"stop\"") +
                "}],\"usage\":{\"prompt_tokens\":" + std::to_string(ids.size()) +
                ",\"completion_tokens\":" + std::to_string(g.n_out) + ",\"total_tokens\":" +
                std::to_string(ids.size() + (size_t)g.n_out) + "}}";
            res.set_content(out, "application/json");
            return;
        }
        auto prompt_p = std::make_shared<std::string>(prompt);
        auto stops_p = std::make_shared<std::vector<std::string>>(stops);
        const std::string rid = "cmpl-" + std::to_string((long long)now_ms());
        const std::string mdl = app.current_model();
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream",
            [&app, prompt_p, stops_p, rid, mdl, max_tokens, temp, top_k, top_p, seed, presence,
             frequency, repetition, reason_budget, context_ckpt](
                size_t, httplib::DataSink& sink) {
                auto chunk = [&sink, rid, mdl](const std::string& text, const char* fin) {
                    std::string p = "{\"id\":" + jstr(rid) +
                                    ",\"object\":\"text_completion\",\"model\":" + jstr(mdl) +
                                    ",\"choices\":[{\"index\":0,\"text\":" + jstr(text) +
                                    ",\"logprobs\":null,\"finish_reason\":" +
                                    (fin ? std::string("\"") + fin + "\"" : std::string("null")) + "}]}";
                    std::string line = "data: " + p + "\n\n";
                    return sink.write(line.data(), line.size());
                };
                std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock);
                if (!lk.try_lock_for(std::chrono::minutes(30))) {
                    chunk("engine busy", "stop");
                    return finish_stream(sink);
                }
                if (app.load_state.load() != 0 || !app.engine) {
                    chunk("model is not ready", "stop");
                    return finish_stream(sink);
                }
                Engine& e = *app.engine;
                std::vector<int32_t> ids = e.tok.encode(*prompt_p);
                if (ids.empty()) {
                    chunk("empty prompt", "stop");
                    return finish_stream(sink);
                }
                int mt = max_tokens; // lambda capture is const; ctx_check clamps in place
                logi("[api] completions(stream): prompt=%zu ctx=%d max=%d", ids.size(), app.opt.ctx,
                     mt);
                if (std::string ce = ctx_check(app, ids.size(), mt); !ce.empty()) {
                    std::string ev = "data: {\"error\":{\"message\":" + jstr(ce) + "}}\n\n";
                    sink.write(ev.data(), ev.size());
                    const char d[] = "data: [DONE]\n\n";
                    sink.write(d, sizeof(d) - 1);
                    return finish_stream(sink);
                }
                try {
                    GenOut g;
                    auto on_d = [&](const std::string& d) { return chunk(d, nullptr); };
                    gen_run(app, ids, mt, temp, top_k, top_p, seed, *stops_p, on_d, g, false, nullptr,
                            [&sink] { return sink.is_writable(); }, nullptr, presence, frequency,
                            repetition, reason_budget, context_ckpt);
                    note_gen_stats(app, g);  // /v1 must update /metrics too
                    chunk("", g.hit_limit ? "length" : "stop");
                } catch (const std::exception& ex) {
                    chunk(std::string("\n[error] ") + ex.what(), "stop");
                }
                const char kDone[] = "data: [DONE]\n\n";
                sink.write(kDone, sizeof(kDone) - 1);
                return finish_stream(sink);
            });
}

} // namespace aul
