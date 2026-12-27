#include "model/ds41_chat.h"
// Generated module split from server.cpp (2026-10-31 refactor); edit as a normal module.
#include "server/routes.h"
#include "server/app.h"
#include "server/chats.h"
#include "server/gen.h"
#include "server/image_input.h"
#include "server/json.h"
#include "server/models.h"
#include "model/sampling_defaults.h"
#include "server/sampling_gguf.h"
#include "server/tools.h"
#include "server/v1_trace.h"
#include "model.h"
#include <httplib.h>
#include <cstdlib>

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

static std::string messages_context_basis(const std::vector<ChatMsg>& msgs) {
    for (const auto& m : msgs) {
        if (m.role == "user" && !m.content.empty()) return m.content;
    }
    return msgs.empty() ? std::string() : msgs[0].content;
}

static bool model_requests_nothink(const std::string& m) {
    auto ends_with = [&](const char* suf) {
        const size_t sl = std::strlen(suf);
        return m.size() >= sl && m.compare(m.size() - sl, sl, suf) == 0;
    };
    return ends_with(":nothink") || ends_with("-nothink") || ends_with(":compact");
}

static bool is_compaction_request(const std::vector<ChatMsg>& msgs) {
    // OpenCode compaction prompts always ask for a structured summary matching a
    // mandatory markdown "##" section template (## Goal / ## Objective / ## Instructions /
    // ## Accomplished / ## Relevant files). Running them in non-thinking mode with zero
    // presence penalty guarantees exact heading compliance without wasting tokens in <think>.
    bool has_goal_or_obj = false, has_instr_or_req = false, has_acc_or_files = false;
    for (const auto& m : msgs) {
        const std::string& c = m.content;
        if (c.empty()) continue;
        if (c.find("Provide a detailed prompt for continuing our conversation") != std::string::npos ||
            c.find("When constructing the summary, try to stick to this template") != std::string::npos ||
            c.find("Compaction summary") != std::string::npos ||
            c.find("summary template") != std::string::npos)
            return true;
        if (c.find("## Goal") != std::string::npos || c.find("## Objective") != std::string::npos)
            has_goal_or_obj = true;
        if (c.find("## Instructions") != std::string::npos || c.find("## Requirements") != std::string::npos)
            has_instr_or_req = true;
        if (c.find("## Accomplished") != std::string::npos || c.find("## Relevant files") != std::string::npos ||
            c.find("## Discoveries") != std::string::npos)
            has_acc_or_files = true;
    }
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
        bool vision = false;
        {
            std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock);
            if (lk.try_lock_for(std::chrono::milliseconds(0)) && app.engine)
                vision = app.engine->vision_capable();
        }
        std::string out = "{\"object\":\"list\",\"data\":[";
        bool first = true, have_current = false;
        if (!cur_name.empty() && cur_state == 0) {
            // Stable alias for OpenAI-compatible clients (OpenCode/Continue):
            // the loaded model is advertised as "aultrai" as well as its file name.
            out += std::string("{\"id\":\"aultrai\",\"object\":\"model\",\"created\":0,\"owned_by\":\"aultrai\"") +
                   ",\"context_length\":" + std::to_string(app.opt.ctx) +
                   ",\"architecture\":\"qwen4exp\",\"quantization\":\"\",\"size_gb\":0" +
                   ",\"supported\":true,\"reason\":\"alias for the loaded model\"" +
                   ",\"capabilities\":{\"vision\":" + (vision ? "true" : "false") + "}" +
                   ",\"loaded\":true}" +
                   ",{\"id\":\"aultrai:nothink\",\"object\":\"model\",\"created\":0,\"owned_by\":\"aultrai\"" +
                   ",\"context_length\":" + std::to_string(app.opt.ctx) +
                   ",\"architecture\":\"qwen4exp\",\"quantization\":\"\",\"size_gb\":0" +
                   ",\"supported\":true,\"reason\":\"non-thinking alias (ideal for compaction)\"" +
                   ",\"capabilities\":{\"vision\":" + (vision ? "true" : "false") + "}" +
                   ",\"loaded\":true}";
            first = false;
        }
        auto emit = [&](const ModelInfo& m) {
            if (!first) out += ",";
            first = false;
            char gb[32];
            snprintf(gb, sizeof(gb), "%.2f", m.gb);
            out += "{\"id\":" + jstr(m.name) +
                   ",\"object\":\"model\",\"created\":0,\"owned_by\":\"aultrai\"" +
                   ",\"context_length\":" + std::to_string(app.opt.ctx) +
                   ",\"architecture\":" + jstr(m.arch) + ",\"quantization\":" + jstr(m.quant) +
                   ",\"size_gb\":" + gb + ",\"supported\":" + (m.supported ? "true" : "false") +
                   ",\"reason\":" + jstr(m.reason) +
                   ",\"capabilities\":{\"vision\":" +
                   ((vision && m.name == cur_name) ? "true" : "false") + "}" +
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
        bool reasoning = false, vision = false;
        {
            std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock);
            if (lk.try_lock_for(std::chrono::milliseconds(0)) && app.engine) {
                reasoning = app.engine->tok.qwen35_template || app.engine->tok.muse;
                vision = app.engine->vision_capable();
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
                   ",\"format\":\"gguf\",\"capabilities\":{\"vision\":" +
                   ((vision && loaded) ? "true" : "false") + ","
                   "\"trained_for_tool_use\":true";
            if (reasoning)
                out += ",\"reasoning\":{\"allowed_options\":[\"off\",\"on\"],\"default\":\"on\"}";
            out += "},\"description\":null}";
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
        bool xml_tools = false, lfm_tools = false, inkling = false, muse = false, ds41 = false,
             lfm2 = false, qwen35moe = false, qwen35_template = false, minicpm5 = false,
             vision = false, r1_qwen = false;
        std::string arch;
        VendorSampling vs; // GGUF general.sampling.* (granite only)
        {
            // Parsing needs the tokenizer flags, but a concurrent /api/load
            // resets app.engine. Hold the engine briefly (try-lock: never wait
            // for a multi-GB load) and copy the flags.
            std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock);
            if (!lk.try_lock_for(std::chrono::milliseconds(0)) || !app.engine) {
                res.status = 503;
                res.set_content("{\"error\":{\"message\":\"model is not ready\"}}",
                                "application/json");
                return;
            }
            xml_tools = app.engine->tok.xml_tools;
            lfm_tools = app.engine->tok.lfm2;
            inkling = app.engine->tok.inkling;
            muse = app.engine->tok.muse;
            ds41 = app.engine->tok.ds41;
            lfm2 = app.engine->tok.lfm2;
            qwen35moe = app.engine->tok.qwen35moe;
            qwen35_template = app.engine->tok.qwen35_template;
            minicpm5 = app.engine->tok.minicpm5;
            r1_qwen = app.engine->tok.r1_qwen_template;
            vision = app.engine->tok.vision_chat; // keep image parts for Qwen4
            arch = app.engine->arch();
            if (arch == "granite" || arch == "muse-glimmer") vs = read_vendor_sampling(app.engine->gguf);
        }
        parse_chat_messages(j, msgs, lfm_tools, xml_tools, inkling || muse, minicpm5, vision, r1_qwen);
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
        const bool compaction_req = !getenv("AULTRAI_NO_COMPACTION_GUARD") &&
                                    is_compaction_request(msgs);
        // Thinking is ON by default; the server-wide --no-think (app.opt) is the
        // only other default. Per-request no_think / enable_thinking=false / :nothink wins.
        bool no_think = app.opt.no_think || model_requests_nothink(req_model) || compaction_req;
        if (auto* v = j.get("no_think")) no_think = v->flag(false);
        if (auto* k = j.get("chat_template_kwargs"))
            if (auto* e2 = k->get("enable_thinking")) no_think = !e2->flag(true);
        if (compaction_req) no_think = true;
        const ResolvedSampling sp = resolve_sampling(arch, !no_think, j, &vs);
        float temp = sp.temp, top_p = sp.top_p;
        int top_k = sp.top_k;
        float presence = sp.presence, frequency = sp.frequency, repetition = sp.repetition;
        if (compaction_req) {
            temp = std::min(temp, 0.3f);
            presence = 0.0f;
            frequency = 0.0f;
            repetition = 1.0f;
            if (max_tokens < 2048) {
                const int cap = app.opt.ctx > 0 ? app.opt.ctx : 100000;
                max_tokens = std::min(cap, 2048);
            }
            logi("[v1] compaction request detected -> no_think=1 temp=%.2f presence=0 max_tokens=%d",
                 (double)temp, max_tokens);
        }
        std::string reasoning_effort;
        if (auto* v = j.get("reasoning_effort")) reasoning_effort = v->s();
        else if (auto* k = j.get("chat_template_kwargs"))
            if (auto* v = k->get("reasoning_effort")) reasoning_effort = v->s();
        int reason_budget = 0;
        if (auto* v = j.get("reason_budget")) reason_budget = (int)v->n(0);
        else if (auto* v = j.get("reasoning_budget")) reason_budget = (int)v->n(0);
        else if (auto* v = j.get("thinking_budget")) reason_budget = (int)v->n(0);
        if (reason_budget < 0) reason_budget = 0;
        // Map OpenAI/OpenCode reasoning_effort (none|low|medium|high) for generic
        // thinking models (e.g. Qwen4) that do not consume it inside their template.
        if (!inkling && !ds41 && !muse && !reasoning_effort.empty()) {
            if (reasoning_effort == "none" || reasoning_effort == "off") {
                no_think = true;
            } else if (reason_budget == 0 && !no_think) {
                if (reasoning_effort == "low" || reasoning_effort == "minimal") reason_budget = 1024;
                else if (reasoning_effort == "medium") reason_budget = 4096;
                else if (reasoning_effort == "high") reason_budget = 8192;
            }
        }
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
        std::vector<ToolSpec> tools;
        if (auto* tv = j.get("tools"); tv && tv->type == JV::ARR) {
            for (auto& t : tv->arr) {
                const JV* f = t.get("function");
                if (!f) f = &t;
                const JV* nm = f->get("name");
                if (!nm || nm->s().empty()) continue;
                ToolSpec ts;
                ts.name = nm->s();
                if (auto* d = f->get("description")) ts.desc = d->s();
                if (auto* p = f->get("parameters")) ts.params = jv_json(*p);
                ts.raw = tojson_hf_str(t); // exactly what `tool | tojson` renders
                tools.push_back(std::move(ts));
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
        const bool save_ctx = !compaction_req;
        const std::string context_ckpt =
            !context_chat_id.empty()
                ? chat_context_path(context_chat_id, tools_enabled)
                : context_api_path(app.current_model(), messages_context_basis(msgs),
                                    tools_enabled);
        std::vector<ChatTool> chat_tools;
        if (inkling || ds41 || muse) {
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
        if (tools_enabled && !inkling && !ds41 && !muse) {
            std::string sys;
            if (!msgs.empty() && msgs[0].role == "system") sys = msgs[0].content;
            if (lfm2) {
                std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock);
                if (!lk.try_lock_for(std::chrono::milliseconds(0)) || !app.engine) {
                    res.status = 503;
                    res.set_content("{\"error\":{\"message\":\"model is not ready\"}}",
                                    "application/json");
                    return;
                }
                system_block = system_block_lfm(sys, tools,
                                                 app.engine->tok.lfm_instructions(!no_think));
            } else if (r1_qwen) {
                // R1-distill template: the system prompt is raw text after the
                // bos token (no ChatML markers in this vocab). List the tools
                // as plain text and keep the <tool_call>{json} response format
                // the generic parser understands.
                system_block = sys;
                if (!system_block.empty()) system_block += "\n\n";
                std::string tb = render_tools_json(tools);
                const std::string tail = "<|im_end|>\n";
                if (tb.size() >= tail.size() &&
                    tb.compare(tb.size() - tail.size(), tail.size(), tail) == 0)
                    tb.resize(tb.size() - tail.size());
                system_block += tb;
            } else if (minicpm5) {
                // MiniCPM5 uses <function name=..><param name=..> and a
                // <tools> block with one JSON tool per line.
                system_block = system_block_minicpm5(sys, tools);
            } else if (qwen35moe || qwen35_template) {
                // Qwen3.5 / Qwen4 share the <tools> JSON + <tool_call><function=..>
                // template; the generic xml renderer is Qwen3-Coder-Next style.
                system_block = system_block_qwen35moe(sys, tools);
            } else {
                system_block = system_block_with_tools(sys, tools, xml_tools);
            }
        }
        if (!stream) {
            std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock); lk.try_lock_for(std::chrono::seconds(lock_wait_s));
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
            std::string prompt =
                (inkling || e.tok.ds41 || e.tok.muse)
                    ? e.tok.chat_prompt(msgs, true, !no_think, "", chat_tools, reasoning_effort)
                    : e.tok.chat_prompt(msgs, true, !no_think, system_block);
            if (getenv("AULTRAI_DBG_PROMPT")) logi("[prompt]\n%s\n[/prompt]", prompt.c_str());
            v1_trace_request(req.body, prompt);  // no-op unless AULTRAI_V1_TRACE
            std::vector<int32_t> ids = e.tok.encode(prompt);
            std::vector<ImageInput> images;
            std::string ierr;
            bool want_images = false;
            for (const auto& cm : msgs)
                for (const auto& cp : cm.parts)
                    if (cp.type == "image" || cp.type == "input_image" || cp.type == "image_url")
                        want_images = true;
            if (want_images && !e.vision_ready()) {
                res.status = 400;
                res.set_content(
                    "{\"error\":{\"message\":\"this model has no vision projector loaded\"}}",
                    "application/json");
                return;
            }
            if (want_images && !collect_images(msgs, images, ierr)) {
                res.status = 400;
                res.set_content("{\"error\":{\"message\":" + jstr(ierr) + "}}", "application/json");
                return;
            }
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
            GenOut g;
            gen_run(app, ids, max_tokens, temp, top_k, top_p, seed, stops, nullptr, g, tools_enabled,
                    nullptr, nullptr, nullptr, presence, frequency, repetition, reason_budget,
                    context_ckpt, save_ctx);
            note_gen_stats(app, g);  // /v1 must update /metrics too (UI context panel)
            const long long ts = (long long)std::time(nullptr);
            const long long tid = (long long)now_ms();
            std::string content = g.text, reasoning;
            if (inkling || e.tok.muse) {
                reasoning = g.reasoning;
            } else {
                size_t tp = content.find("</think>");
                if (tp != std::string::npos) {
                    reasoning = content.substr(0, tp);
                    size_t tq = reasoning.find("<think>");
                    if (tq != std::string::npos) reasoning.erase(0, tq + 7);
                    reasoning = trim_ws(reasoning);
                    content = trim_ws(content.substr(tp + 8));
                }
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
        const std::string rid = "chatcmpl-" + std::to_string((long long)now_ms());
        const std::string mdl = app.current_model();
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream",
            [&app, st, stops_p, rid, mdl, max_tokens, temp, top_k, top_p, seed, no_think,
             system_block, tools_enabled, inkling, muse, include_usage, chat_tools,
             reasoning_effort, presence, frequency, repetition, reason_budget, context_ckpt,
             save_ctx](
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
                std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock);
                if (!lk.try_lock_for(std::chrono::minutes(30))) {
                    ka_stop();
                    chunk("{\"content\":\"engine busy\"}", "stop");
                    return finish_stream(sink);
                }
                if (app.load_state.load() != 0 || !app.engine) {
                    chunk("{\"content\":\"model is not ready\"}", "stop");
                    return finish_stream(sink);
                }
                Engine& e = *app.engine;
                const bool structured_reason = inkling || muse || e.tok.muse;
                std::string pr =
                    (inkling || e.tok.ds41 || e.tok.muse)
                        ? e.tok.chat_prompt(*st, true, !no_think, "", chat_tools, reasoning_effort)
                        : e.tok.chat_prompt(*st, true, !no_think, system_block);
                if (getenv("AULTRAI_DBG_PROMPT")) logi("[prompt]\n%s\n[/prompt]", pr.c_str());
                std::vector<int32_t> ids = e.tok.encode(pr);
                std::vector<ImageInput> images;
                std::string ierr;
                bool want_images = false;
                for (const auto& cm : *st)
                    for (const auto& cp : cm.parts)
                        if (cp.type == "image" || cp.type == "input_image" || cp.type == "image_url")
                            want_images = true;
                if (want_images && !e.vision_ready()) {
                    chunk(R"({"content":"this model has no vision projector loaded"})", "stop");
                    return finish_stream(sink);
                }
                if (want_images && !collect_images(*st, images, ierr)) {
                    chunk(std::string("{\"content\":") + jstr(ierr) + "}", "stop");
                    return finish_stream(sink);
                }
                if (!images.empty() && !e.prepare_image_prompt(ids, images, ierr)) {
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
                    GenOut g;
                    // no_think prompts already contain the closed think block, so
                    // everything the model generates now is answer, not reasoning.
                    bool think_done = no_think;
                    std::string pend;
                    auto on_d = [&](const std::string& d) {
                        ka_stop(); // first real data: stop the keepalive pings
                        if (structured_reason)
                            return chunk(std::string(R"({"content":)") + jstr(d) + R"(})", nullptr);
                        if (think_done)
                            return chunk(std::string(R"({"content":)") + jstr(d) + R"(})", nullptr);
                        pend += d;
                        size_t p = pend.find("</think>");
                        if (p == std::string::npos) {
                            if (pend.size() > 8) {
                                size_t n = utf8_safe_len(pend.substr(0, pend.size() - 8));
                                if (n) {
                                    std::string r = pend.substr(0, n);
                                    size_t q = r.find("<think>");
                                    if (q != std::string::npos) r.erase(0, q + 7);
                                    if (!r.empty() &&
                                        !chunk(std::string(R"({"reasoning_content":)") + jstr(r) + R"(})",
                                               nullptr))
                                        return false;
                                    pend.erase(0, n);
                                }
                            }
                            return true;
                        }
                        std::string r = pend.substr(0, p);
                        size_t q = r.find("<think>");
                        if (q != std::string::npos) r.erase(0, q + 7);
                        if (!r.empty() &&
                            !chunk(std::string(R"({"reasoning_content":)") + jstr(r) + R"(})", nullptr))
                            return false;
                        std::string rest = pend.substr(p + 8);
                        pend.clear();
                        think_done = true;
                        if (!rest.empty())
                            return chunk(std::string(R"({"content":)") + jstr(rest) + R"(})", nullptr);
                        return true;
                    };
                    auto on_t = [&](const ToolCallOut& tc) {
                        ka_stop();
                        std::string delta = "{\"tool_calls\":[{\"index\":" +
                                            std::to_string(g.calls.size() - 1) + ",\"id\":" + jstr(tc.id) +
                                            ",\"type\":\"function\",\"function\":{\"name\":" + jstr(tc.name) +
                                            ",\"arguments\":" + jstr(tc.arguments) + "}}]}";
                        return chunk(delta, nullptr);
                    };
                    // Inkling and Muse invoke this: reasoning arrives as its own
                    // segment type, so the generic <think> splitter is bypassed.
                    auto on_reason = [&](const std::string& r) {
                        ka_stop();
                        return chunk(std::string(R"({"reasoning_content":)") + jstr(r) + R"(})", nullptr);
                    };
                    gen_run(app, ids, mt, temp, top_k, top_p, seed, *stops_p, on_d, g, tools_enabled, on_t,
                            [&sink] { return sink.is_writable(); }, on_reason, presence, frequency,
                            repetition, reason_budget, context_ckpt, save_ctx);
                    note_gen_stats(app, g);  // UI context panel reads /metrics
                    logi("[gen] stream: prompt=%zu gen=%d calls=%zu finish=%s chars=%zu", ids.size(),
                         g.n_out, g.calls.size(),
                         !g.calls.empty() ? "tool_calls" : (g.hit_limit ? "length" : "stop"),
                         g.text.size());
                    if (!structured_reason && !think_done && !pend.empty()) {
                        size_t q = pend.find("<think>");
                        if (q != std::string::npos) pend.erase(0, q + 7);
                        chunk(std::string(R"({"reasoning_content":)") + jstr(pend) + R"(})", nullptr);
                    }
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
                ? chat_context_path(context_chat_id, false)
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
            std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock); lk.try_lock_for(std::chrono::minutes(30));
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
                std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock); lk.try_lock_for(std::chrono::minutes(30));
                if (!lk.owns_lock()) {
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