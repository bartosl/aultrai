#include "model/ds41_chat.h"
#include "server/chat_msg.h"
#include "server/tools.h"

namespace aul {

namespace {

const JV* fn_of(const JV& tc) {
    const JV* f = tc.get("function");
    return f ? f : &tc;
}

// Inkling tool calls carry their arguments as a JSON object (or a string that
// parses to one); keep the object key order for the template's stable sort.
void inkling_args(const JV* args, std::vector<ChatToolArg>& out) {
    if (!args) return;
    JV parsed;
    const JV* obj = args;
    if (args->type == JV::STR) {
        if (!json_parse_full(args->str, parsed) || parsed.type != JV::OBJ) return;
        obj = &parsed;
    }
    if (obj->type != JV::OBJ) return;
    for (const auto& kv : obj->obj) out.push_back({kv.first, jv_json(kv.second)});
}

} // namespace

void parse_chat_messages(const JV& j, std::vector<ChatMsg>& out, bool lfm, bool xml, bool inkling,
                         bool minicpm5, bool vision, bool r1_qwen) {
    const JV* ms = j.type == JV::ARR ? &j : j.get("messages");
    if (!ms || ms->type != JV::ARR) return;
    for (const JV& m : ms->arr) {
        ChatMsg cm;
        if (auto* r = m.get("role")) cm.role = r->s("user");
        if (inkling && cm.role == "developer") cm.role = "system";
        if (auto* c = m.get("content")) {
            if (c->type == JV::STR) {
                cm.content = c->str;
            } else if (c->type == JV::ARR) {
                if (inkling) {
                    for (const JV& part : c->arr) {
                        ChatPart p;
                        if (part.type == JV::STR) {
                            p.type = "text";
                            p.text = part.str;
                        } else {
                            if (auto* t = part.get("type")) p.type = t->s();
                            if (auto* x = part.get("text")) p.text = x->s();
                            if (p.type.empty()) p.type = "text";
                        }
                        cm.parts.push_back(std::move(p));
                    }
                } else {
                    for (const JV& part : c->arr) {
                        if (auto* t = part.get("text")) cm.content += t->s();
                        // Qwen4 media: keep the ordered parts so the template can
                        // emit vision_start/image_pad/vision_end placeholders.
                        if (vision) {
                            ChatPart p;
                            if (auto* t = part.get("type")) p.type = t->s();
                            if (auto* t = part.get("text")) p.text = t->s();
                            const JV* iu = part.get("image_url");
                            if (!iu) iu = part.get("image");
                            if (iu) {
                                if (iu->type == JV::STR) p.image_url = iu->str;
                                else if (auto* u = iu->get("url")) p.image_url = u->s();
                                if (p.type.empty()) p.type = "image_url";
                            }
                            if (p.type.empty()) p.type = "text";
                            cm.parts.push_back(std::move(p));
                        }
                    }
                }
            }
        }
        if (auto* r = m.get("reasoning_content")) cm.reasoning_content = r->s();
        if (auto* n = m.get("name")) cm.name = n->s();
        if (auto* id = m.get("tool_call_id")) cm.tool_call_id = id->s();
        if (auto* tcs = m.get("tool_calls")) {
            if (r1_qwen && tcs->type == JV::ARR) {
                // R1 template renders calls from the structured form; fill
                // `calls` like Inkling (the generic tool_calls string below is
                // kept as a fallback for templates that use it).
                for (const JV& tc : tcs->arr) {
                    ChatToolCall call;
                    if (auto* id = tc.get("id")) call.id = id->s();
                    const JV* f = fn_of(tc);
                    if (auto* n = f->get("name")) call.name = n->s();
                    inkling_args(f->get("arguments"), call.args);
                    cm.calls.push_back(std::move(call));
                }
            }
            if (inkling) {
                if (tcs->type == JV::ARR) {
                    for (const JV& tc : tcs->arr) {
                        ChatToolCall call;
                        if (auto* id = tc.get("id")) call.id = id->s();
                        const JV* f = fn_of(tc);
                        if (auto* n = f->get("name")) call.name = n->s();
                        inkling_args(f->get("arguments"), call.args);
                        cm.calls.push_back(std::move(call));
                    }
                }
            } else {
                cm.tool_calls = lfm ? render_assistant_tool_calls_lfm(*tcs)
                               : minicpm5 ? render_assistant_tool_calls_minicpm5(*tcs)
                                          : render_assistant_tool_calls(*tcs, xml);
            }
        }
        out.push_back(std::move(cm));
    }
}

} // namespace aul
