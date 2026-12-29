#include "model/ds41_chat.h"
#include "server/chat_msg.h"
#include "server/tools.h"
#include "server/tool_runtime.h"
#include <algorithm>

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

std::string lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

bool starts_with_ci(const std::string& s, const char* prefix) {
    size_t i = 0;
    for (; prefix[i]; i++) {
        if (i >= s.size()) return false;
        char a = s[i];
        char b = prefix[i];
        if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

bool looks_like_url_or_path(const std::string& s) {
    if (s.empty()) return false;
    if (starts_with_ci(s, "data:") || starts_with_ci(s, "http://") ||
        starts_with_ci(s, "https://") || starts_with_ci(s, "file://"))
        return true;
    if (s.size() >= 3 && ((s[0] >= 'A' && s[0] <= 'Z') || (s[0] >= 'a' && s[0] <= 'z')) &&
        s[1] == ':' && (s[2] == '\\' || s[2] == '/'))
        return true;
    if (s.size() >= 2 && s[0] == '\\' && s[1] == '\\') return true;
    if (s[0] == '/' && s.find('\n') == std::string::npos && s.size() < 4096) return true;
    return false;
}

std::string pack_meta(const std::string& name, const std::string& mime,
                      const std::string& hint = std::string()) {
    std::string out = "\x1fMETA\x1f";
    auto clean = [](std::string v) {
        for (char& c : v) {
            if (c == '\x1f' || c == '\r' || c == '\n') c = ' ';
        }
        return v;
    };
    out += clean(name);
    out += '\x1f';
    out += clean(mime);
    if (!hint.empty()) {
        out += '\x1f';
        out += clean(hint);
    }
    return out;
}

std::string wrap_b64_if_raw(const std::string& val, const std::string& mime_fallback) {
    if (val.empty()) return val;
    if (looks_like_url_or_path(val)) return val;
    const std::string mime = mime_fallback.empty() ? "application/octet-stream" : mime_fallback;
    return "data:" + mime + ";base64," + val;
}

std::string extract_url_field(const JV* v) {
    if (!v) return {};
    if (v->type == JV::STR) return v->str;
    if (v->type == JV::OBJ) {
        if (auto* u = v->get("url")) return u->s();
        if (auto* u = v->get("uri")) return u->s();
        if (auto* u = v->get("path")) return u->s();
        if (auto* u = v->get("file_url")) return u->s();
        if (auto* u = v->get("file_data")) return u->s();
        if (auto* u = v->get("data")) return u->s();
    }
    return {};
}

// Parse one structured content part (OpenAI, OpenAI Responses, OpenCode, Anthropic, WebUI).
void parse_content_part(const JV& part, ChatMsg& cm, bool& has_media_or_file) {
    if (part.type == JV::STR) {
        cm.content += part.str;
        ChatPart p;
        p.type = "text";
        p.text = part.str;
        cm.parts.push_back(std::move(p));
        return;
    }
    if (part.type != JV::OBJ) return;

    std::string raw_type;
    if (auto* t = part.get("type")) raw_type = lower_ascii(t->s());

    // 1. Plain text parts
    if (raw_type == "text" || raw_type == "input_text" || raw_type == "output_text") {
        std::string txt;
        if (auto* x = part.get("text")) txt = x->s();
        cm.content += txt;
        ChatPart p;
        p.type = "text";
        p.text = std::move(txt);
        cm.parts.push_back(std::move(p));
        return;
    }

    // Extract common metadata hints
    std::string filename, mime, hint;
    if (auto* fn = part.get("filename")) filename = fn->s();
    else if (auto* fn = part.get("name")) filename = fn->s();
    else if (auto* fn = part.get("title")) filename = fn->s();
    if (auto* mt = part.get("mime")) mime = mt->s();
    else if (auto* mt = part.get("mime_type")) mime = mt->s();
    else if (auto* mt = part.get("media_type")) mime = mt->s();
    else if (auto* mt = part.get("content_type")) mime = mt->s();

    // Optional video sampling hints (max_frames)
    if (auto* mf = part.get("max_frames")) {
        int n = (int)mf->n(0);
        if (n > 0) hint = "frames=" + std::to_string(n);
    }

    // 2. Video parts (OpenAI-style video_url, input_video, video, or video_url field)
    const JV* vu = part.get("video_url");
    if (!vu) vu = part.get("video");
    if (raw_type == "video" || raw_type == "input_video" || raw_type == "video_url" || vu != nullptr) {
        has_media_or_file = true;
        std::string url = extract_url_field(vu);
        if (vu && vu->type == JV::OBJ) {
            if (filename.empty()) {
                if (auto* fn = vu->get("filename")) filename = fn->s();
                else if (auto* fn = vu->get("name")) filename = fn->s();
            }
            if (mime.empty()) {
                if (auto* mt = vu->get("mime_type")) mime = mt->s();
                else if (auto* mt = vu->get("media_type")) mime = mt->s();
            }
            if (hint.empty()) {
                if (auto* mf = vu->get("max_frames")) {
                    int n = (int)mf->n(0);
                    if (n > 0) hint = "frames=" + std::to_string(n);
                }
            }
        }
        if (url.empty()) url = extract_url_field(&part);
        if (url.empty()) {
            if (auto* src = part.get("source"); src && src->type == JV::OBJ) {
                if (mime.empty())
                    if (auto* mt = src->get("media_type")) mime = mt->s();
                if (auto* u = src->get("url")) url = u->s();
                else if (auto* d = src->get("data"))
                    url = wrap_b64_if_raw(d->s(), mime.empty() ? "video/mp4" : mime);
            }
        }
        url = wrap_b64_if_raw(url, mime.empty() ? "video/mp4" : mime);
        ChatPart p;
        p.type = "video_url";
        p.image_url = std::move(url);
        p.text = pack_meta(filename, mime, hint);
        cm.parts.push_back(std::move(p));
        return;
    }

    // 3. Audio parts (input_audio, audio_url, audio)
    const JV* au = part.get("input_audio");
    if (!au) au = part.get("audio_url");
    if (!au) au = part.get("audio");
    if (raw_type == "audio" || raw_type == "input_audio" || raw_type == "audio_url" || au != nullptr) {
        has_media_or_file = true;
        std::string url;
        if (au && au->type == JV::OBJ) {
            if (mime.empty()) {
                if (auto* fmt = au->get("format")) mime = "audio/" + lower_ascii(fmt->s());
                else if (auto* mt = au->get("mime_type")) mime = mt->s();
            }
            if (filename.empty()) {
                if (auto* fn = au->get("filename")) filename = fn->s();
            }
            if (auto* u = au->get("url")) url = u->s();
            else if (auto* d = au->get("data"))
                url = wrap_b64_if_raw(d->s(), mime.empty() ? "audio/wav" : mime);
        } else {
            url = extract_url_field(au);
        }
        if (url.empty()) url = extract_url_field(&part);
        url = wrap_b64_if_raw(url, mime.empty() ? "audio/wav" : mime);
        ChatPart p;
        p.type = "audio";
        p.image_url = std::move(url);
        p.text = pack_meta(filename, mime);
        cm.parts.push_back(std::move(p));
        return;
    }

    // 4. Image parts (image_url, input_image, image, Anthropic image source)
    const JV* iu = part.get("image_url");
    if (!iu) iu = part.get("image");
    if (raw_type == "image" || raw_type == "input_image" || raw_type == "image_url" || iu != nullptr) {
        has_media_or_file = true;
        std::string url = extract_url_field(iu);
        if (iu && iu->type == JV::OBJ) {
            if (filename.empty()) {
                if (auto* fn = iu->get("filename")) filename = fn->s();
                else if (auto* fn = iu->get("name")) filename = fn->s();
            }
            if (mime.empty()) {
                if (auto* mt = iu->get("mime_type")) mime = mt->s();
                else if (auto* mt = iu->get("media_type")) mime = mt->s();
            }
        }
        if (url.empty()) {
            if (auto* src = part.get("source"); src && src->type == JV::OBJ) {
                if (mime.empty())
                    if (auto* mt = src->get("media_type")) mime = mt->s();
                if (auto* u = src->get("url")) url = u->s();
                else if (auto* d = src->get("data"))
                    url = wrap_b64_if_raw(d->s(), mime.empty() ? "image/png" : mime);
            }
        }
        if (url.empty()) url = extract_url_field(&part);
        url = wrap_b64_if_raw(url, mime.empty() ? "image/png" : mime);
        ChatPart p;
        p.type = "image_url";
        p.image_url = std::move(url);
        p.text = pack_meta(filename, mime);
        cm.parts.push_back(std::move(p));
        return;
    }

    // 5. File / document / attachment parts (OpenAI file/input_file, OpenCode file, Anthropic document)
    const JV* fo = part.get("file");
    if (!fo) fo = part.get("document");
    const bool is_file =
        raw_type == "file" || raw_type == "input_file" || raw_type == "document" ||
        raw_type == "attachment" || fo != nullptr || part.get("file_data") != nullptr ||
        part.get("file_url") != nullptr || part.get("source") != nullptr;
    if (is_file) {
        has_media_or_file = true;
        std::string url;
        std::string inline_text;
        if (fo && fo->type == JV::OBJ) {
            if (filename.empty()) {
                if (auto* fn = fo->get("filename")) filename = fn->s();
                else if (auto* fn = fo->get("name")) filename = fn->s();
                else if (auto* fn = fo->get("title")) filename = fn->s();
            }
            if (mime.empty()) {
                if (auto* mt = fo->get("mime")) mime = mt->s();
                else if (auto* mt = fo->get("mime_type")) mime = mt->s();
                else if (auto* mt = fo->get("media_type")) mime = mt->s();
            }
            if (auto* fd = fo->get("file_data")) url = fd->s();
            else if (auto* fu = fo->get("file_url")) url = fu->s();
            else if (auto* u = fo->get("url")) url = u->s();
            else if (auto* p = fo->get("path")) url = p->s();
            else if (auto* d = fo->get("data")) url = d->s();
            else if (auto* t = fo->get("text")) inline_text = t->s();
        }
        if (url.empty() && inline_text.empty()) {
            if (auto* src = part.get("source"); src && src->type == JV::OBJ) {
                std::string stype;
                if (auto* st = src->get("type")) stype = lower_ascii(st->s());
                if (mime.empty())
                    if (auto* mt = src->get("media_type")) mime = mt->s();
                if (stype == "text") {
                    if (auto* d = src->get("data")) inline_text = d->s();
                } else if (auto* u = src->get("url")) {
                    url = u->s();
                } else if (auto* d = src->get("data")) {
                    url = wrap_b64_if_raw(d->s(), mime);
                }
            }
        }
        if (url.empty() && inline_text.empty()) {
            if (auto* fd = part.get("file_data")) url = fd->s();
            else if (auto* fu = part.get("file_url")) url = fu->s();
            else if (auto* u = part.get("url")) url = u->s();
            else if (auto* p = part.get("path")) url = p->s();
            else if (auto* d = part.get("data")) url = d->s();
            else if (auto* t = part.get("text")) inline_text = t->s();
        }
        if (!inline_text.empty() && url.empty()) {
            std::string block = "\n[File: " + (filename.empty() ? std::string("inline.txt") : filename) +
                                "]\n" + inline_text + "\n[/File]\n";
            cm.content += block;
            ChatPart p;
            p.type = "text";
            p.text = std::move(block);
            cm.parts.push_back(std::move(p));
            return;
        }
        url = wrap_b64_if_raw(url, mime);
        ChatPart p;
        p.type = "file";
        p.image_url = std::move(url);
        p.text = pack_meta(filename, mime);
        cm.parts.push_back(std::move(p));
        return;
    }

    // 6. Unknown structured part: preserve text if present, otherwise inspect url/data
    if (auto* x = part.get("text")) {
        cm.content += x->s();
        ChatPart p;
        p.type = "text";
        p.text = x->s();
        cm.parts.push_back(std::move(p));
        return;
    }
    const std::string fallback_url = extract_url_field(&part);
    if (!fallback_url.empty()) {
        has_media_or_file = true;
        ChatPart p;
        p.type = "file";
        p.image_url = wrap_b64_if_raw(fallback_url, mime);
        p.text = pack_meta(filename.empty() ? raw_type : filename, mime);
        cm.parts.push_back(std::move(p));
    }
}

} // namespace

void parse_chat_messages(const JV& j, std::vector<ChatMsg>& out, bool lfm, bool xml, bool inkling,
                         bool minicpm5, bool vision, bool r1_qwen, bool ds41, bool gemma4) {
    const JV* ms = j.type == JV::ARR ? &j : j.get("messages");
    if (!ms || ms->type != JV::ARR) return;
    for (const JV& m : ms->arr) {
        ChatMsg cm;
        if (auto* r = m.get("role")) cm.role = r->s("user");
        if (inkling && cm.role == "developer") cm.role = "system";

        bool has_media_or_file = false;
        if (auto* c = m.get("content")) {
            if (c->type == JV::STR) {
                cm.content = c->str;
            } else if (c->type == JV::ARR) {
                for (const JV& part : c->arr) {
                    parse_content_part(part, cm, has_media_or_file);
                }
            }
        }

        // Optional message-level attachments / files arrays (used by WebUI / custom clients)
        for (const char* key : {"attachments", "files"}) {
            if (auto* att = m.get(key); att && att->type == JV::ARR) {
                if (cm.parts.empty() && !cm.content.empty()) {
                    ChatPart tp;
                    tp.type = "text";
                    tp.text = cm.content;
                    cm.parts.push_back(std::move(tp));
                }
                for (const JV& item : att->arr) {
                    parse_content_part(item, cm, has_media_or_file);
                }
            }
        }

        // Preserve exact byte-for-byte legacy behavior for pure-text messages on
        // non-inkling/non-vision paths when no media/file parts were present.
        if (!inkling && !vision && !has_media_or_file) {
            cm.parts.clear();
        }

        if (auto* r = m.get("reasoning_content")) cm.reasoning_content = r->s();
        if (auto* n = m.get("name")) cm.name = n->s();
        if (auto* id = m.get("tool_call_id")) cm.tool_call_id = id->s();
        if (auto* tcs = m.get("tool_calls")) {
            if (r1_qwen && tcs->type == JV::ARR) {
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
                cm.tool_calls = ds41 ? render_assistant_tool_calls_ds41(*tcs)
                               : gemma4 ? render_assistant_tool_calls_gemma4(*tcs)
                               : lfm ? render_assistant_tool_calls_lfm(*tcs)
                               : minicpm5 ? render_assistant_tool_calls_minicpm5(*tcs)
                                          : render_assistant_tool_calls(*tcs, xml);
            }
        }
        out.push_back(std::move(cm));
    }
}

} // namespace aul
