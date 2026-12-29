#pragma once
#include "server/json.h"
#include <string>
#include <vector>

namespace aul {

struct ToolSpec {          // one function as sent by the client
    std::string name, desc, params; // params = JSON schema object
    std::string raw;      // exact client dict re-serialized HF-tojson style
};

struct ToolCallOut {
    std::string id, name, arguments; // arguments = JSON object text
};
bool parse_xml_tool_call(const std::string& body, ToolCallOut& out);
bool parse_json_tool_call(const std::string& body, ToolCallOut& out);
struct ToolRegistry;
bool parse_tool_call(const std::string& body, ToolCallOut& out);
bool parse_tool_call_schema(const std::string& body, const ToolRegistry& reg, ToolCallOut& out,
                            std::string* reject_reason = nullptr);
bool parse_tool_calls_schema(const std::string& body, const ToolRegistry& reg,
                             std::vector<ToolCallOut>& out,
                             std::string* reject_reason = nullptr);
// Streaming detector for a bare/fenced JSON tool call (DeepSeek-R1-Distill-Qwen
// and similar emit {"name":..,"arguments":{..}} without <tool_call> tags).
// start/end are offsets into the scanned buffer; consume [start,end).
struct JsonToolScan {
    size_t start = std::string::npos; // earliest candidate, or npos
    size_t end = 0;
    bool pending = false;             // candidate seen, object/fence incomplete
    bool is_call = false;             // complete and parses as a tool call
    ToolCallOut call;
};
JsonToolScan scan_json_tool_call(const std::string& buf, bool final);
// Inkling: optional visible name prefix + {"name":..,"args":{..}}; args must object.
bool parse_inkling_tool_call(const std::string& body, ToolCallOut& out);
std::string render_tools_xml(const std::vector<ToolSpec>& tools);
std::string render_tools_json(const std::vector<ToolSpec>& tools);
// Plain-text tools block (no ChatML <|im_start|>/<|im_end|> markers) for
// Granite, Llama 3, Flint, DeepSeek-R1-Distill, and other non-ChatML templates.
std::string render_tools_plain_block(const std::string& sys, const std::vector<ToolSpec>& tools);
std::string system_block_with_tools(const std::string& sys, const std::vector<ToolSpec>& tools, bool xml);
std::string system_block_qwen35moe(const std::string& sys, const std::vector<ToolSpec>& tools);
std::string system_block_minicpm5(const std::string& sys, const std::vector<ToolSpec>& tools);
// LiquidAI LFM2.5: system message = instructions + "List of tools: [json, ...]"
std::string system_block_lfm(const std::string& sys, const std::vector<ToolSpec>& tools,
                             const char* instructions);
std::string render_assistant_tool_calls(const JV& tcs, bool xml);
std::string render_assistant_tool_calls_minicpm5(const JV& tcs);
// <|tool_call_start|>[name(arg=value, ...)]<|tool_call_end|>
std::string render_assistant_tool_calls_lfm(const JV& tcs);
bool parse_lfm_tool_call(const std::string& body, std::vector<ToolCallOut>& out);
bool looks_like_lfm_tool_body(const std::string& body);
}
