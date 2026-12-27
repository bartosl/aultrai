// Server-side conversation storage.
//
// Layout under the workspace root (default <exe_dir>/chats):
//   <conversation-id>/chat.json   full conversation object (messages, title, ...)
//   <conversation-id>/workspace/  sandboxed files for that conversation
// The conversation id is a local date-time stamp created by the UI
// (YYYY-MM-DD_HH-MM-SS, with -2, -3, ... on a collision).
#pragma once
#include <string>
#include <vector>

namespace aul {

bool chat_id_valid(const std::string& id);

// Absolute folder of one conversation (empty when id is invalid).
std::string chat_dir(const std::string& id);
std::string chat_workspace_dir(const std::string& id);
// Optional persisted model-context checkpoint for a conversation:
// <chat_dir>/context.bin for tool-enabled prompts and
// <chat_dir>/context_notools.bin for prompts without tools.
std::string chat_context_path(const std::string& id, bool with_tools = true);
// Checkpoint path for OpenAI-compatible clients that do not send a chat_id.
// Keyed by model + the first user message so a growing conversation resumes.
// Returns empty when AULTRAI_NO_API_CONTEXT is set.
std::string context_api_path(const std::string& model, const std::string& basis,
                              bool with_tools);

// List raw chat.json documents (validated JSON objects) from disk.
bool chat_list(std::vector<std::string>& out, std::string* err);

// Atomically write <id>/chat.json and make sure <id>/workspace exists.
bool chat_save(const std::string& id, const std::string& json, std::string* err);

// Remove the whole conversation folder (chat.json + workspace/).
bool chat_delete(const std::string& id, std::string* err);

} // namespace aul
