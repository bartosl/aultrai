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

// List raw chat.json documents (validated JSON objects) from disk.
bool chat_list(std::vector<std::string>& out, std::string* err);

// Atomically write <id>/chat.json and make sure <id>/workspace exists.
bool chat_save(const std::string& id, const std::string& json, std::string* err);

// Remove the whole conversation folder (chat.json + workspace/).
bool chat_delete(const std::string& id, std::string* err);

} // namespace aul
