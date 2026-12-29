// Server-side conversation storage.
//
// Layout under the workspace root (default <exe_dir>/chats):
//   <conversation-id>/chat.json   full conversation object (messages, title, ...)
//   <conversation-id>/workspace/  sandboxed files for that conversation
// The conversation id is a local date-time stamp created by the UI
// (YYYY-MM-DD_HH-MM-SS, with -2, -3, ... on a collision).
#pragma once
#include <cstdint>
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
// Sanitized filename slug for a model name/path (basename without .gguf).
std::string model_context_slug(const std::string& model);
std::string chat_context_path(const std::string& id, bool with_tools = true,
                              const std::string& model = std::string());
// Checkpoint path for OpenAI-compatible clients that do not send a chat_id.
// Keyed by model + the first user message so a growing conversation resumes.
// Returns empty when AULTRAI_NO_API_CONTEXT is set.
// Root directory for API `.context` checkpoints (defaults to <workspace_root>/.context,
// overridable via AULTRAI_CONTEXT_DIR, e.g. a Windows RAM-disk like R:\aultrai-ctx).
std::string context_cache_dir();
std::string context_api_path(const std::string& model, const std::string& basis,
                              bool with_tools);
// Remove orphaned `*.tmp` and 0-byte `.bin` files from a checkpoint directory.
size_t context_checkpoint_sweep_dir(const std::string& dir);

// List raw chat.json documents (validated JSON objects) from disk.
bool chat_list(std::vector<std::string>& out, std::string* err);

// Atomically write <id>/chat.json and make sure <id>/workspace exists.
bool chat_save(const std::string& id, const std::string& json, std::string* err);

// Remove the whole conversation folder (chat.json + workspace/).
bool chat_delete(const std::string& id, std::string* err);

// Fast header+prefix peek (no GPU I/O): read up to `max_ids` prefix token IDs
// from `path` (or newest matching-suffix/matching-arch sibling in `.context/`).
// Used before prompt construction to pin midnight-sensitive dates to the saved
// checkpoint so KV cache reuse survives across midnight.
bool context_checkpoint_peek_ids(const std::string& path, const std::string& arch,
                                 size_t max_ids, std::vector<int32_t>& out_ids,
                                 std::string* matched_file = nullptr);

// Thread-local Muse prompt date override ("" = use env/clock, "none" = omit,
// "YYYY-MM-DD" = exact date). Managed via RAII around chat_prompt() calls.
void set_muse_prompt_date_override(const std::string& date);

} // namespace aul
