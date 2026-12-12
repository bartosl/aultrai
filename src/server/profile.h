// Server-side profile: one JSON document that survives a restart, a new
// browser window and a different --port. The UI keeps localStorage as a cache,
// but the profile under plat::config_dir() is the source of truth.
#pragma once
#include <cstdint>
#include <string>

namespace aul {

std::string profile_path();

// Atomic replace: write <path>.tmp, then replace path in one step
// (MoveFileExA+REPLACE_EXISTING on Windows, rename() on POSIX). On failure the
// old destination and the .tmp are left untouched.
bool atomic_write_file(const std::string& path, const std::string& data, std::string* err);

// Current document and its revision (0 when the file does not exist yet).
bool profile_load(std::string& json, uint64_t& rev, std::string* err);

// Replace the document. expected_rev must match the current revision (409 on
// mismatch); the stored revision becomes new_rev.
bool profile_store(const std::string& json, uint64_t expected_rev, uint64_t& new_rev,
                   std::string* err);

bool profile_export_to(const std::string& dst, std::string* err);
bool profile_import_from(const std::string& src, std::string* err);

} // namespace aul
