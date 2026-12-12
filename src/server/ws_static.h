#pragma once

#include <string>

namespace aul {

// Content type for a workspace-relative file name. Unknown extensions keep
// application/octet-stream and are served as an attachment.
bool ws_mime_type(const std::string& path, std::string& type, bool& attachment);

} // namespace aul
