// Read-only mmproj (multimodal projector) GGUF inspection.
#pragma once
#include <string>

namespace aul {

// Print architecture, every metadata KV and the tensor table of a projector
// GGUF without constructing a Tokenizer (mmproj files carry no tokenizer).
int mmproj_info(const std::string& path);

} // namespace aul
