#pragma once
#include "model.h"
#include "tokenizer.h"
#include <string>
#include <vector>

namespace aul {

// Decode "data:image/...;base64,..." into raw bytes. Other URL forms are
// rejected (the first image path is inline base64).
bool decode_data_url(const std::string& url, std::vector<uint8_t>& bytes, std::string& err);

// Decode every image/image_url part in the request and return RGB pixels.
bool collect_images(const std::vector<ChatMsg>& msgs, std::vector<ImageInput>& out,
                    std::string& err);

} // namespace aul
