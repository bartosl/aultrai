#pragma once
#include "model.h"
#include "server/model_caps.h"
#include "tokenizer.h"
#include <cstdint>
#include <string>
#include <vector>

namespace aul {

struct MediaPrepSummary {
    int images_encoded = 0;
    int videos_decoded = 0;
    int video_frames_encoded = 0;
    int files_extracted = 0;
    int fallback_notes = 0;
};

// Decode a "data:<mime>;base64,..." or percent-encoded "data:<mime>,..." URL
// into raw bytes. Kept for backward compatibility with existing callers.
bool decode_data_url(const std::string& url, std::vector<uint8_t>& bytes, std::string& err);

// Legacy helper: decode every image/image_url part into RGB pixels (now supports
// data:, file://, local paths, http(s)://, plus PPM/TGA fallback).
bool collect_images(const std::vector<ChatMsg>& msgs, std::vector<ImageInput>& out,
                    std::string& err);

// Capability-aware universal preprocessor for chat attachments:
// - Resolves data:, file://, local paths, and http(s):// URLs
// - Decodes images (WIC + PPM/TGA) and video frames (Media Foundation + ffmpeg)
// - Extracts text from PDF, DOCX, PPTX, XLSX, ODT/ODS/ODP, EPUB, ZIP, and code/text files
// - Emits clean metadata or fallback notes for audio/binary/unsupported modalities
// - Enforces caps.max_images (keeping the newest frames) and keeps placeholder counts
//   synchronized 1:1 with `images` for Engine::prepare_image_prompt().
bool prepare_chat_media_and_files(std::vector<ChatMsg>& msgs, const ModelCaps& caps,
                                  std::vector<ImageInput>& images, std::string& err,
                                  MediaPrepSummary* summary = nullptr);

} // namespace aul
