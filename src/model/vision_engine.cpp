// Engine-side vision wiring: image prompt expansion, per-token mRoPE positions
// and the decoder embedding overwrite. The encoder itself lives in
// vision_graph.cpp; this file only touches the prompt/KV bookkeeping.
#include "model.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace aul {

void Engine::clear_image_prompt() {
    prompt_mrope_ = false;
    image_pending_ = false;
    tok_t_.clear();
    tok_h_.clear();
    tok_w_.clear();
    tok_img_.clear();
    tok_img_i_.clear();
    std::vector<float>().swap(img_emb_);
}

bool Engine::prepare_image_prompt(std::vector<int32_t>& ids,
                                  const std::vector<ImageInput>& images, std::string& err) {
    clear_image_prompt();
    if (images.empty()) return true;
    if (!vision_ || !vision_->ready()) {
        err = "this model has no vision projector (run with --mmproj or place mmproj-*.gguf next to it)";
        return false;
    }
    const int32_t pad = tok.token_id("<|image_pad|>");
    if (pad < 0) {
        err = "tokenizer has no <|image_pad|>";
        return false;
    }
    size_t slots = 0;
    for (int32_t id : ids)
        if (id == pad) slots++;
    if (slots != images.size()) {
        err = "image count mismatch: prompt has " + std::to_string(slots) + " placeholders, request has " +
              std::to_string(images.size());
        return false;
    }
    if (!vision_->graph_ready()) {
        if (!vision_->init_graph(vk, dyn_)) {
            err = "vision graph init failed";
            return false;
        }
    }
    const size_t per_img = (size_t)vision_->config().tokens * (size_t)vision_->config().proj_dim;
    img_emb_.assign(per_img * images.size(), 0.0f);
    for (size_t k = 0; k < images.size(); k++) {
        std::vector<float> out;
        if (!vision_->encode(images[k].rgb.data(), images[k].width, images[k].height, out, err)) {
            clear_image_prompt();
            vk.bind_all(bind_list_);
            return false;
        }
        if (out.size() != per_img) {
            err = "projector returned an unexpected token count";
            clear_image_prompt();
            vk.bind_all(bind_list_);
            return false;
        }
        memcpy(img_emb_.data() + k * per_img, out.data(), per_img * sizeof(float));
        logi("[mmproj] image %zu/%zu %dx%d -> %.1f ms", k + 1, images.size(), images[k].width,
             images[k].height, vision_->last_ms());
    }
    // encode() bound the projector's descriptor set; restore the engine's.
    vk.bind_all(bind_list_);

    const int tokens = vision_->config().tokens;
    const int grid = (int)std::lround(std::sqrt((double)tokens));
    std::vector<int32_t> out;
    out.reserve(ids.size() + (size_t)images.size() * (size_t)(tokens - 1));
    tok_t_.reserve(out.capacity());
    tok_h_.reserve(out.capacity());
    tok_w_.reserve(out.capacity());
    tok_img_.reserve(out.capacity());
    tok_img_i_.reserve(out.capacity());
    size_t img = 0;
    uint32_t pos = 0;
    for (int32_t id : ids) {
        if (id == pad) {
            for (int i = 0; i < tokens; i++) {
                out.push_back(id);
                tok_t_.push_back(pos);                       // t = pos0
                tok_h_.push_back(pos + (uint32_t)(i / grid)); // row
                tok_w_.push_back(pos + (uint32_t)(i % grid)); // col
                tok_img_.push_back((int32_t)img);
                tok_img_i_.push_back(i);
            }
            pos += (uint32_t)grid; // max(h,w) + 1
            img++;
        } else {
            out.push_back(id);
            tok_t_.push_back(pos);
            tok_h_.push_back(pos);
            tok_w_.push_back(pos);
            tok_img_.push_back(-1);
            tok_img_i_.push_back(-1);
            pos++;
        }
    }
    ids.swap(out);
    prompt_mrope_ = true;
    image_pending_ = true;
    rope_pos_ = 0;
    return true;
}

} // namespace aul
