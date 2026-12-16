// DSpark draft, engine-side context (MCP5-P4.2): layer resolution for the
// hidden-state capture hook and the AULTRAI_DSPARK_DUMP readback.
#include "model/dspark_ctx.h"

#include "model.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace aul {
namespace dspark {
namespace {

// "a,b,c" -> ints. Rejects empty entries and trailing garbage so a typo in
// AULTRAI_DSPARK_LAYERS cannot silently fall back to the metadata list.
bool parse_ids(const char* s, std::vector<int>& out, std::string& err) {
    out.clear();
    const char* p = s;
    while (*p) {
        while (*p == ' ' || *p == '\t') p++;
        char* end = nullptr;
        const long v = strtol(p, &end, 10);
        if (end == p) {
            err = "AULTRAI_DSPARK_LAYERS: expected comma-separated integers";
            return false;
        }
        out.push_back((int)v);
        p = end;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == ',') {
            p++;
            if (!*p) {
                err = "AULTRAI_DSPARK_LAYERS: trailing comma";
                return false;
            }
            continue;
        }
        if (*p) {
            err = "AULTRAI_DSPARK_LAYERS: unexpected character after a layer id";
            return false;
        }
    }
    return true;
}

} // namespace

std::unique_ptr<DSparkCtx> DSparkCtx::load(const std::string& path, int n_target_layers,
                                           std::string& err) {
    DraftInfo info;
    if (!load_draft(path, info, err)) return nullptr;

    std::vector<int> ids;
    bool overridden = false;
    if (const char* ov = getenv("AULTRAI_DSPARK_LAYERS"); ov && *ov) {
        if (!parse_ids(ov, ids, err)) return nullptr;
        overridden = true;
    } else {
        ids = info.target_layers;
        // HF DFlash target_layer_ids index outputs.hidden_states[k], where
        // hidden_states[0] is inputs_embeds and hidden_states[k] (k >= 1) is
        // the output of 0-based decoder layer k - 1.
        const char* raw = getenv("AULTRAI_DSPARK_RAW_LAYERS");
        if (!(raw && *raw && strcmp(raw, "0") != 0)) {
            for (int& id : ids)
                if (id > 0) id -= 1;
        }
    }
    char buf[192];
    if ((int)ids.size() != info.layers) {
        snprintf(buf, sizeof buf,
                 "capture layer list has %zu entries (the draft expects %d planes)", ids.size(),
                 info.layers);
        err = buf;
        return nullptr;
    }
    for (int id : ids) {
        if (id < 0 || id >= n_target_layers) {
            snprintf(buf, sizeof buf,
                     "capture layer %d is outside the target model (0..%d)", id,
                     n_target_layers - 1);
            err = buf;
            return nullptr;
        }
    }

    auto ctx = std::unique_ptr<DSparkCtx>(new DSparkCtx());
    ctx->info_ = std::move(info);
    ctx->layers_ = std::move(ids);
    ctx->overridden_ = overridden;
    return ctx;
}

} // namespace dspark

// AULTRAI_DSPARK_DUMP: write row 0 of the capture staging ([n_planes][E] f32)
// so a plane can be compared against the AULTRAI_X_TRACE row of the same layer
// (--dump-x). In the M=1 decode graph row 0 is the last token, the same row
// trace_x copies, so the two are the same position.
void Engine::dspark_dump() {
    if (!dspark_) return;
    if (const char* ag = getenv("AULTRAI_DSPARK_AGREE"); ag && *ag && strcmp(ag, "0")) {
        GenStats saved = stats;
        dspark_agree();
        stats = saved;
    }
    const char* path = getenv("AULTRAI_DSPARK_DUMP");
    if (!path || !*path) return;
    if (!act_.ptr || act_off_.DSPARK_CAP == 0) return;
    vk.invalidate(act_);
    const float* a = (const float*)act_.ptr + act_off_.DSPARK_CAP;
    const int planes = dspark_->planes(), width = cfg.n_embd;
    FILE* f = fopen(path, "wb");
    if (!f) {
        logi("[dspark] cannot write %s", path);
        return;
    }
    const size_t n = fwrite(a, sizeof(float), (size_t)planes * (size_t)width, f);
    fclose(f);
    logi("[dspark] dump: %zu floats (%d planes x %d, row 0) -> %s", n, planes, width, path);
}

} // namespace aul
