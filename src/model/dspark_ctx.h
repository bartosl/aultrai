// DSpark draft, engine-side context (MCP5-P4.2).
//
// Owns the validated draft metadata (P4.1 loader) plus the resolved target
// layer ids the graph capture hook fires on. Host-side only: no draft weights
// on the GPU and no Vulkan objects live here (P4.3). One unique_ptr member in
// Engine keeps the lifetime tied to the loaded model (L3 of MCP5-P0).
#pragma once
#include "model/dspark.h"

#include <memory>
#include <string>
#include <vector>

namespace aul {
namespace dspark {

class DSparkCtx {
public:
    // Opens + validates the draft and resolves the capture layers against the
    // target's layer count (`n_target_layers` = cfg.n_layers). Returns nullptr
    // with a human-readable `err` on any mismatch; allocates nothing.
    // AULTRAI_DSPARK_LAYERS=a,b,c,d,e overrides the metadata list; the values
    // are compared against the graph's 0-based layer index, i.e. the same
    // numbering as the draft metadata (use it to settle 1-based vs 0-based).
    static std::unique_ptr<DSparkCtx> load(const std::string& path, int n_target_layers,
                                           std::string& err);

    const DraftInfo& info() const { return info_; }
    const std::vector<int>& layers() const { return layers_; }
    int planes() const { return (int)layers_.size(); }
    bool layers_overridden() const { return overridden_; }

    // Plane index for a 0-based target layer id, or -1 when the hook must not
    // fire for this layer.
    int plane_of(int layer) const {
        for (size_t i = 0; i < layers_.size(); i++)
            if (layers_[i] == layer) return (int)i;
        return -1;
    }

private:
    DSparkCtx() = default;

    DraftInfo info_;
    std::vector<int> layers_;
    bool overridden_ = false;
};

} // namespace dspark
} // namespace aul
