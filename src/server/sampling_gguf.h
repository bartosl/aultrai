// Vendor sampling overrides from GGUF metadata.
//
// Granite GGUFs ship `general.sampling.temp` / `general.sampling.top_p` (and
// may carry top_k); when present these are used verbatim instead of the
// per-architecture table. Scoped to granite so every other model keeps its
// existing table (MiniCPM5 ships 1.0/0.95 but its card deliberately uses a
// different non-thinking config).
#pragma once
#include "gguf.h"
#include "model/sampling_defaults.h"

namespace aul {

struct VendorSampling {
    bool has_temp = false, has_top_p = false, has_top_k = false;
    float temp = 0.0f, top_p = 0.0f;
    int top_k = 0;
};

inline VendorSampling read_vendor_sampling(const GGUF& g) {
    VendorSampling v;
    if (const GGUFValue* t = g.find_kv("general.sampling.temp")) {
        v.has_temp = true;
        v.temp = (float)t->as_f();
    }
    if (const GGUFValue* t = g.find_kv("general.sampling.top_p")) {
        v.has_top_p = true;
        v.top_p = (float)t->as_f();
    }
    if (const GGUFValue* t = g.find_kv("general.sampling.top_k")) {
        v.has_top_k = true;
        v.top_k = (int)t->as_i();
    }
    return v;
}

inline void apply_vendor_sampling(const VendorSampling& v, SamplingDefaults& d) {
    if (v.has_temp) d.temp = v.temp;
    if (v.has_top_p) d.top_p = v.top_p;
    if (v.has_top_k) d.top_k = v.top_k;
}

} // namespace aul
