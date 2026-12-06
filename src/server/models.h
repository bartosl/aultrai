#pragma once
#include <string>
#include <vector>

namespace aul {

struct ModelInfo {
    std::string name, path, arch, quant, reason;
    std::string mix;   // top-3 weight types by bytes, e.g. "IQ2_S 15% | IQ2_XXS 15%"
    bool mixed = false; // no type owns half of the weight bytes
    double gb = 0;
    bool supported = false;
    bool shard = false;     // n-gram/PLE table; use as --ple, not as a model
    bool needs_ple = false; // split model: the n-gram/PLE shard must also be passed
};

ModelInfo inspect_model(const std::string& path);
std::vector<ModelInfo> list_models(const std::string& dir);
}
