// VK microtest runner main - see vk_harness.h.
// Usage: vk_main.exe [name_filter]
// Runs the registered cases through the real production plumbing (small
// synthetic buffers, no GGUF / no 20 GB engine). Prints JSONL rows consumed
// by tests/run_vk.ps1; a nonzero exit means at least one kernel failed its
// CPU-reference check.
#include "vk_harness.h"
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace aul;

int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : nullptr;
    H h;
    if (const char* it = getenv("AULTRAI_VK_ITERS")) h.iters = atoi(it);
    try {
        h.setup();
    } catch (const std::exception& ex) {
        printf("{\"m\":\"vk.SETUP_FAIL\",\"err\":\"%s\"}\n", ex.what());
        return 2;
    }

    h.run_all(cases_elem(), filter);
    h.run_all(cases_gemm(), filter);
    h.run_all(cases_attn(), filter);
    h.run_all(cases_ssm(), filter);
    h.run_all(registered_cases(), filter);

    printf("{\"m\":\"vk.summary\",\"cases\":%zu,\"fails\":%zu}\n", h.ntotal, h.nfail);
    fflush(stdout);
    h.shutdown();
    return h.nfail ? 1 : 0;
}
