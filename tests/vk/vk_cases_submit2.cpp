// VkCtx::submit2: two command buffers, one fence, one wait. The second command
// buffer starts with the production compute barrier, the same shape the MTP
// head pass uses when it is submitted right after the verify pass.
#include "vk_harness.h"

namespace aul {
namespace {

bool c_submit2_two_buffers(H& h) {
    const uint32_t n = 4096;
    std::vector<float> src(n), got(n);
    for (auto& x : src) x = h.rndf();
    h.zero();
    h.set_act(A_X, src.data(), n);

    VkPipeline p = h.pipe("copyf");
    auto rec = [&](VkCommandBuffer cb, uint32_t s, uint32_t d) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, h.vk.pl, 0, 1, &h.vk.ds, 0,
                                nullptr);
        PC pc{};
        pc.u[0] = s; pc.u[1] = d; pc.u[2] = n;
        vkCmdPushConstants(cb, h.vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, (n + 255) / 256, 1, 1);
    };

    VkCommandBuffer cb0 = h.vk.begin(true);
    rec(cb0, A_X, A_TMP);
    h.vk.end(cb0);

    VkCommandBuffer cb1 = h.vk.begin(true);
    h.vk.barrier(cb1);  // barrier inside the second CB, not a separate submit
    rec(cb1, A_TMP, A_OUT);
    h.vk.end(cb1);

    h.vk.submit2(cb0, cb1);
    h.vk.wait();
    h.vk.wait();  // redundant wait with no fence in flight must be a no-op
    vkFreeCommandBuffers(h.vk.dev, h.vk.cmdpool, 1, &cb0);
    vkFreeCommandBuffers(h.vk.dev, h.vk.cmdpool, 1, &cb1);

    got = h.get_act(A_OUT, n);
    bool ok = h.cmp_exact("submit2", got.data(), src.data(), n * sizeof(float));

    // The fence flag must be clear again: a plain submit/wait still works.
    VkCommandBuffer cb2 = h.vk.begin(true);
    rec(cb2, A_OUT, A_RES);
    h.vk.end(cb2);
    h.vk.submit(cb2);
    h.vk.wait();
    vkFreeCommandBuffers(h.vk.dev, h.vk.cmdpool, 1, &cb2);
    got = h.get_act(A_RES, n);
    ok = h.cmp_exact("submit_after_submit2", got.data(), src.data(), n * sizeof(float)) && ok;

    h.report("submit2_two_buffers", ok, 0, 0);
    return ok;
}

}  // namespace

VK_REGISTER_CASE("submit2_two_buffers", c_submit2_two_buffers);

}  // namespace aul
