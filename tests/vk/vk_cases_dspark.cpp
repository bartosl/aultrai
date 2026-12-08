// P4.2: dspark_capture copies m rows of act[src] into plane `plane` of a
// [m][planes][width] f32 staging arena with the destination row stride. It is
// a pure f32 copy, so the check is bit-exact. The synthetic layout matches the
// engine (plane-major inside a row: dst + row*planes*width + plane*width + i)
// and the runtime row mask dyn[4] is exercised separately.
#include "vk_harness.h"

namespace aul {

static bool c_dspark_capture(H& h) {
    const int width = 64, rows = 3, planes = 5, stride = planes * width, plane = 2;
    std::vector<float> src((size_t)rows * width);
    for (auto& v : src) v = h.rndf();
    h.set_act(A_X, src.data(), src.size());
    std::vector<float> poison((size_t)rows * stride, -777.0f);
    PC pc{};
    pc.u[0] = A_X; pc.u[1] = A_LOGITS; pc.u[2] = width; pc.u[3] = plane; pc.u[4] = stride;
    VkPipeline p = h.pipe("dspark_capture");
    const uint32_t gx = (uint32_t)rows * ((width + 255) / 256);

    // A: dyn[4] = rows -> every row copied into the one plane, all other planes
    // and all bytes outside the destination slice stay untouched.
    uint32_t d[16] = {0};
    d[4] = (uint32_t)rows;
    h.wr(h.dyn, 0, d, sizeof(d));
    h.set_act(A_LOGITS, poison.data(), poison.size());
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_LOGITS, poison.size());
    std::vector<float> ref = poison;
    for (int r = 0; r < rows; r++)
        for (int i = 0; i < width; i++)
            ref[(size_t)r * stride + plane * width + i] = src[(size_t)r * width + i];
    bool ok = h.cmp_exact("dspark_capture", got.data(), ref.data(), ref.size() * 4);

    // B: dyn[4] = 2 -> row 2 is not valid in the chunk and must not be copied
    // (the last prefill chunk is shorter than the captured M).
    d[4] = 2;
    h.wr(h.dyn, 0, d, sizeof(d));
    h.set_act(A_LOGITS, poison.data(), poison.size());
    h.dispatch(p, gx, 1, 1, pc);
    got = h.get_act(A_LOGITS, poison.size());
    ref = poison;
    for (int r = 0; r < 2; r++)
        for (int i = 0; i < width; i++)
            ref[(size_t)r * stride + plane * width + i] = src[(size_t)r * width + i];
    ok = h.cmp_exact("dspark_capture_mask", got.data(), ref.data(), ref.size() * 4) && ok;

    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report("dspark_capture", ok, ns, (double)src.size() * 4 * 2);
    return ok;
}

VK_REGISTER_CASE("dspark_capture", c_dspark_capture);

} // namespace aul
