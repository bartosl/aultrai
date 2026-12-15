// Standalone micro benchmarks (--bench-gemv, --bw-bench, --lz4-bench).
#include "model.h"
#include "model/internal.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <fstream>

namespace aul {
void Engine::bench_gemv(const std::string& name, int iters) {    const GGUFTensor* t = gguf.find(name);
    if (!t) fail("bench_gemv: tensor %s not found", name.c_str());
    const int cols = (int)t->ne[0];
    const int rows = (int)(t->ne.size() > 1 ? t->ne[1] : 1);
    if (cols % 256) fail("bench_gemv: %s cols %d is not a multiple of 256", name.c_str(), cols);

    // locate the repacked weights the same way the selftest does
    uint64_t off = 0, soff = 0;
    int fmt = 0;
    bool found = false;
    std::string bare = name;
    if (bare.rfind("blk.", 0) == 0) {
        const int li = atoi(bare.c_str() + 4);
        const std::string pre = "blk." + std::to_string(li) + ".";
        if (li >= 0 && li < (int)layers_.size()) {
            const Layer& L = layers_[(size_t)li];
            struct E { const char* n; uint64_t q, s; };
            const std::string suf = bare.substr(pre.size());
            E es[] = {{"attn_qkv.weight", L.qkv_q, L.qkv_s}, {"attn_q.weight", L.qkv_q, L.qkv_s},
                      {"attn_k.weight", L.k_q, L.k_s}, {"attn_v.weight", L.v_q, L.v_s},
                      {"attn_output.weight", L.wo_q, L.wo_s}, {"ffn_gate.weight", L.gu_q, L.gu_s},
                      {"ffn_up.weight", L.gu2_q, L.gu2_s}, {"ffn_down.weight", L.wd_q, L.wd_s},
                      {"ffn_gate_exps.weight", L.ge_q, L.ge_s}, {"ffn_up_exps.weight", L.ue_q, L.ue_s},
                      {"ffn_down_exps.weight", L.de_q, L.de_s}, {"ffn_gate_inp.weight", L.rt_q, L.rt_s},
                      {"ssm_out.weight", L.so_q, L.so_s}, {"attn_gate.weight", L.ag_q, L.ag_s}};
            for (auto& e : es) {
                if (suf == e.n) { off = e.q; soff = e.s; found = true; }
            }
        }
    } else if (name == "output.weight") {
        off = head_q_; soff = head_s_; found = true;
    }
    if (!found) fail("bench_gemv: %s not mapped", name.c_str());
    fmt = native_fmt_of(t->type);
    if (caps_.iq2_c66 && t->type == 16 && (cols % 256) == 0 && !caps_.ds41 &&
        !caps_.inkling && name.find("_exps.") == std::string::npos)
        fmt = 14;
    if (!native_row_bytes(t->type)) fail("bench_gemv: %s is stored as Q8_0, use a native tensor", name.c_str());

    const double rowb = (fmt == 14) ? 66.0 : ((fmt == 20 || fmt == 22) ? 96.0 : (double)native_row_bytes(t->type));
    const double bytes = (double)rows * (double)(cols / 256) * rowb;
    const uint32_t gx = (fmt == 14) ? (uint32_t)((rows + 15) / 16) : (uint32_t)((rows + 3) / 4);
    const uint32_t out = act_off_.LOGITS;

    auto run = [&](bool barriers) -> double {
        VkCommandBuffer cb = vk.begin(true);
        bool saved = nobarrier_;
        nobarrier_ = !barriers;
        for (int i = 0; i < iters; i++) {
            PC pc{};
            pc.u[0] = (uint32_t)(off / 16);
            pc.u[1] = out;
            pc.u[2] = (uint32_t)cols;
            pc.u[3] = (uint32_t)rows;
            pc.u[4] = 0;
            pc.u[5] = (uint32_t)(soff / 2);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gemv_pipe((uint8_t)fmt));
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
            vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
            vkCmdDispatch(cb, gx, 1, 1);
            if (barriers) vk.barrier(cb);
        }
        vk.end(cb);
        double t0 = now_ms();
        vk.submit(cb);
        vk.wait();
        double dt = now_ms() - t0;
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        nobarrier_ = saved;
        return dt;
    };
    run(false); // warm up
    const double tb = run(true);
    const double tn = run(false);
    logi("[bench] %-26s fmt %d %5dx%-6d %.1f MB/kernel", name.c_str(), fmt, cols, rows, bytes / 1e6);
    logi("[bench]   with barrier : %8.3f ms  -> %6.1f GB/s", tb / iters, bytes * iters / tb / 1e6);
    logi("[bench]   no barrier   : %8.3f ms  -> %6.1f GB/s", tn / iters, bytes * iters / tn / 1e6);
}

void Engine::bw_bench() {
    const uint64_t bytes = 1024ull << 20;
    GpuBuffer big = vk.alloc(bytes, "bwbuf", true);
    // fill with a little entropy so nothing is optimised away
    {
        uint32_t* w = (uint32_t*)big.ptr;
        for (uint64_t i = 0; i < bytes / 4; i += 4096) w[i] = (uint32_t)i;
    }
    vk.flush(big);
    GpuBuffer out = vk.alloc(1024, "bwout");
    VkPipeline pipe = vk.make_pipeline("bw_test", 32);
    if (pipe == VK_NULL_HANDLE) { logi("[bw] pipeline failed"); return; }

    VkDescriptorBufferInfo bi0{big.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi1{big.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi3{out.buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wr[3];
    for (int w = 0; w < 3; w++) {
        wr[w] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[w].dstSet = vk.ds;
        wr[w].descriptorCount = 1;
        wr[w].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[w].pBufferInfo = (w == 0) ? &bi0 : ((w == 1) ? &bi1 : &bi3);
    }
    wr[0].dstBinding = 0;
    wr[1].dstBinding = 1;
    wr[2].dstBinding = 3;
    vkUpdateDescriptorSets(vk.dev, 3, wr, 0, nullptr);

    const char* names[6] = {"uvec4 (16 B/lane)", "uint  (4 B/lane)", "uint8 (1 B/lane)",
                            "GEMV 4 rows/group", "GEMV 1 row/group", "GEMV unroll x2"};
    for (int mode = 0; mode < 6; mode++) {
        double best = 1e30;
        for (int rep = 0; rep < 3; rep++) {
            VkCommandBuffer cb = vk.begin(true);
            PC pc{};
            pc.u[0] = (uint32_t)(bytes / 16);
            pc.u[1] = (uint32_t)mode;
            // mode 3 mimics a 5120x5120 IQ2_S tensor (20 blocks/row, 96 B blocks)
            pc.u[2] = 262144u; // rows (503 MB working set)
            pc.u[3] = 5120u;   // cols
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
            vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
            uint32_t grid = 4096u;
            if (mode == 3 || mode == 5) grid = 262144u / 4u;
            if (mode == 4) grid = 262144u;
            vkCmdDispatch(cb, grid, 1, 1);
            vk.end(cb);
            double t0 = now_ms();
            vk.submit(cb);
            vk.wait();
            double t1 = now_ms();
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
            if (t1 - t0 < best) best = t1 - t0;
        }
        double rd = (mode >= 3) ? (double)262144 * (5120 / 256) * 24 * 4 : (double)bytes;
        logi("[bw] %-18s %6.2f GB read in %6.3f ms = %6.2f GB/s", names[mode], rd / 1e9, best,
             rd / 1e9 / (best / 1000.0));
    }
    vk.release(big);
    vk.release(out);
}

// LZ4-on-GPU experiment: decodes a container of independent LZ4 blocks with
// one thread per block and reports throughput (GB/s of output).
void Engine::lz4_bench(const std::string& path, const std::string& rawpath) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { logi("[lz4] cannot open %s", path.c_str()); return; }
    const size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint8_t> data(sz);
    f.read((char*)data.data(), (std::streamsize)sz);
    if (sz < 16) { logi("[lz4] container too small"); return; }
    uint32_t hdr[3];
    memcpy(hdr, data.data(), 12);
    const uint32_t nblocks = hdr[1], block_bytes = hdr[2];
    const uint64_t raw = (uint64_t)nblocks * block_bytes;
    logi("[lz4] container %.1f MB -> %.1f MB raw (%.3fx), %u blocks x %u B", sz / 1048576.0,
         raw / 1048576.0, (double)raw / (double)sz, nblocks, block_bytes);

    GpuBuffer bin = vk.alloc((uint64_t)((sz + 15) & ~(size_t)15), "lz4in");
    memcpy(bin.ptr, data.data(), sz);
    vk.flush(bin);
    GpuBuffer bout = vk.alloc(raw + 64, "lz4out", true);
    VkPipeline pipe = vk.make_pipeline("lz4_dec", 32);
    if (pipe == VK_NULL_HANDLE) { logi("[lz4] pipeline failed"); return; }

    // temporarily repoint bindings 0 and 3 of the shared set at the bench buffers
    VkDescriptorBufferInfo bi0{bin.buf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi3{bout.buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wr[2];
    for (int w = 0; w < 2; w++) {
        wr[w] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[w].dstSet = vk.ds;
        wr[w].descriptorCount = 1;
        wr[w].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[w].pBufferInfo = (w == 0) ? &bi0 : &bi3;
    }
    wr[0].dstBinding = 0;
    wr[1].dstBinding = 3;
    vkUpdateDescriptorSets(vk.dev, 2, wr, 0, nullptr);

    const uint32_t in_words = (uint32_t)(sz / 4);
    double res[2] = {0, 0};
    for (int mode = 1; mode >= 0; mode--) {
        double best = 1e30;
        for (int rep = 0; rep < 3; rep++) {
            VkCommandBuffer cb = vk.begin(true);
            PC pc{};
            pc.u[0] = nblocks;
            pc.u[1] = block_bytes;
            pc.u[2] = (uint32_t)mode;
            pc.u[3] = (uint32_t)raw;
            pc.u[4] = in_words;
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
            vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
            uint32_t groups = nblocks;
            vkCmdDispatch(cb, groups, 1, 1);
            vk.end(cb);
            double t0 = now_ms();
            vk.submit(cb);
            vk.wait();
            double t1 = now_ms();
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
            if (t1 - t0 < best) best = t1 - t0;
        }
        res[mode] = best;
        logi("[lz4] %-10s %8.1f MB out in %7.2f ms = %6.2f GB/s", mode ? "raw copy" : "lz4 decode",
             raw / 1e6, best, raw / 1e9 / (best / 1000.0));
    }
    if (res[0] > 0 && res[1] > 0)
        logi("[lz4] verdict: decode is %.2fx slower than the plain read; break-even needs a %.2fx ratio",
             res[0] / res[1], res[0] / res[1]);

    // correctness: compare the decoded output with the original file (up to 64 MB)
    if (!rawpath.empty()) {
        std::ifstream rf(rawpath, std::ios::binary);
        if (rf) {
            const size_t cmp = (size_t)std::min<uint64_t>(raw, 64ull << 20);
            std::vector<uint8_t> ref(cmp);
            rf.read((char*)ref.data(), (std::streamsize)cmp);
            vk.invalidate(bout);
            const uint8_t* got = (const uint8_t*)bout.ptr;
            size_t bad = 0, first = (size_t)-1;
            for (size_t i = 0; i < cmp; i++) {
                if (got[i] != ref[i]) {
                    if (first == (size_t)-1) first = i;
                    bad++;
                }
            }
            logi("[lz4] verify %zu MB: %zu mismatching bytes%s%s", cmp >> 20, bad,
                 first == (size_t)-1 ? "" : " (first at ", first == (size_t)-1 ? "" : "");
            if (first != (size_t)-1) logi("[lz4]   first mismatch at %zu", first);
        }
    }
}

} // namespace aul

