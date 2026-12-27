#include "common.h"
#include "gguf.h"
#include "tokenizer.h"
#include "model.h"
#include "model/autofit.h"
#include "model/dspark.h"
#include "cli_cmds.h"
#include "mmproj_info.h"
#include "server.h"
#include "platform.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <csignal>
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace aul;

// PORT-4: compute the headless plan. The probe is created and destroyed before
// the engine starts, so only one GPU consumer exists at any time.
static bool cli_autofit_plan(const std::string& path, int ctx, bool validation,
                             AutoFitResult& out) {
    AutoFitDevice dev;
    {
        VkCtx probe;
        probe.init(validation);
        dev = autofit_device_from_vk(probe);
        probe.shutdown();
    }
    out = autofit_plan(path, dev, ctx > 0 ? ctx : 16384, Engine::kPrefillMax);
    if (!out.ok()) {
        fprintf(stderr, "[autofit] plan failed: %s\n", out.error.c_str());
        return false;
    }
    logi("%s", autofit_log_line(out.plan, out.input).c_str());
    if (out.plan.placement == Placement::Refuse) {
        fprintf(stderr, "[autofit] refusing to load: %s\n", out.plan.reason.c_str());
        return false;
    }
    return true;
}

#if __has_include("build_id.h")
#include "build_id.h"
#endif
#ifndef AULTRAI_BUILD_NO
#define AULTRAI_BUILD_NO 0
#endif
#ifndef AULTRAI_BUILD_STAMP
#define AULTRAI_BUILD_STAMP "dev"
#endif
#ifndef AULTRAI_VERSION
#define AULTRAI_VERSION "dev"
#endif

int real_main(int argc, char** argv) {
    namespace fs = std::filesystem;
    std::string model_path = (fs::path("models") / "Qwen3-0.6B-Q8_0.gguf").string();
    std::string cmd, text, lz4_path, lz4_raw, ple_path, draft_path, opt_draft, mmproj_info_path,
        opt_mmproj;
    int n_predict = 64, top_k = 40, ctx = 16384, runs = 3, n_layers = 0; // ctx 0 = auto
    int prefill_chunk = 512;
    int prefill_kv_span = 131072;
    int pp_tokens = 512;
    int port = 8080;
    std::string host = "127.0.0.1";
    std::string models_dir = "models";
    std::string workspace; // --workspace: sandboxed file root for the UI/tools
    bool model_set = false, native_q4k = true;
    float temp = 0.0f, top_p = 0.9f;
    bool no_think = false, validation = false, profile = false, nobarrier = false, debug_dump = false;
    // MTP is on by default and auto-disables on files without a nextn/MTP block
    // (see Engine::Options::mtp); --no-mtp forces the plain decode path.
    bool opt_mtp = true;
    int opt_mtp_n = 1;
    bool opt_stream = getenv("AULTRAI_STREAM_WEIGHTS") != nullptr;
    bool opt_auto = getenv("AULTRAI_AUTO_MEMORY") != nullptr;
    int opt_cache_gb = 0;
    int opt_weights_ram = 100;
    bool opt_open = false;
    bool opt_defer_load = false;
    bool opt_allow_mcp = false;
    bool opt_no_mcp = false;
    bool opt_auto_fit = false;
    bool ctx_set = false; // --ctx given explicitly (the plan must not override it)
    std::string dump_x_path;
    std::string logits_bin; // --logits-bin: dump the full logits vector as f32
    std::string logits_dir; // --logits-dir: teacher-forced per-step logits
    std::vector<int32_t> logits_ids;
    int logits_prompt = -1;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) { model_path = argv[++i]; model_set = true; }
        else if (a == "--detok") { cmd = "detok"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "--info" || a == "--gguf-info") cmd = "info";
        else if (a == "--draft-info") {
            if (i + 1 >= argc) {
                fprintf(stderr, "--draft-info requires a GGUF path\n");
                cli::usage();
                return 1;
            }
            cmd = "draftinfo";
            draft_path = argv[++i];
        }
        else if (a == "--draft" && i + 1 < argc) opt_draft = argv[++i];
        else if (a == "--mmproj-info") {
            if (i + 1 >= argc) {
                fprintf(stderr, "--mmproj-info requires a GGUF path\n");
                cli::usage();
                return 1;
            }
            cmd = "mmprojinfo";
            mmproj_info_path = argv[++i];
        }
        else if (a == "--vision-bench") {
            if (i + 1 >= argc) {
                fprintf(stderr, "--vision-bench requires an mmproj GGUF path\n");
                cli::usage();
                return 1;
            }
            cmd = "visionbench";
            mmproj_info_path = argv[++i];
        }
        else if (a == "--mmproj-load-test") {
            if (i + 1 >= argc) {
                fprintf(stderr, "--mmproj-load-test requires a GGUF path\n");
                cli::usage();
                return 1;
            }
            cmd = "mmprojloadtest";
            mmproj_info_path = argv[++i];
        }
        else if (a == "--mmproj" && i + 1 < argc) opt_mmproj = argv[++i];
        else if (a == "--dump-tensors") cmd = "dump";
        else if (a == "--tokenize") { cmd = "tokenize"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "--tokenize-file") { cmd = "tokenize-file"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "--chat") { cmd = "chat"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "--chat-image") { cmd = "chatimage"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "--gen") { cmd = "gen"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "--gen-raw") { cmd = "gen-raw"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "--bench") cmd = "bench";
        else if (a == "--bench-prefill") cmd = "benchprefill";
        else if (a == "--serve") cmd = "serve";
        else if (a == "--open") opt_open = true;
        else if (a == "--no-open") opt_open = false;
        else if (a == "--defer-load" || a == "--no-auto-load") opt_defer_load = true;
        else if (a == "--allow-mcp") opt_allow_mcp = true;
        else if (a == "--no-mcp") opt_no_mcp = true;
        else if (a == "--auto-fit") opt_auto_fit = true;
        else if (a == "--list-models") cmd = "listmodels";
        else if (a == "--native-q4k") native_q4k = true;
        else if (a == "--no-native-q4k") native_q4k = false;
        else if (a == "--port" && i + 1 < argc) port = atoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--models-dir" && i + 1 < argc) models_dir = argv[++i];
        else if (a == "--workspace" && i + 1 < argc) workspace = argv[++i];
        else if (a == "--pp" && i + 1 < argc) pp_tokens = atoi(argv[++i]);
        else if (a == "--selftest") cmd = "selftest";
        else if (a == "--mtp") opt_mtp = true;
        else if (a == "--no-mtp") opt_mtp = false;
        else if (a == "--mtp-n" && i + 1 < argc) opt_mtp_n = atoi(argv[++i]);
        else if (a == "--stream-weights" || a == "--weights-on-disk") opt_stream = true;
        else if (a == "--auto-memory") opt_auto = true;
        else if ((a == "--cache-gb" || a == "--ram-budget") && i + 1 < argc) opt_cache_gb = atoi(argv[++i]);
        else if (a == "--weights-ram" && i + 1 < argc) {
            opt_weights_ram = atoi(argv[++i]);
            if (opt_weights_ram < 0) opt_weights_ram = 0;
            if (opt_weights_ram > 100) opt_weights_ram = 100;
        }
        else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
        else if (a == "--mtp-test") { cmd = "mtptest"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "--test-prefill") { cmd = "testprefill"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "--bw-bench") cmd = "bwbench";
        else if (a == "--bench-gemv") { cmd = "benchgemv"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "--dump-tensor") { cmd = "dumptensor"; if (i + 1 < argc) text = argv[++i]; }
            else if (a == "--lz4-bench") { cmd = "lz4bench"; if (i + 1 < argc) lz4_path = argv[++i]; if (i + 1 < argc && argv[i+1][0] != '-') lz4_raw = argv[++i]; }
            else if (a == "--cmp-acts") { cmd = "cmpacts"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "--logits") { cmd = "logits"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "--coopmat-bench") cmd = "coopmatbench";
        else if (a == "--coopmat-layout-test") cmd = "cmlayout";
        else if (a == "--q6k-block-test") {
            cmd = "q6kblock";
            if (i + 1 < argc) lz4_path = argv[++i];
            if (i + 1 < argc) text = argv[++i];
        }
        else if (a == "--prefill-logits") { cmd = "prefill-logits"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "--logits-raw") { cmd = "logits-raw"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "--logits-bin") { logits_bin = argv[++i]; }
        else if (a == "--logits-ids" && i + 1 < argc) {
            cmd = "logitsids";
            std::string s = argv[++i];
            size_t p = 0;
            while (p < s.size()) {
                size_t q = s.find(',', p);
                if (q == std::string::npos) q = s.size();
                if (q > p) logits_ids.push_back((int32_t)strtol(s.substr(p, q - p).c_str(), nullptr, 10));
                p = q + 1;
            }
        }
        else if (a == "--logits-prompt" && i + 1 < argc) logits_prompt = atoi(argv[++i]);
        else if (a == "--logits-dir" && i + 1 < argc) logits_dir = argv[++i];
        else if (a == "--dump-stored") { cmd = "dumpstored"; if (i + 1 < argc) text = argv[++i]; }
        else if (a == "-n" && i + 1 < argc) n_predict = atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) { ctx = atoi(argv[++i]); ctx_set = true; }
        else if (a == "--runs" && i + 1 < argc) runs = atoi(argv[++i]);
        else if (a == "--prefill-chunk" && i + 1 < argc) prefill_chunk = atoi(argv[++i]);
        else if (a == "--prefill-kv-span" && i + 1 < argc) prefill_kv_span = atoi(argv[++i]);
        else if (a == "--no-think") no_think = true;
        else if (a == "--validation") validation = true;
        else if (a == "--profile") profile = true;
        else if (a == "--debug") debug_dump = true;
        else if (a == "--nobarrier") nobarrier = true;
        else if (a == "--barrier") nobarrier = false;
        else if (a == "--layers" && i + 1 < argc) n_layers = atoi(argv[++i]);
        else if (a == "--dump-x" && i + 1 < argc) dump_x_path = argv[++i];
        else if (a == "--version" || a == "-v") {
            printf("aultrai %s (build %d, %s)\n", AULTRAI_VERSION, AULTRAI_BUILD_NO, AULTRAI_BUILD_STAMP);
            printf("vision      : mmproj (clip / qwen3vl_merger)\n");
            return 0;
        }
        else if (a == "--help" || a == "-h") { cli::usage(); return 0; }
        else { fprintf(stderr, "Unknown argument: %s\n", a.c_str()); cli::usage(); return 1; }
    }
    // No command: behave like a desktop app - serve the UI and open the browser.
    // Headless POSIX has no browser/UI, so require explicit parameters instead
    // of silently starting a server (and never load a model in that case).
    if (cmd.empty()) {
#ifndef _WIN32
        const char* display = getenv("DISPLAY");
        const char* wayland = getenv("WAYLAND_DISPLAY");
        if ((!display || !*display) && (!wayland || !*wayland)) {
            fprintf(stderr,
                    "No display available. Parameters are required:\n"
                    "  aultrai --model PATH --chat \"text\"\n"
                    "  aultrai --info --model PATH\n"
                    "  aultrai --serve --no-open [--port 8080] [--model PATH]\n");
            return 1;
        }
#endif
        cmd = "serve";
        opt_open = true;
        opt_defer_load = true; // UI first: load the model from the picker
        // One-time desktop shortcut offer before the browser/UI opens.
        plat::maybe_offer_desktop_shortcut();
    }
    if (cmd == "listmodels") { cli::print_models(stdout); return 0; }

    // --model N: 1-based order number from --list-models (ui.bat uses it).
    // A bare file name also resolves against models/ if it is not in cwd.
    if (model_set) {
        std::error_code ec;
        bool digits = !model_path.empty() &&
                      model_path.find_first_not_of("0123456789") == std::string::npos;
        if (digits) {
            if (!cli::resolve_model_index(model_path, model_path)) return 1;
        } else if (!fs::exists(model_path, ec)) {
            std::string alt = (fs::path("models") / model_path).string();
            if (fs::exists(alt, ec)) model_path = alt;
        }
    }

    try {
        if (cmd == "mmprojinfo") return mmproj_info(mmproj_info_path);
        if (cmd == "mmprojloadtest") return vision_load_test(mmproj_info_path);
        if (cmd == "visionbench") return vision_bench(mmproj_info_path, validation);
        if (cmd == "draftinfo") {
            dspark::DraftInfo di;
            std::string err;
            if (!dspark::load_draft(draft_path, di, err)) {
                fprintf(stderr, "--draft-info: %s\n", err.c_str());
                return 1;
            }
            fputs(dspark::summary(di).c_str(), stdout);
            return 0;
        }
        if (cmd == "serve") {
            if (opt_auto_fit && model_set) {
                AutoFitResult ar;
                if (!cli_autofit_plan(model_path, ctx, validation, ar)) return 1;
                if (!ctx_set) ctx = ar.plan.ctx;
                const bool stream = ar.plan.placement == Placement::Stream ||
                                    ar.plan.placement == Placement::HostImport;
                opt_stream = stream;
                opt_auto = false;
                opt_cache_gb = 0;
                opt_weights_ram = 100;
                if (ar.plan.placement == Placement::Partial)
                    logi("[autofit] partial layers (%d) are applied by the HTTP auto_fit "
                         "path; serving all layers", ar.plan.layers);
            }
            ServeOptions so;
            if (model_set) so.model = model_path;
            so.ple_path = ple_path;
            so.mmproj = opt_mmproj;
            so.draft = opt_draft; // --draft now reaches the server's engine load
            so.no_think = no_think; // --no-think remains an explicit override
            so.host = host;
            so.port = port;
            so.models_dir = models_dir;
            so.workspace = workspace;
            so.ctx = ctx;
            so.prefill_chunk = prefill_chunk;
            so.prefill_kv_span = prefill_kv_span;
            so.validation = validation;
            so.mtp = opt_mtp;
            so.mtp_n = opt_mtp_n;
            so.stream_weights = opt_stream;
            so.weight_cache_gb = opt_cache_gb;
            so.auto_memory = opt_auto || (opt_cache_gb > 0 && !opt_stream);
            so.weights_ram_pct = opt_weights_ram;
            so.open_browser = opt_open;
            so.defer_load = opt_defer_load;
            so.allow_mcp = opt_allow_mcp;
            so.deny_mcp = opt_no_mcp;
            return serve(so);
        }
        if (cmd == "coopmatbench") {
            VkCtx vk;
            vk.init(validation);
            if (!vk.coopmat) {
                printf("coopmat: not available on this device\n");
                vk.shutdown();
                return 1;
            }
            const uint32_t groups = 2048, iters = 256, reps = 5;
            GpuBuffer A = vk.alloc(16 * 16 * 2, "cmA");
            GpuBuffer B = vk.alloc(16 * 16 * 2, "cmB");
            GpuBuffer C = vk.alloc(16 * 16 * 4, "cmC");
            uint16_t* a = (uint16_t*)A.ptr;
            uint16_t* b = (uint16_t*)B.ptr;
            for (int i = 0; i < 256; i++) { a[i] = 0x3800; b[i] = 0x3800; } // fp16 0.5
            memset(C.ptr, 0, 16 * 16 * 4);
            vk.flush(A); vk.flush(B); vk.flush(C);
            std::vector<GpuBuffer*> bufs{&A, &B, &C};
            vk.bind_all(bufs);
            VkPipeline p = vk.make_pipeline("coopmat_bench", 32);
            auto run = [&]() {
                VkCommandBuffer cb = vk.begin();
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
                uint32_t pc[8] = {iters, 0, 0, 0, 0, 0, 0, 0};
                vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc);
                vkCmdDispatch(cb, groups, 1, 1);
                vk.end(cb);
                vk.submit(cb);
                vk.wait();
            };
            run(); // warmup
            double t0 = now_ms();
            for (uint32_t r = 0; r < reps; r++) run();
            double dt = (now_ms() - t0) / reps;
            double macs = (double)groups * iters * 4.0 * 16.0 * 16.0 * 16.0;
            printf("coopmat f16 %ux%ux%u: %.2f ms, %.2f TMAC/s (%.1f GFLOP/s)\n", vk.cm_m, vk.cm_n,
                   vk.cm_k, dt, macs / dt / 1e9, macs * 2.0 / dt / 1e6);
            vk.invalidate(C);
            printf("C[0]=%g (expected 2.14748e+09)\n", ((float*)C.ptr)[0]);
            // s8xu8->s32: same structure, int operands. The MoE gate/up rewrite is
            // only worth doing if this prints ~2x the f16 TMAC/s.
            GpuBuffer A2 = vk.alloc(16 * 16, "cmA8");
            GpuBuffer B2 = vk.alloc(16 * 16, "cmB8");
            GpuBuffer C2 = vk.alloc(16 * 16 * 4, "cmC32");
            memset(A2.ptr, 1, 16 * 16);
            memset(B2.ptr, 1, 16 * 16);
            memset(C2.ptr, 0, 16 * 16 * 4);
            vk.flush(A2); vk.flush(B2); vk.flush(C2);
            std::vector<GpuBuffer*> bufs2{&A2, &B2, &C2};
            vk.bind_all(bufs2);
            VkPipeline p2 = vk.make_pipeline("coopmat_bench_s8", 32);
            auto run2 = [&]() {
                VkCommandBuffer cb = vk.begin();
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p2);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
                uint32_t pc[8] = {iters, 0, 0, 0, 0, 0, 0, 0};
                vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc);
                vkCmdDispatch(cb, groups, 1, 1);
                vk.end(cb);
                vk.submit(cb);
                vk.wait();
            };
            run2(); // warmup
            double t0b = now_ms();
            for (uint32_t r = 0; r < reps; r++) run2();
            double dt2 = (now_ms() - t0b) / reps;
            printf("coopmat s8xu8 %ux%ux%u: %.2f ms, %.2f TMAC/s\n", vk.cm_m, vk.cm_n,
                   vk.cm_k, dt2, macs / dt2 / 1e9);
            vk.invalidate(C2);
            printf("C2[0]=%d (expected %d)\n", ((int*)C2.ptr)[0], 16 * 4 * (int)iters);
            // dp4a ALU ceiling: the int8 coopmat result above says the coopmat path
            // cannot go faster; dp4a is a SEPARATE pipe and the only int8 lever left.
            {
                GpuBuffer D = vk.alloc(4, "cmD");  // unused, keeps bind_all happy
                memset(D.ptr, 0, 4);
                vk.flush(D);
                std::vector<GpuBuffer*> bufs3{&D, &D, &D};
                vk.bind_all(bufs3);
                VkPipeline p3 = vk.make_pipeline("dp4a_bench", 32);
                const uint32_t dgroups = 480, diters = 4096, dreps = 5;
                auto run3 = [&]() {
                    VkCommandBuffer cb = vk.begin();
                    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p3);
                    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
                    uint32_t pc[8] = {diters, 0, 0, 0, 0, 0, 0, 0};
                    vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc);
                    vkCmdDispatch(cb, dgroups, 1, 1);
                    vk.end(cb);
                    vk.submit(cb);
                    vk.wait();
                };
                run3();
                double t0c = now_ms();
                for (uint32_t r = 0; r < dreps; r++) run3();
                double dt3 = (now_ms() - t0c) / dreps;
                double dmacs = (double)dgroups * 256.0 * diters * 32.0;  // 8 dots x 4 MACs
                printf("dp4a: %.2f ms, %.2f TMAC/s\n", dt3, dmacs / dt3 / 1e9);
            }
            vk.shutdown();
            return 0;
        }
        if (cmd == "q6kblock") {
            VkCtx vk;
            vk.init(validation);
            FILE* fi = fopen(lz4_path.c_str(), "rb");
            if (!fi) { printf("cannot open %s\n", lz4_path.c_str()); vk.shutdown(); return 1; }
            GpuBuffer in = vk.alloc(224, "q6kblock");
            uint8_t* p = (uint8_t*)in.ptr;
            memset(p, 0, 224);
            fread(p, 1, 210, fi);
            fclose(fi);
            GpuBuffer out = vk.alloc(256 * 4, "q6kout");
            memset(out.ptr, 0, 256 * 4);
            vk.flush(in); vk.flush(out);
            std::vector<GpuBuffer*> bufs{&in, &in, &in, &out};
            vk.bind_all(bufs);
            VkPipeline pl = vk.make_pipeline("q6k_dequant_block", 32);
            VkCommandBuffer cb = vk.begin();
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
            uint32_t pc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc);
            vkCmdDispatch(cb, 1, 1, 1);
            vk.end(cb);
            vk.submit(cb);
            vk.wait();
            vk.invalidate(out);
            FILE* fo = fopen(text.c_str(), "wb");
            if (fo) { fwrite(out.ptr, 4, 256, fo); fclose(fo); }
            printf("q6k block: wrote %s\n", text.c_str());
            vk.shutdown();
            return 0;
        }
        if (cmd == "cmlayout") {
            VkCtx vk;
            vk.init(validation);
            if (!vk.coopmat) { printf("coopmat not available\n"); vk.shutdown(); return 1; }
            GpuBuffer A = vk.alloc(256 * 2, "cmA");
            GpuBuffer B = vk.alloc(256 * 2, "cmB");
            GpuBuffer C = vk.alloc(256 * 4, "cmC");
            uint16_t* a = (uint16_t*)A.ptr;
            uint16_t* b = (uint16_t*)B.ptr;
            for (int i = 0; i < 256; i++) {
                int m = i / 16, k = i % 16;
                a[i] = (k == m) ? 0x3C00 : 0x0000;       // identity
                b[i] = (k == (15 - m)) ? 0x3C00 : 0x0000; // anti-identity [n][k]
            }
            memset(C.ptr, 0, 256 * 4);
            vk.flush(A); vk.flush(B); vk.flush(C);
            std::vector<GpuBuffer*> bufs{&A, &B, &A, &C};
            vk.bind_all(bufs);
            VkPipeline pl = vk.make_pipeline("coopmat_layout_test", 32);
            VkCommandBuffer cb = vk.begin();
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
            uint32_t pc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc);
            vkCmdDispatch(cb, 1, 1, 1);
            vk.end(cb);
            vk.submit(cb);
            vk.wait();
            vk.invalidate(C);
            float* c = (float*)C.ptr;
            int bad = 0;
            for (int m = 0; m < 16; m++)
                for (int n = 0; n < 16; n++) {
                    float want = (m + n == 15) ? 1.0f : 0.0f;
                    if (c[m * 16 + n] != want) bad++;
                }
            printf("coopmat layout: %s (%d/256 wrong), c[0][0]=%g c[0][15]=%g c[15][0]=%g\n",
                   bad ? "FAIL" : "OK", bad, c[0], c[15], c[15 * 16]);
            vk.shutdown();
            return bad ? 1 : 0;
        }
        if (cmd == "info" || cmd == "dump" || cmd == "tokenize" || cmd == "tokenize-file" ||
            cmd == "chat" || cmd == "chatimage") {
            GGUF g;
            g.open(model_path, false, !ple_path.empty(), true);
            Tokenizer tok;
            tok.load(g);
            if (cmd == "info") {
                auto arch = g.get<std::string>("general.architecture", "?");
                const bool inkling = arch == "inkling2_loop";
                auto gi = [&](const char* s, long long d) { return (long long)g.get<int64_t>(arch + "." + s, d); };
                auto gd = [&](const char* s, double d) { return g.get<double>(arch + "." + s, d); };
                const int nl = (int)gi("block_count", 0);
                int nh = (int)gi("attention.head_count", 0);
                // Inkling-2 stores head_count as a per-layer array (24 x 24);
                // LFM2 may store it per-layer too. Print the max, like kv below.
                if (const GGUFValue* v = g.find_kv(arch + ".attention.head_count");
                    v && v->type == GGUF_ARRAY) {
                    nh = 0;
                    for (const auto& e : v->as_a()) nh = std::max(nh, (int)e.as_i());
                }
                int hd = (int)gi("attention.key_length", 0);
                int kv = (int)gi("attention.head_count_kv", 0);
                // LFM2: head_count_kv is a per-layer array, key_length is absent
                if (const GGUFValue* v = g.find_kv(arch + ".attention.head_count_kv");
                    v && v->type == GGUF_ARRAY) {
                    kv = 0;
                    for (const auto& e : v->as_a()) kv = std::max(kv, (int)e.as_i());
                }
                if (!hd && nh) {
                    for (int i = 0; i < nl && !hd; i++) {
                        const GGUFTensor* t = g.find("blk." + std::to_string(i) + ".attn_q.weight");
                        if (t && t->ne.size() > 1) hd = (int)(t->ne[1] / (uint64_t)nh);
                    }
                }
                const int nrot = (int)gi("rope.dimension_count", hd);
                int n_attn = 0, n_ssm = 0, n_conv = 0, n_moe = 0;
                for (int i = 0; i < nl; i++) {
                    std::string p = "blk." + std::to_string(i) + ".";
                    if (g.find(p + "attn_q.weight") || g.find(p + "attn_q_a.weight")) n_attn++;
                    else if (g.find(p + "ssm_out.weight")) n_ssm++;
                    else if (g.find(p + "shortconv.in_proj.weight")) n_conv++;
                    if (g.find(p + "ffn_gate_exps.weight") || g.find(p + "ffn_gate_up_exps.weight")) n_moe++;
                }
                printf("arch        : %s%s\n", arch.c_str(),
                       engine_supports_arch(arch, tok.pre_type) ? "" : "   [not supported by the engine]");
                printf("name        : %s\n", g.get<std::string>("general.name", "?").c_str());
                printf("file        : %s (%s)\n", model_path.c_str(), cli::fmt_bytes(g.file_size).c_str());
                printf("tensors     : %zu\n", g.tensors.size());
                printf("layers      : %d (%d attention, %d ssm, %d conv, %d moe)\n", nl, n_attn, n_ssm,
                       n_conv, n_moe);
                printf("hidden      : %lld\n", gi("embedding_length", 0));
                printf("ffn         : %lld\n", gi("feed_forward_length", 0));
                long long s_in = gi("ssm.inner_size", 0);
                if (s_in) {
                    printf("ssm         : inner %lld state %lld dt_rank %lld group %lld conv %lld\n",
                           s_in, gi("ssm.state_size", 0), gi("ssm.time_step_rank", 0),
                           gi("ssm.group_count", 0), gi("ssm.conv_kernel", 0));
                }
                printf("heads       : %d / kv %d\n", nh, kv);
                printf("head_dim    : %d (rope %d)\n", hd, nrot);
                if (inkling) {
                    int n_swa = 0, n_full = 0;
                    if (const GGUFValue* v = g.find_kv(arch + ".attention.sliding_window_pattern");
                        v && v->type == GGUF_ARRAY) {
                        for (const auto& e : v->as_a()) (e.as_i() ? n_swa : n_full)++;
                    }
                    const int experts = (int)gi("expert_count", 0);
                    if (experts) printf("moe         : %d experts top-%d\n", experts, (int)gi("expert_used_count", 0));
                    if (n_swa + n_full) printf("SWA         : %d / full %d\n", n_swa, n_full);
                    const int ls = (int)gi("loop.start", 0), le = (int)gi("loop.end", 0);
                    const int lc = (int)gi("loop.count", 0);
                    if (lc) printf("loop        : %d..%d x%d\n", ls, le, lc);
                    const int rl = (int)gi("attention.relative_length", 0);
                    const int re = (int)gi("attention.relative_extent", 0);
                    if (rl || re) printf("relative    : %d / %d\n", rl, re);
                    printf("rope        : none (learned relative bias)\n");
                }
                if (const int dc = (int)gi("leading_dense_block_count", 0))
                    printf("dense lead  : %d\n", dc);
                if (const int sc = (int)gi("shortconv.l_cache", 0))
                    printf("shortconv   : l_cache %d\n", sc);
                if (arch == "deepseek41") {
                    printf("moe         : %lld experts top-%lld (shared %lld, ff %lld, scale %.2f)\n",
                           gi("expert_count", 0), gi("expert_used_count", 0),
                           gi("expert_shared_count", 0), gi("expert_feed_forward_length", 0),
                           gd("expert_weights_scale", 1.0));
                    printf("mla / csa2  : q_lora %lld | o_lora %lldx%lld | swa %lld | idx %lldx%lld top-%lld\n",
                           gi("attention.q_lora_rank", 0), gi("attention.output_group_count", 0),
                           gi("attention.output_lora_rank", 0), gi("attention.sliding_window", 0),
                           gi("attention.indexer.head_count", 0), gi("attention.indexer.key_length", 0),
                           gi("attention.indexer.top_k", 0));
                    printf("mhc / engram: %lld streams (sinkhorn %lld) | shards %zu (%s)\n",
                           gi("hyper_connection.count", 0), gi("hyper_connection.sinkhorn_iterations", 0),
                           g.shards.size(), g.streaming ? "disk-streaming, 0 B mmap" : "mapped");
                }
                printf("rope theta  : %.1f\n", gd("rope.freq_base", 10000.0));
                printf("rms eps     : %.3g\n", gd("attention.layer_norm_rms_epsilon", 1e-6));
                if (arch == "granite")
                    printf("scales      : attn %.7g emb %.4g res %.4g logit %.4g\n",
                           gd("attention.scale", 0.0), gd("embedding_scale", 1.0),
                           gd("residual_scale", 1.0), gd("logit_scale", 1.0));
                if (inkling) {
                    int padded = tok.n_vocab;
                    for (const char* nm : {"token_embd.weight", "output.weight"}) {
                        const GGUFTensor* t = g.find(nm);
                        if (t && t->ne.size() > 1) padded = std::max(padded, (int)t->ne[1]);
                    }
                    if (padded != tok.n_vocab)
                        printf("vocab       : %d (padded %d)\n", tok.n_vocab, padded);
                    else
                        printf("vocab       : %d\n", tok.n_vocab);
                } else {
                    printf("vocab       : %d\n", tok.n_vocab);
                }
                printf("eos/bos/pad : %d / %d / %d\n", tok.eos_id, tok.bos_id, tok.pad_id);
                printf("im_start/end: %d / %d\n", tok.im_start_id, tok.im_end_id);
                uint64_t total = 0;
                for (auto& t : g.tensors) total += t.nbytes;
                printf("weight bytes: %s\n", cli::fmt_bytes(total).c_str());
                std::string mp = opt_mmproj;
                if (mp.empty() && arch == "qwen4exp" && !getenv("AULTRAI_NO_AUTO_MMPROJ"))
                    mp = Vision::discover(model_path);
                if (!mp.empty())
                    printf("vision      : available (%s), 576 tokens/image\n", mp.c_str());
                else
                    printf("vision      : not available (no mmproj sidecar)\n");
            } else if (cmd == "dump") {
                for (auto& t : g.tensors) {
                    printf("%-40s type=%-6s nbytes=%-12s dims=[", t.name.c_str(), gguf_type_name(t.type),
                           cli::fmt_bytes(t.nbytes).c_str());
                    for (size_t k = 0; k < t.ne.size(); k++)
                        printf("%s%llu", k ? "," : "", (unsigned long long)t.ne[k]);
                    printf("]\n");
                }
            } else if (cmd == "tokenize" || cmd == "tokenize-file") {
                std::string payload = text;
                if (cmd == "tokenize-file") {
                    FILE* f = fopen(text.c_str(), "rb");
                    if (!f) fail("cannot open %s", text.c_str());
                    fseek(f, 0, SEEK_END);
                    long n = ftell(f);
                    fseek(f, 0, SEEK_SET);
                    payload.assign((size_t)n, '\0');
                    size_t got = fread(payload.data(), 1, (size_t)n, f);
                    payload.resize(got);
                    fclose(f);
                }
                auto ids = tok.encode(payload);
                printf("n_ids=%zu\n", ids.size());
                printf("ids:");
                for (auto id : ids) printf(" %d", id);
                printf("\n");
                for (auto id : ids) {
                    std::string s = tok.token_str(id);
                    std::string vis;
                    for (unsigned char c : s) {
                        if (c >= 32 && c < 127) vis.push_back((char)c);
                        else {
                            char b[8];
                            snprintf(b, sizeof(b), "\\x%02x", c);
                            vis += b;
                        }
                    }
                    printf("  %6d  '%s'\n", id, vis.c_str());
                }
            } else if (cmd == "chat" || cmd == "chatimage") {
                std::vector<ChatMsg> msgs;
                ChatMsg msg;
                msg.role = "user";
                msg.content = text;
                if (cmd == "chatimage") {
                    ChatPart tp;
                    tp.type = "text";
                    tp.text = text;
                    ChatPart ip;
                    ip.type = "image_url";
                    ip.image_url = "data:image/png;base64,AA==";
                    msg.parts = {tp, ip};
                }
                msgs.push_back(std::move(msg));
                std::string prompt = tok.chat_prompt(msgs, true, !no_think);
                auto ids = tok.encode(prompt);
                printf("%s", prompt.c_str());
                printf("---\n%zu chars, %zu tokens\n", prompt.size(), ids.size());
                printf("ids:");
                for (auto id : ids) printf(" %d", id);
                printf("\n");
            }
            return 0;
        }

        if (opt_auto_fit) {
            AutoFitResult ar;
            if (!cli_autofit_plan(model_path, ctx, validation, ar)) return 1;
            if (!ctx_set) ctx = ar.plan.ctx;
            n_layers = ar.plan.placement == Placement::Partial ? ar.plan.layers : 0;
            opt_stream = ar.plan.placement == Placement::Stream ||
                         ar.plan.placement == Placement::HostImport;
            opt_auto = false;
            opt_cache_gb = 0;
            opt_weights_ram = 100;
        }
        Engine engine;
        Engine::Options opt;
        opt.model = model_path;
        opt.ctx = ctx;
        opt.ple_path = ple_path;
        opt.mmproj = opt_mmproj;
        opt.validation = validation;
        opt.profile = profile;
        opt.nobarrier = nobarrier;
    opt.mtp = opt_mtp;
    opt.mtp_n = opt_mtp_n;
    opt.stream_weights = opt_stream;
    opt.weight_cache_gb = opt_cache_gb;
    opt.auto_memory = opt_auto || (opt_cache_gb > 0 && !opt_stream);
    opt.draft = opt_draft;
    opt.draft_explicit = !opt_draft.empty();
        opt.layers = n_layers;
        opt.prefill_chunk = prefill_chunk;
        opt.prefill_kv_span = prefill_kv_span;
        opt.native_q4k = native_q4k;
        // The GGUF mmap is only needed while repacking and by the CPU-reference
        // selftests. Keeping it at runtime costs the full file size in RAM, which
        // is fatal for models >= ~20 GB on a 48 GB machine.
        opt.keep_gguf = (cmd == "selftest" || cmd == "dump" || cmd == "dumptensor");
        engine.init(opt);

        // One-shot commands let the OS reclaim the Vulkan device: a clean
        // vkDeviceWaitIdle can block when another aultrai instance is running.
        auto finish = [&]() { if (cmd == "serve") engine.shutdown(); };

        if (cmd == "gen" || cmd == "gen-raw") {
            std::vector<int32_t> prompt_ids;
            if (cmd == "gen") {
                std::vector<ChatMsg> msgs{{"user", text}};
                prompt_ids = engine.tok.encode(engine.tok.chat_prompt(msgs, true, !no_think));
            } else {
                prompt_ids = engine.tok.raw_prompt_ids(text);
            }
            std::vector<int32_t> out;
            bool printed = false;
            auto cb = [&](int32_t t, bool first) {
                out.push_back(t);
                // AU_GEN_IDS: one id per line on stderr for reference parity
                // comparisons (stdout keeps the decoded text byte-identical).
                if (getenv("AU_GEN_IDS")) fprintf(stderr, "genid %d\n", t);
                // Inkling control tokens are delimiters; decode_stream hides
                // them and keeps only the payload. Other models keep the old
                // decode() path byte-for-byte.
                std::string s = engine.tok.inkling ? engine.tok.decode_stream(t)
                                                   : engine.tok.decode({t});
                fwrite(s.data(), 1, s.size(), stdout);
                if (first) {
                    fflush(stdout);
                    fprintf(stderr, "\n[ttft %.1f ms | prefill %.2f tok/s]\n",
                            engine.stats.ttft_ms,
                            engine.stats.prefill_tokens * 1000.0 / std::max(1.0, engine.stats.prefill_ms));
                }
                if (!printed) printed = true;
            };
            engine.generate(prompt_ids, n_predict, temp, top_k, top_p, 1234, cb);
            if (debug_dump) engine.dump_act();
            if (!dump_x_path.empty()) engine.dump_x(dump_x_path);
            engine.dspark_dump(); // AULTRAI_DSPARK_DUMP (no-op without a draft)
            double dtps = engine.stats.decode_tokens > 1
                              ? (engine.stats.decode_tokens - 1) * 1000.0 / engine.stats.decode_ms
                              : 0.0;
            fprintf(stderr, "\n---\nprompt=%zu gen=%d | prefill %.1f ms (%.1f tok/s) | decode %.1f ms (%.2f t/s, %.2f ms/tok) | gpu %.1f ms cpu %.1f ms\n",
                    prompt_ids.size(), engine.stats.decode_tokens, engine.stats.prefill_ms,
                    engine.stats.prefill_tokens * 1000.0 / std::max(1.0, engine.stats.prefill_ms),
                    engine.stats.decode_ms, dtps, engine.stats.decode_tokens > 1 ? engine.stats.decode_ms / (engine.stats.decode_tokens - 1) : 0.0,
                    engine.stats.gpu_ms, engine.stats.decode_ms - engine.stats.gpu_ms);
            if (engine.stats.spec_rounds) {
                double acc_rate = 100.0 * engine.stats.spec_accepted /
                                  std::max(1, engine.stats.spec_drafts);
                fprintf(stderr,
                        "[mtp] %d rounds | drafts accepted %.1f%% | %.2f tokens per spec pass\n",
                        engine.stats.spec_rounds, acc_rate,
                        1.0 + (double)engine.stats.spec_accepted /
                                  std::max(1, engine.stats.spec_rounds));
            }
            if (profile) {
                fprintf(stderr, "[cpu] per token: embed %.2f ms | flush %.2f ms | wait %.2f ms | invalidate %.2f ms | sample %.2f ms\n",
                        engine.dbg_embed / std::max(1, engine.stats.decode_tokens),
                        engine.dbg_flush / std::max(1, engine.stats.decode_tokens),
                        engine.dbg_wait / std::max(1, engine.stats.decode_tokens),
                        engine.dbg_inv / std::max(1, engine.stats.decode_tokens),
                        engine.dbg_sample / std::max(1, engine.stats.decode_tokens));
            }
            finish();
        } else if (cmd == "bench") {
            // Match the reference benchmark's context window: pad the prompt to --pp
            // (default 512) so decode is measured over the same attention length, and
            // keep generating past EOG so -n N really measures N tokens (a short answer
            // used to end the run after ~100 tokens and make the number meaningless).
            std::string user = "ahoj ako sa mas ?";
            // Pad arithmetically (a per-iteration tokenize would be O(n^2) and hang at 8K+).
            {
                const std::string chunk = " The quick brown fox jumps over the lazy dog.";
                int base = (int)engine.tok.encode(engine.tok.chat_prompt({{"user", user}}, true, true)).size();
                if (base < pp_tokens) {
                    int need_chars = (int)((double)(pp_tokens - base) * 3.6) + (int)chunk.size();
                    int reps = need_chars / (int)chunk.size() + 1;
                    user.reserve(user.size() + (size_t)reps * chunk.size());
                    for (int i = 0; i < reps; i++) user += chunk;
                }
            }
            std::vector<ChatMsg> msgs{{"user", user}};
            auto ids = engine.tok.encode(engine.tok.chat_prompt(msgs, true, true));
            printf("bench: prompt=%zu tokens, gen=%d, runs=%d, temp=%.1f\n", ids.size(), n_predict, runs, temp);
            engine.ignore_eog = true;
            for (int r = 0; r < runs; r++) {
                auto out = engine.generate(ids, n_predict, temp, top_k, top_p, 1234, nullptr);
                double pre = engine.stats.prefill_ms;
                double dec = engine.stats.decode_ms;
                double dtps = out.size() > 1 ? (out.size() - 1) * 1000.0 / dec : 0;
                printf("run %d: prefill %.2f ms (%.1f t/s) | decode %.2f ms (%.2f t/s, %.2f ms/tok) | %zu tokens\n",
                       r + 1, pre, engine.stats.prefill_tokens * 1000.0 / pre, dec, dtps,
                       out.size() > 1 ? dec / (out.size() - 1) : 0, out.size());
                fflush(stdout);
            }
            engine.ignore_eog = false;
            engine.dspark_dump(); // AULTRAI_DSPARK_DUMP (no-op without a draft)
            finish();
        } else if (cmd == "selftest") {
            engine.selftest();
            finish();
        } else if (cmd == "bwbench") {
            engine.bw_bench();
        } else if (cmd == "dumptensor") {
            size_t pos = 0;
            while (pos <= text.size()) {
                size_t c = text.find(',', pos);
                std::string one = text.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
                if (!one.empty()) engine.dump_tensor(one);
                if (c == std::string::npos) break;
                pos = c + 1;
            }
            finish();
        } else if (cmd == "dumpstored") {
            engine.dump_stored(text, 2);
            finish();
        } else if (cmd == "benchgemv") {
            engine.bench_gemv(text, std::max(1, n_predict));
            finish();
        } else if (cmd == "lz4bench") {
            engine.lz4_bench(lz4_path, lz4_raw);
            finish();
        } else if (cmd == "detok") {
            auto ids = engine.tok.encode(text);
            std::string back = engine.tok.decode(ids, false);
            printf("in : %s\n", text.c_str());
            printf("ids: %zu\n", ids.size());
            printf("out: %s\n", back.c_str());
            printf("%s\n", back == text ? "ROUNDTRIP OK" : "ROUNDTRIP MISMATCH");
            finish();
            return 0;
        } else if (cmd == "cmpacts") {            engine.debug_compare(engine.tok.encode(text).empty() ? 0 : engine.tok.encode(text)[0]);
            finish();
        } else if (cmd == "benchprefill") {
            std::vector<int32_t> base = engine.tok.encode(
                "The quick brown fox jumps over the lazy dog. Prefill throughput measurement. ");
            std::vector<int32_t> ids;
            while ((int)ids.size() < pp_tokens)
                ids.insert(ids.end(), base.begin(), base.end());
            ids.resize((size_t)pp_tokens);
            printf("prefill bench: %d tokens, chunk=%d, runs=%d\n", pp_tokens, engine.prefill_chunk(),
                   runs);
            for (int r = 0; r < runs; r++) {
                engine.reset();
                double t0 = now_ms();
                engine.prefill(ids, true);
                double dt = now_ms() - t0;
                printf("run %d: prefill %.2f ms (%.1f t/s)\n", r + 1, dt, pp_tokens * 1000.0 / dt);
                fflush(stdout);
            }
            finish();
        } else if (cmd == "testprefill") {
            return cli::cmd_testprefill(engine, text, finish);
        } else if (cmd == "mtptest") {
            return cli::cmd_mtptest(engine, text, n_predict, no_think, finish);
        } else if (cmd == "prefill-logits") {
            return cli::cmd_prefill_logits(engine, text, logits_bin, finish);
        } else if (cmd == "logitsids") {
            return cli::cmd_logits_ids(engine, logits_ids, logits_prompt, logits_dir, finish);
        } else if (cmd == "logits" || cmd == "logits-raw") {
            return cli::cmd_logits(engine, text, n_predict, no_think, logits_bin,
                                   cmd == "logits", finish);
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}

// Windows: UTF-8 argv from wmain (the console code page is not UTF-8).
#ifdef _WIN32
int wmain(int argc, wchar_t** wargv) {
    std::vector<std::string> args;
    args.reserve((size_t)argc);
    for (int i = 0; i < argc; i++) {
        int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
        std::string s((size_t)n, '\0');
        WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), n, nullptr, nullptr);
        if (!s.empty() && s.back() == '\0') s.pop_back();
        args.push_back(std::move(s));
    }
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (auto& s : args) argv.push_back(s.data());
    int rc = real_main((int)argv.size(), argv.data());
    fflush(stdout);
    fflush(stderr);
    _Exit(rc); // skip teardown; avoids a hang on vkDeviceWaitIdle in multi-instance runs
}
#else
int main(int argc, char** argv) {
    // A closed SSE client must not terminate the server with SIGPIPE.
    std::signal(SIGPIPE, SIG_IGN);
    int rc = real_main(argc, argv);
    fflush(stdout);
    fflush(stderr);
    _Exit(rc); // same rationale as Windows: skip Vulkan teardown on exit
}
#endif






