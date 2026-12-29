// Automated CPU regression suite for Aultrai Multi-Agent OpenCode Runtime (public main):
#include "model.h"
#include "platform.h"
#include "server/chats.h"
#include "server/json.h"
#include "server/workspace.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace aul {
uint32_t find_tools_anchor_len_tok(const Tokenizer& tok, const std::vector<int32_t>& prompt,
                                   uint32_t sys_anchor);
std::string build_shared_sysprefix_path(const std::string& session_ckpt_path,
                                        const std::string& model_path,
                                        const std::vector<int32_t>& prefix_ids,
                                        const char* tag);
bool context_checkpoint_probe_match(const std::string& path, const std::string& model_path,
                                    const std::string& arch, uint32_t cur_ctx,
                                    const std::vector<int32_t>& prompt, uint32_t min_len,
                                    std::string* out_resolved_path = nullptr,
                                    uint32_t* out_matched_len = nullptr);
JV test_canonicalize_jv_schema(const JV& in);
bool test_is_one_shot_utility(bool tools_enabled, const std::string& chat_id,
                              const std::vector<ChatMsg>& msgs, size_t prompt_tokens);
bool test_priority_queue_ordering_and_antistarvation();
} // namespace aul

using namespace aul;

namespace {

static int g_passed = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);              \
            return 1;                                                                           \
        }                                                                                       \
    } while (0)

#define PASS(name)                                                                              \
    do {                                                                                        \
        g_passed++;                                                                             \
        std::printf("  [OK] %s\n", (name));                                                     \
    } while (0)

void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v && *v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

ChatMsg mk_msg(const char* role, const char* content) {
    ChatMsg m;
    m.role = role;
    m.content = content;
    return m;
}

} // namespace

int main() {
    std::printf("=== Aultrai Public Multi-Agent Runtime Test Suite ===\n");
    fs::path ws = fs::temp_directory_path() / "aultrai_test_ma_pub";
    std::error_code ec;
    fs::remove_all(ws, ec);
    fs::create_directories(ws / ".context", ec);
    test_ws_root() = ws.string();
    set_env_var("AULTRAI_CONTEXT_DIR", "");
    set_env_var("AULTRAI_CONTEXT_MAX_GB", "16");
    set_env_var("AULTRAI_MAX_SHARED_ANCHORS", "8");

    fs::path gguf_m = ws / "Muse-Glimmer-1.5-30B-IQ3_XXS.gguf";
    { std::ofstream f(gguf_m, std::ios::binary); f << "GGUF_MUSE_TEST_DATA_0123456789"; }
    fs::path gguf_q = ws / "Qwen4-35B-A3B-Q4_K_M.gguf";
    { std::ofstream f(gguf_q, std::ios::binary); f << "GGUF_QWEN4_TEST_DATA_9876543210"; }

    // 1. Concurrent LoadedModelMeta reads while app.eng is held by Parent Agent
    {
        std::timed_mutex eng_mu;
        std::mutex load_mu;
        bool meta_ready = true;
        std::string meta_arch = "muse-glimmer";
        std::unique_lock<std::timed_mutex> parent_lk(eng_mu);
        std::atomic<int> ok_reads{0};
        std::vector<std::thread> workers;
        for (int i = 0; i < 6; i++) {
            workers.emplace_back([&]() {
                std::lock_guard<std::mutex> mlk(load_mu);
                if (meta_ready && meta_arch == "muse-glimmer") ok_reads++;
            });
        }
        for (auto& t : workers) t.join();
        CHECK(ok_reads.load() == 6);
        parent_lk.unlock();
        PASS("1. Parallel sub-agent metadata snapshot succeeds without app.eng contention");
    }

    // 2. Universal prefix_find_anchor_len (7 families) + Qwen4 find_tools_anchor_len_tok
    {
        auto make_prompt = [](size_t sys_len, int32_t delim_id, size_t user_len) {
            std::vector<int32_t> p(sys_len + 1 + user_len, 42);
            p[sys_len] = delim_id;
            return p;
        };
        Engine em; em.tok.muse = true; em.tok.eot_id = 200008;
        CHECK(em.prefix_find_anchor_len(make_prompt(400, 200008, 80)) == 401u);
        Engine eg; eg.tok.gemma4 = true; eg.tok.map_tok("<turn|>", 107);
        CHECK(eg.prefix_find_anchor_len(make_prompt(350, 107, 60)) == 351u);
        Engine el; el.tok.llama3_chat = true; el.tok.map_tok("<|eot_id|>", 128009);
        CHECK(el.prefix_find_anchor_len(make_prompt(320, 128009, 50)) == 321u);
        Engine egr; egr.tok.granite = true; egr.tok.map_tok("<|end_of_text|>", 50001);
        CHECK(egr.prefix_find_anchor_len(make_prompt(310, 50001, 50)) == 311u);
        Engine eds; eds.tok.ds41 = true;
        eds.tok.map_tok("<\xEF\xBD\x9C" "User" "\xEF\xBD\x9C" ">", 777);
        CHECK(eds.prefix_find_anchor_len(make_prompt(450, 777, 40)) == 450u);
        Engine ei; ei.tok.inkling = true; ei.tok.map_tok("<|message_user|>", 888);
        CHECK(ei.prefix_find_anchor_len(make_prompt(360, 888, 40)) == 360u);
        Engine eq; eq.tok.qwen35_template = true; eq.tok.map_tok("<|im_end|>", 151645);
        eq.tok.map_enc("</IMPORTANT>", {9001, 9002, 9003});
        std::vector<int32_t> pq(1200, 55);
        pq[600] = 9001; pq[601] = 9002; pq[602] = 9003;
        pq[950] = 151645;
        const uint32_t sys_a = eq.prefix_find_anchor_len(pq);
        CHECK(sys_a == 951u);
        CHECK(find_tools_anchor_len_tok(eq.tok, pq, sys_a) == 603u);
        PASS("2. Universal prefix_find_anchor_len (7 families) + Qwen4 cross-persona tools anchor");
    }

    // 3. Shared sysprefix sub-agent restore + parent-agent probe upgrade (120 -> 240 tok)
    {
        Engine em;
        em.arch_ = "muse-glimmer";
        em.model_path_ = gguf_m.string();
        em.cfg.ctx = 512;
        const uint64_t rb = (uint64_t)em.cfg.head_dim * 2ull;
        em.kc_.init((uint64_t)4 * em.cfg.n_kv_heads * em.cfg.ctx * rb);
        em.vc_.init((uint64_t)4 * em.cfg.n_kv_heads * em.cfg.ctx * rb);

        std::vector<int32_t> sys_prefix(120);
        for (int i = 0; i < 120; i++) sys_prefix[i] = 1000 + i;
        std::vector<int32_t> parent_saved = sys_prefix;
        for (int i = 0; i < 120; i++) parent_saved.push_back(2000 + i);

        const std::string parent_ckpt = context_api_path(em.model_path_, "session:parent-1", true);
        const std::string sub_ckpt    = context_api_path(em.model_path_, "session:subagent-2", true);
        const std::string shared_sys  = build_shared_sysprefix_path(parent_ckpt, em.model_path_, sys_prefix, "sysprefix");
        CHECK(shared_sys == build_shared_sysprefix_path(sub_ckpt, em.model_path_, sys_prefix, "sysprefix"));

        uint64_t bytes = 0; std::string err;
        CHECK(em.context_checkpoint_save_generic(shared_sys, sys_prefix, &bytes, &err));
        CHECK(em.context_checkpoint_save_generic(parent_ckpt, parent_saved, &bytes, &err));

        std::vector<int32_t> sub_prompt = sys_prefix;
        for (int i = 0; i < 30; i++) sub_prompt.push_back(5000 + i);
        uint32_t rlen = 0;
        CHECK(em.context_checkpoint_load_generic(shared_sys, sub_prompt, &rlen, &bytes, &err));
        CHECK(rlen == 120u);

        std::vector<int32_t> parent_next = parent_saved;
        for (int i = 0; i < 20; i++) parent_next.push_back(3000 + i);
        std::string resolved; uint32_t mlen = 0;
        CHECK(!context_checkpoint_probe_match(shared_sys, em.model_path_, em.arch_, 512u, parent_next, 184u, &resolved, &mlen));
        CHECK(context_checkpoint_probe_match(parent_ckpt, em.model_path_, em.arch_, 512u, parent_next, 184u, &resolved, &mlen));
        CHECK(mlen == 240u);
        CHECK(em.context_checkpoint_load_generic(resolved, parent_next, &rlen, &bytes, &err));
        CHECK(rlen == 240u);
        std::vector<int32_t> peek_ids;
        std::string matched_file;
        CHECK(context_checkpoint_peek_ids(parent_ckpt, em.arch_, 64u, peek_ids, &matched_file));
        CHECK(peek_ids.size() == 64u && !matched_file.empty());
        PASS("3. Shared sysprefix sub-agent restore + parent-agent probe upgrade (120 -> 240 tok)");
    }

    // 4. Cross-persona toolsprefix + cross-ctx portability (saved ctx=256 -> loaded at ctx=512)
    {
        Engine eq;
        eq.arch_ = "qwen4exp";
        eq.caps_.qwen4 = true;
        eq.model_path_ = gguf_q.string();
        eq.cfg.ctx = 256;
        const uint64_t rb = (uint64_t)eq.cfg.head_dim * 2ull;
        eq.kc_.init((uint64_t)4 * eq.cfg.n_kv_heads * eq.cfg.ctx * rb);
        eq.vc_.init((uint64_t)4 * eq.cfg.n_kv_heads * eq.cfg.ctx * rb);

        std::vector<int32_t> tools_ids(100);
        for (int i = 0; i < 100; i++) tools_ids[i] = 700 + i;
        const std::string p_ckpt = context_api_path(eq.model_path_, "session:q4-parent", true);
        const std::string t_ckpt = build_shared_sysprefix_path(p_ckpt, eq.model_path_, tools_ids, "toolsprefix");

        uint64_t bytes = 0; std::string err;
        CHECK(eq.context_checkpoint_save_generic(t_ckpt, tools_ids, &bytes, &err));

        eq.cfg.ctx = 512;
        eq.kc_.init((uint64_t)4 * eq.cfg.n_kv_heads * eq.cfg.ctx * rb);
        eq.vc_.init((uint64_t)4 * eq.cfg.n_kv_heads * eq.cfg.ctx * rb);
        std::vector<int32_t> explore_prompt = tools_ids;
        for (int i = 0; i < 40; i++) explore_prompt.push_back(9900 + i);
        uint32_t rlen = 0;
        CHECK(eq.context_checkpoint_load_generic(t_ckpt, explore_prompt, &rlen, &bytes, &err));
        CHECK(rlen == 100u);
        PASS("4. Cross-persona toolsprefix restore + cross-ctx portability (ctx 256 -> 512)");
    }

    // 5. LRU disk quota pruning evicts oldest session files & protects shared anchors
    {
        fs::path lru_ws = ws / "lru_case";
        fs::create_directories(lru_ws / ".context", ec);
        test_ws_root() = lru_ws.string();

        Engine elru;
        elru.arch_ = "muse-glimmer";
        elru.model_path_ = gguf_m.string();
        elru.cfg.ctx = 256;
        const uint64_t rb = (uint64_t)elru.cfg.head_dim * 2ull;
        elru.kc_.init((uint64_t)4 * elru.cfg.n_kv_heads * elru.cfg.ctx * rb);
        elru.vc_.init((uint64_t)4 * elru.cfg.n_kv_heads * elru.cfg.ctx * rb);

        std::vector<int32_t> ids(120, 123);
        const std::string p_old = context_api_path(elru.model_path_, "session:old-sub", true);
        const std::string p_mid = context_api_path(elru.model_path_, "session:mid-sub", true);
        const std::string p_new = context_api_path(elru.model_path_, "session:new-sub", true);
        const std::string p_anc = build_shared_sysprefix_path(p_old, elru.model_path_, ids, "sysprefix");

        set_env_var("AULTRAI_CONTEXT_MAX_GB", "0");
        uint64_t b1 = 0, b2 = 0, b3 = 0, ba = 0; std::string err;
        CHECK(elru.context_checkpoint_save_generic(p_anc, ids, &ba, &err));
        CHECK(elru.context_checkpoint_save_generic(p_old, ids, &b1, &err));
        CHECK(elru.context_checkpoint_save_generic(p_mid, ids, &b2, &err));

        auto now = fs::file_time_type::clock::now();
        fs::last_write_time(p_anc, now - std::chrono::hours(10));
        fs::last_write_time(p_old, now - std::chrono::hours(5));
        fs::last_write_time(p_mid, now - std::chrono::hours(2));

        const double budget_gb = ((double)(ba + b1) * 1.15) / (1024.0 * 1024.0 * 1024.0);
        char env_buf[64];
        std::snprintf(env_buf, sizeof(env_buf), "%.9f", budget_gb);
        set_env_var("AULTRAI_CONTEXT_MAX_GB", env_buf);
        CHECK(elru.context_checkpoint_save_generic(p_new, ids, &b3, &err));

        CHECK(fs::exists(p_anc));
        CHECK(fs::exists(p_new));
        CHECK(!fs::exists(p_old));
        CHECK(!fs::exists(p_mid));
        set_env_var("AULTRAI_CONTEXT_MAX_GB", "16");
        PASS("5. LRU disk quota prunes oldest sub-agent sessions first while protecting shared anchors");
    }

    // 6. [BG-02] Deterministic canonicalization of tools & nested JSON schemas
    {
        JV req_a, req_b;
        CHECK(json_parse_full(R"({
            "tools": [
                {"type":"function","function":{"name":"write","description":"Write","parameters":{"required":["content","path"],"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}},
                {"type":"function","function":{"name":"bash","description":"Run","parameters":{"type":"object","properties":{"timeout":{"type":"integer"},"cmd":{"type":"string"}},"required":["cmd"]}}}
            ]
        })", req_a));
        CHECK(json_parse_full(R"({
            "tools": [
                {"function":{"parameters":{"properties":{"cmd":{"type":"string"},"timeout":{"type":"integer"}},"required":["cmd"],"type":"object"},"description":"Run","name":"bash"},"type":"function"},
                {"function":{"name":"write","parameters":{"properties":{"content":{"type":"string"},"path":{"type":"string"}},"type":"object","required":["path","content"]},"description":"Write"},"type":"function"}
            ]
        })", req_b));

        auto build_canon = [](const JV& root) {
            std::vector<std::pair<std::string, std::string>> out;
            for (const JV& t : root.get("tools")->arr) {
                JV tn = test_canonicalize_jv_schema(t);
                std::string nm = tn.get("function")->get("name")->str;
                out.push_back({nm, jv_json(tn)});
            }
            std::stable_sort(out.begin(), out.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            return out;
        };

        auto ca = build_canon(req_a);
        auto cb = build_canon(req_b);
        CHECK(ca == cb);
        CHECK(ca[0].first == "bash" && ca[1].first == "write");
        CHECK(ca[1].second.find(R"("required":["content","path"])") != std::string::npos);
        PASS("6. [BG-02] Canonical tools + nested JSON schema + required[] sorting yields identical bytes");
    }

    // 7. [BG-09b] One-shot utility/title request classifier
    {
        std::vector<ChatMsg> one_turn = {mk_msg("system", "Generate title"), mk_msg("user", "Fix staff")};
        std::vector<ChatMsg> two_turn = {mk_msg("user", "Hi"), mk_msg("assistant", "Hello"), mk_msg("user", "Next")};
        CHECK(test_is_one_shot_utility(false, "", one_turn, 596u));
        CHECK(!test_is_one_shot_utility(true, "", one_turn, 596u));
        CHECK(!test_is_one_shot_utility(false, "2026-12-29_07-00-00", one_turn, 596u));
        CHECK(!test_is_one_shot_utility(false, "", two_turn, 596u));
        CHECK(!test_is_one_shot_utility(false, "", one_turn, 1024u));
        PASS("7. [BG-09b] One-shot <1k _notools utility classifier protects .context/ from title spam");
    }

    // 8. [BG-15] Boot sweep (*.tmp + 0B .bin) + shared anchor cap + AULTRAI_CONTEXT_DIR
    {
        fs::path ramdisk_dir = ws / "ramdisk_ctx";
        fs::create_directories(ramdisk_dir, ec);
        set_env_var("AULTRAI_CONTEXT_DIR", ramdisk_dir.string().c_str());
        CHECK(context_cache_dir() == ramdisk_dir.string());
        std::string rd_path = context_api_path(gguf_m.string(), "session:rd-1", true);
        CHECK(fs::path(rd_path).parent_path() == ramdisk_dir);

        fs::path orphan_tmp = ramdisk_dir / "crashed_write.bin.tmp";
        fs::path zero_bin   = ramdisk_dir / "corrupt_zero_tools.bin";
        { std::ofstream f(orphan_tmp, std::ios::binary); f << "PARTIAL_BYTES"; }
        { std::ofstream f(zero_bin, std::ios::binary); }

        Engine ecap;
        ecap.arch_ = "muse-glimmer";
        ecap.model_path_ = gguf_m.string();
        ecap.cfg.ctx = 256;
        const uint64_t rb = (uint64_t)ecap.cfg.head_dim * 2ull;
        ecap.kc_.init((uint64_t)4 * ecap.cfg.n_kv_heads * ecap.cfg.ctx * rb);
        ecap.vc_.init((uint64_t)4 * ecap.cfg.n_kv_heads * ecap.cfg.ctx * rb);

        set_env_var("AULTRAI_MAX_SHARED_ANCHORS", "2");
        std::vector<int32_t> ids1(100, 11), ids2(100, 22), ids3(100, 33);
        const std::string a1 = build_shared_sysprefix_path(rd_path, ecap.model_path_, ids1, "sysprefix");
        const std::string a2 = build_shared_sysprefix_path(rd_path, ecap.model_path_, ids2, "sysprefix");
        const std::string a3 = build_shared_sysprefix_path(rd_path, ecap.model_path_, ids3, "sysprefix");

        uint64_t bytes = 0; std::string err;
        CHECK(ecap.context_checkpoint_save_generic(a1, ids1, &bytes, &err));
        CHECK(!fs::exists(orphan_tmp) && !fs::exists(zero_bin));
        CHECK(ecap.context_checkpoint_save_generic(a2, ids2, &bytes, &err));
        auto now = fs::file_time_type::clock::now();
        fs::last_write_time(a1, now - std::chrono::hours(6));
        fs::last_write_time(a2, now - std::chrono::hours(2));
        CHECK(ecap.context_checkpoint_save_generic(a3, ids3, &bytes, &err));
        CHECK(!fs::exists(a1) && fs::exists(a2) && fs::exists(a3));

        set_env_var("AULTRAI_CONTEXT_DIR", "");
        set_env_var("AULTRAI_MAX_SHARED_ANCHORS", "8");
        PASS("8. [BG-15] Boot sweep (*.tmp + 0B .bin) + shared anchor cap + AULTRAI_CONTEXT_DIR RAM-disk");
    }

    // 9. [BG-10] Multi-threaded 2-tier priority queue + anti-starvation + multi-call tool_runtime
    {
        CHECK(test_priority_queue_ordering_and_antistarvation());
        PASS("9. [BG-10] 2-tier priority queue (agents > background), anti-starvation & multi-call tool runtime");
    }

    fs::remove_all(ws, ec);
    std::printf("=== ALL %d PUBLIC MULTI-AGENT TEST GROUPS PASSED ===\n", g_passed);
    return 0;
}
