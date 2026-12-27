# C++ test executables + CTest wiring (LIN-002).
#
# Source lists mirror the existing tests/*/build_*.bat scripts. Tests that open
# a GGUF only get a CTest entry when AULTRAI_TEST_MODEL is set; quant_test
# self-skips (exit 2) when the model is unavailable.

set(AULTRAI_TEST_MODEL "" CACHE FILEPATH
    "Optional GGUF model used by chat/stream/server/loader tests")
set(AULTRAI_TEST_MINICPM5 "" CACHE FILEPATH
    "Optional MiniCPM5-15B-A2.5B Q4_K_M GGUF for the pre-tokenizer parity test")
set(AULTRAI_TEST_GRANITE "" CACHE FILEPATH
    "Optional Granite 4.x GGUF for the pre-tokenizer parity test")
set(AULTRAI_TEST_MUSE "" CACHE FILEPATH
    "Optional Muse Glimmer GGUF for the llama4 pre-tokenizer parity test")
set(AULTRAI_TEST_LLAMA_BPE "" CACHE FILEPATH
    "Optional DeepSeek-R1-Distill-Llama GGUF for the llama-bpe tokenizer test")
set(AULTRAI_TEST_LFM2 "" CACHE FILEPATH
    "Optional LFM2/LFM2.5 GGUF for the raw-prompt BOS tokenizer test")
set(AULTRAI_TEST_DSPARK "" CACHE FILEPATH
    "Optional MiniCPM5 DSpark draft GGUF for the draft loader test")

set(AULTRAI_TEST_INCLUDES
    "${CMAKE_SOURCE_DIR}/src"
    "${CMAKE_SOURCE_DIR}/third_party"
    "${CMAKE_BINARY_DIR}")

function(aul_add_test_target name)
    add_executable(${name} ${ARGN})
    target_include_directories(${name} PRIVATE ${AULTRAI_TEST_INCLUDES})
    if(Vulkan_INCLUDE_DIR)
        target_include_directories(${name} PRIVATE ${Vulkan_INCLUDE_DIR})
    endif()
    target_link_libraries(${name} PRIVATE Threads::Threads)
    if(WIN32)
        # LIN-003: gguf.cpp now uses the platform layer; link the Windows
        # backend (WinHTTP/ShellExecute/psapi) into every test target.
        target_sources(${name} PRIVATE "${CMAKE_SOURCE_DIR}/src/platform_win.cpp")
        target_link_libraries(${name} PRIVATE windowscodecs psapi winhttp shell32 user32 comdlg32 ole32 uuid pdh dxgi advapi32 gdi32)
    else()
        target_sources(${name} PRIVATE "${CMAKE_SOURCE_DIR}/src/platform_posix.cpp")
    endif()
    set_target_properties(${name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests")
endfunction()

# --- platform layer contract (no GGUF/GPU) ---------------------------------
aul_add_test_target(aultrai_platform_test
    "${CMAKE_SOURCE_DIR}/tests/platform/test_platform.cpp")

# --- GGUF reader (synthetic fixtures; optional real model via argv[1]) ------
aul_add_test_target(aultrai_gguf
    "${CMAKE_SOURCE_DIR}/tests/gguf/test_gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp")

# --- DSpark draft loader (read-only; optional real draft + target) ----------
aul_add_test_target(aultrai_dspark
    "${CMAKE_SOURCE_DIR}/tests/gguf/test_dspark_load.cpp"
    "${CMAKE_SOURCE_DIR}/src/model/dspark_load.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp")

# --- chat template rendering (tokenizer + GGUF + JSON/tools) ----------------
aul_add_test_target(aultrai_chat
    "${CMAKE_SOURCE_DIR}/tests/chat/chat_render_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/tokenizer.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/tools.cpp")

# --- MiniCPM5 pre-tokenizer parity (needs a MiniCPM5 GGUF) ------------------
aul_add_test_target(aultrai_minicpm5_tok
    "${CMAKE_SOURCE_DIR}/tests/chat/minicpm5_tokenizer_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/tokenizer.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp")

# --- Granite pre-tokenizer / chat-template parity (needs a Granite GGUF) ----
aul_add_test_target(aultrai_granite_tok
    "${CMAKE_SOURCE_DIR}/tests/chat/granite_tokenizer_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/tokenizer.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp")

# --- Muse Glimmer llama4 pre-tokenizer / EOT parity (needs a Muse GGUF) -----
aul_add_test_target(aultrai_muse_tok
    "${CMAKE_SOURCE_DIR}/tests/chat/muse_tokenizer_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/tokenizer.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp")

# --- llama-bpe tokenizer / DeepSeek chat template (needs the DeepSeek GGUF) -
aul_add_test_target(aultrai_llama_bpe_tok
    "${CMAKE_SOURCE_DIR}/tests/chat/llama_bpe_tokenizer_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/tokenizer.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp")

# --- Hy-MT3 hunyuan-dense pre-tokenizer / hy_v3 chat (needs the Hy-MT3 GGUF) --
aul_add_test_target(aultrai_hy3_tok
    "${CMAKE_SOURCE_DIR}/tests/chat/hy_v3_tokenizer_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/tokenizer.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp")
# --- Qwen2 (R1 distill) tokenizer / DeepSeek chat template (needs the GGUF) --
aul_add_test_target(aultrai_qwen2_tok
    "${CMAKE_SOURCE_DIR}/tests/chat/qwen2_tokenizer_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/tokenizer.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp")

# --- LFM2 family raw-prompt BOS (needs an LFM2/LFM2.5 GGUF) ------------------
aul_add_test_target(aultrai_lfm2_tok
    "${CMAKE_SOURCE_DIR}/tests/chat/lfm2_tokenizer_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/tokenizer.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp")

# --- quant codecs (no GPU needed) -------------------------------------------
aul_add_test_target(aultrai_quant
    "${CMAKE_SOURCE_DIR}/tests/quant/quant_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/model/quant.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp")
if(NOT WIN32)
    # The existing quant test uses _putenv_s; provide the POSIX equivalent
    # without forking the test source (tests/platform/posix_env_compat.h).
    target_compile_options(aultrai_quant PRIVATE
        -include "${CMAKE_SOURCE_DIR}/tests/platform/posix_env_compat.h")
endif()

# --- deterministic decode_stream policy -------------------------------------
aul_add_test_target(aultrai_stream_policy
    "${CMAKE_SOURCE_DIR}/tests/test_stream_policy.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/tokenizer.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp")

# --- CPU microbenchmarks (Win32 timing/psapi; not part of the Linux gate) ---
if(WIN32)
    aul_add_test_target(aultrai_micro
        "${CMAKE_SOURCE_DIR}/tests/micro/micro.cpp"
        "${CMAKE_SOURCE_DIR}/src/server/json.cpp"
        "${CMAKE_SOURCE_DIR}/src/server/tools.cpp"
        "${CMAKE_SOURCE_DIR}/src/server/v1_trace.cpp"
        "${CMAKE_SOURCE_DIR}/src/model/quant.cpp"
        "${CMAKE_SOURCE_DIR}/src/gguf.cpp")
endif()

# --- server chat/SSE chunk rendering ----------------------------------------
aul_add_test_target(aultrai_server_chat
    "${CMAKE_SOURCE_DIR}/tests/server/server_chat_test.cpp"
    "${CMAKE_SOURCE_DIR}/tests/server/sampling_defaults_test.cpp"
    "${CMAKE_SOURCE_DIR}/tests/server/prefix_reuse_test.cpp"
    "${CMAKE_SOURCE_DIR}/tests/server/ctx_budget_test.cpp"
    "${CMAKE_SOURCE_DIR}/tests/server/sched_test.cpp"
    "${CMAKE_SOURCE_DIR}/tests/server/reason_budget_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/tokenizer.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/model/sampling_defaults.cpp"
    "${CMAKE_SOURCE_DIR}/src/model/fit_plan.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/tools.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/chat_msg.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/oai_chunk.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/prefix_reuse.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/schedule.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/schedule_cron.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/profile.cpp")

# --- workspace/profile extensions (no engine, no GPU) -----------------------
aul_add_test_target(aultrai_ext
    "${CMAKE_SOURCE_DIR}/tests/server/ext_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/profile.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/workspace.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/chats.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/ws_static.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp")

# --- MCP stdio client + fixture server (no engine, no GPU) ------------------
aul_add_test_target(aultrai_mcp_fixture
    "${CMAKE_SOURCE_DIR}/tests/server/mcp_fixture.cpp")

aul_add_test_target(aultrai_mcp
    "${CMAKE_SOURCE_DIR}/tests/server/mcp_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/mcp.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/mcp_proc.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/profile.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp")
add_dependencies(aultrai_mcp aultrai_mcp_fixture)

# --- Inkling loader/manifest check (no weights) -----------------------------
aul_add_test_target(aultrai_loader_check
    "${CMAKE_SOURCE_DIR}/tests/inkling/loader_check.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/tokenizer.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp")

# --- Vulkan kernel microtests ----------------------------------------------
if(AULTRAI_ENABLE_VULKAN)
    file(GLOB AULTRAI_VK_CASES CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/tests/vk/vk_cases_*.cpp")
    # PREFILL-ATTN-16: name the new case explicitly so a stale glob/configure in
    # an existing build tree cannot silently leave it out of the target.
    if(NOT "${CMAKE_SOURCE_DIR}/tests/vk/vk_cases_attn16.cpp" IN_LIST AULTRAI_VK_CASES)
        list(APPEND AULTRAI_VK_CASES
            "${CMAKE_SOURCE_DIR}/tests/vk/vk_cases_attn16.cpp")
    endif()
    # PREFILL-INT8-1 Step 2: same guard for the BM128 fused-Q8 case.
    if(NOT "${CMAKE_SOURCE_DIR}/tests/vk/vk_cases_prefill_q8w_bm128.cpp" IN_LIST AULTRAI_VK_CASES)
        list(APPEND AULTRAI_VK_CASES
            "${CMAKE_SOURCE_DIR}/tests/vk/vk_cases_prefill_q8w_bm128.cpp")
    endif()
    # MoE all-groups and tile cases: same guard on Linux and Windows so a stale
    # configure cannot silently drop them.
    foreach(_case vk_cases_moe_allg vk_cases_moe_tile)
        if(NOT "${CMAKE_SOURCE_DIR}/tests/vk/${_case}.cpp" IN_LIST AULTRAI_VK_CASES)
            list(APPEND AULTRAI_VK_CASES
                "${CMAKE_SOURCE_DIR}/tests/vk/${_case}.cpp")
        endif()
    endforeach()
    aul_add_test_target(aultrai_vk_tests
        "${CMAKE_SOURCE_DIR}/tests/vk/vk_main.cpp"
        "${CMAKE_SOURCE_DIR}/tests/vk/vk_harness.cpp"
        ${AULTRAI_VK_CASES}
        "${CMAKE_SOURCE_DIR}/src/vk/vk_ctx.cpp"
        "${CMAKE_SOURCE_DIR}/src/model/quant.cpp"
        "${CMAKE_SOURCE_DIR}/src/model/autotune.cpp"
        "${CMAKE_SOURCE_DIR}/src/gguf.cpp")
    target_link_libraries(aultrai_vk_tests PRIVATE Vulkan::Vulkan)
    if(NOT WIN32)
        # tests/vk/cpu_gemv_q4k.h uses AVX2/FMA intrinsics; GCC/Clang need the
        # target flags (MSVC emits them from the intrinsics themselves).
        target_compile_options(aultrai_vk_tests PRIVATE -mavx2 -mfma)
    endif()
    target_include_directories(aultrai_vk_tests PRIVATE
        "${CMAKE_SOURCE_DIR}/tests/vk"
        "${CMAKE_BINARY_DIR}")
    # vk_ctx.cpp includes "shaders_spv.h"; make the clean target build compile
    # the kernels and embed the header before any test object is built.
    add_dependencies(aultrai_vk_tests ${AULTRAI_SHADER_TARGET})
endif()

# ---------------------------------------------------------------------------
# CTest registration
# ---------------------------------------------------------------------------

# Build-system integration check: proves glslc -> embed_spv.py and
# build_webui.py produced the headers the runtime includes. This is the one
# portable test that does not depend on the unported Win32 GGUF/quant layer.
if(AULTRAI_ENABLE_VULKAN)
    add_test(NAME build_artifacts
        COMMAND "${CMAKE_COMMAND}"
            -DAULTRAI_SPV_HEADER=${AULTRAI_SPV_HEADER}
            -DAULTRAI_WEBUI_HEADER=${AULTRAI_WEBUI_HEADER}
            -DAULTRAI_BUILD_ID_HEADER=${CMAKE_BINARY_DIR}/build_id.h
            -P "${CMAKE_SOURCE_DIR}/cmake/CheckArtifacts.cmake")
    set_tests_properties(build_artifacts PROPERTIES LABELS portable)
endif()

# All test sources are platform-neutral now (LIN-003/004); AULTRAI_PORTABLE_TESTS
# is legacy state from the pre-port tree and no longer excludes targets.
if(NOT AULTRAI_PORTABLE_TESTS)
    message(STATUS
        "aultrai: AULTRAI_PORTABLE_TESTS=OFF ignored; test sources are portable.")
endif()

# --- portable (no model) ----------------------------------------------------
add_test(NAME platform COMMAND aultrai_platform_test)
set_tests_properties(platform PROPERTIES
    LABELS portable WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

set(_aultrai_gguf_cmd aultrai_gguf)
set(_aultrai_gguf_labels portable)
if(AULTRAI_TEST_MODEL)
    list(APPEND _aultrai_gguf_cmd "${AULTRAI_TEST_MODEL}")
    list(APPEND _aultrai_gguf_labels model slow)
endif()
add_test(NAME gguf COMMAND ${_aultrai_gguf_cmd})
set_tests_properties(gguf PROPERTIES
    LABELS "${_aultrai_gguf_labels}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    SKIP_RETURN_CODE 2)

# --- DSpark draft loader ----------------------------------------------------
set(_aultrai_dspark_cmd aultrai_dspark)
set(_aultrai_dspark_labels portable)
if(AULTRAI_TEST_DSPARK)
    list(APPEND _aultrai_dspark_cmd "${AULTRAI_TEST_DSPARK}")
    if(AULTRAI_TEST_MODEL)
        list(APPEND _aultrai_dspark_cmd "${AULTRAI_TEST_MODEL}")
    endif()
    list(APPEND _aultrai_dspark_labels model)
endif()
add_test(NAME dspark_load COMMAND ${_aultrai_dspark_cmd})
set_tests_properties(dspark_load PROPERTIES
    LABELS "${_aultrai_dspark_labels}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    SKIP_RETURN_CODE 2)

set(_aultrai_quant_cmd aultrai_quant)
if(AULTRAI_TEST_MODEL)
    list(APPEND _aultrai_quant_cmd "${AULTRAI_TEST_MODEL}")
endif()
add_test(NAME quant COMMAND ${_aultrai_quant_cmd})
set_tests_properties(quant PROPERTIES
    LABELS portable
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    SKIP_RETURN_CODE 2)

# --- workspace/profile extensions ------------------------------------------
add_test(NAME ext COMMAND aultrai_ext)
set_tests_properties(ext PROPERTIES
    LABELS portable
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

# --- MCP stdio client against the fixture server ---------------------------
add_test(NAME mcp COMMAND aultrai_mcp)
set_tests_properties(mcp PROPERTIES
    LABELS portable
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    ENVIRONMENT "AULTRAI_MCP_FIXTURE=$<TARGET_FILE:aultrai_mcp_fixture>")

# --- model-gated (AULTRAI_TEST_MODEL) --------------------------------------
if(AULTRAI_TEST_MODEL)
    if(NOT EXISTS "${AULTRAI_TEST_MODEL}")
        message(WARNING "AULTRAI_TEST_MODEL does not exist: ${AULTRAI_TEST_MODEL}")
    endif()

    add_test(NAME chat
        COMMAND aultrai_chat "${AULTRAI_TEST_MODEL}"
                "${CMAKE_SOURCE_DIR}/tests/reference/inkling/chat-cases.json")
    set_tests_properties(chat PROPERTIES
        LABELS "portable;model" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)

    add_test(NAME stream_policy
        COMMAND aultrai_stream_policy "${AULTRAI_TEST_MODEL}")
    set_tests_properties(stream_policy PROPERTIES
        LABELS "portable;model" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)

    add_test(NAME server_chat
        COMMAND aultrai_server_chat "${AULTRAI_TEST_MODEL}"
                "${CMAKE_SOURCE_DIR}/tests/reference/inkling/chat-cases.json")
    set_tests_properties(server_chat PROPERTIES
        LABELS "portable;model" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)

    add_test(NAME loader_check
        COMMAND aultrai_loader_check "${AULTRAI_TEST_MODEL}")
    set_tests_properties(loader_check PROPERTIES
        LABELS "portable;model" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)
endif()

# --- MiniCPM5 tokenizer (own cache var: the test model is a specific file) --
if(AULTRAI_TEST_MINICPM5)
    add_test(NAME minicpm5_tokenizer
        COMMAND aultrai_minicpm5_tok "${AULTRAI_TEST_MINICPM5}")
    set_tests_properties(minicpm5_tokenizer PROPERTIES
        LABELS "portable;model" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)

    # Batched prefill vs token-by-token decode. The engine prints one line per
    # comparison; any MISMATCH fails the test (the exit code alone does not).
    add_test(NAME minicpm5_prefill
        COMMAND aultrai --test-prefill
                "<|im_start|>user Please explain in detail why the sky appears blue during the day and why it turns red at sunset, including Rayleigh scattering, why the atmosphere is thicker at the horizon, and why the ocean appears blue as well. <|im_end|> <|im_start|>assistant"
                --model "${AULTRAI_TEST_MINICPM5}" --ctx 4096)
    set_tests_properties(minicpm5_prefill PROPERTIES
        LABELS "gpu;model;slow" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        FAIL_REGULAR_EXPRESSION "MISMATCH" TIMEOUT 900)
endif()

# --- Granite tokenizer (own cache var: the test model is a specific file) ---
if(AULTRAI_TEST_GRANITE)
    add_test(NAME granite_tokenizer
        COMMAND aultrai_granite_tok "${AULTRAI_TEST_GRANITE}")
    set_tests_properties(granite_tokenizer PROPERTIES
        LABELS "portable;model" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)
endif()

# --- Muse Glimmer tokenizer (own cache var: the test model is a specific file)
if(AULTRAI_TEST_MUSE)
    add_test(NAME muse_tokenizer
        COMMAND aultrai_muse_tok "${AULTRAI_TEST_MUSE}")
    set_tests_properties(muse_tokenizer PROPERTIES
        LABELS "portable;model" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)
endif()

# --- llama-bpe tokenizer (own cache var: the test model is a specific file) -
if(AULTRAI_TEST_LLAMA_BPE)
    add_test(NAME llama_bpe_tokenizer
        COMMAND aultrai_llama_bpe_tok "${AULTRAI_TEST_LLAMA_BPE}")
    set_tests_properties(llama_bpe_tokenizer PROPERTIES
        LABELS "portable;model" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)
endif()

# --- Qwen2 (R1 distill) tokenizer -------------------------------------------
if(AULTRAI_TEST_QWEN2_R1)
    add_test(NAME qwen2_tokenizer
        COMMAND aultrai_qwen2_tok "${AULTRAI_TEST_QWEN2_R1}")
    set_tests_properties(qwen2_tokenizer PROPERTIES
        LABELS "portable;model" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)
endif()

# --- LFM2 family raw-prompt BOS ---------------------------------------------
if(AULTRAI_TEST_LFM2)
    add_test(NAME lfm2_tokenizer
        COMMAND aultrai_lfm2_tok "${AULTRAI_TEST_LFM2}")
    set_tests_properties(lfm2_tokenizer PROPERTIES
        LABELS "portable;model" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)
endif()

# --- GPU (skip unsupported setups: vk_main returns 2 on setup failure) ------
if(TARGET aultrai_vk_tests)
    if(WIN32)
        add_test(NAME vk COMMAND aultrai_vk_tests)
    else()
        add_test(NAME vk
            COMMAND bash "${CMAKE_SOURCE_DIR}/tests/linux/run_vk.sh"
                    "$<TARGET_FILE:aultrai_vk_tests>")
    endif()
    set_tests_properties(vk PROPERTIES
        LABELS "gpu;slow"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2
        TIMEOUT 900)
endif()

# --- Hy-MT3 hunyuan-dense tokenizer / hy_v3 chat ----------------------------
if(AULTRAI_TEST_HY3)
    add_test(NAME hy3_tokenizer
        COMMAND aultrai_hy3_tok "${AULTRAI_TEST_HY3}")
    set_tests_properties(hy3_tokenizer PROPERTIES
        LABELS "portable;model" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)
endif()
