# C++ test executables + CTest wiring (LIN-002).
#
# Source lists mirror the existing tests/*/build_*.bat scripts. Tests that open
# a GGUF only get a CTest entry when AULTRAI_TEST_MODEL is set; quant_test
# self-skips (exit 2) when the model is unavailable.

set(AULTRAI_TEST_MODEL "" CACHE FILEPATH
    "Optional GGUF model used by chat/stream/server/loader tests")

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
        target_link_libraries(${name} PRIVATE psapi winhttp shell32)
    else()
        target_sources(${name} PRIVATE "${CMAKE_SOURCE_DIR}/src/platform_posix.cpp")
    endif()
    set_target_properties(${name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests")
    if(NOT AULTRAI_PORTABLE_TESTS)
        set_target_properties(${name} PROPERTIES EXCLUDE_FROM_ALL TRUE)
    endif()
endfunction()

# --- chat template rendering (tokenizer + GGUF + JSON/tools) ----------------
aul_add_test_target(aultrai_chat
    "${CMAKE_SOURCE_DIR}/tests/chat/chat_render_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/tokenizer.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/tools.cpp")

# --- quant codecs (no GPU needed) -------------------------------------------
aul_add_test_target(aultrai_quant
    "${CMAKE_SOURCE_DIR}/tests/quant/quant_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/model/quant.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp")

# --- deterministic decode_stream policy -------------------------------------
aul_add_test_target(aultrai_stream_policy
    "${CMAKE_SOURCE_DIR}/tests/test_stream_policy.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/tokenizer.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp")

# --- CPU microbenchmarks ----------------------------------------------------
aul_add_test_target(aultrai_micro
    "${CMAKE_SOURCE_DIR}/tests/micro/micro.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/tools.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/v1_trace.cpp"
    "${CMAKE_SOURCE_DIR}/src/model/quant.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp")

# --- server chat/SSE chunk rendering ----------------------------------------
aul_add_test_target(aultrai_server_chat
    "${CMAKE_SOURCE_DIR}/tests/server/server_chat_test.cpp"
    "${CMAKE_SOURCE_DIR}/src/tokenizer.cpp"
    "${CMAKE_SOURCE_DIR}/src/gguf.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/json.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/tools.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/chat_msg.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/oai_chunk.cpp")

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
    aul_add_test_target(aultrai_vk_tests
        "${CMAKE_SOURCE_DIR}/tests/vk/vk_main.cpp"
        "${CMAKE_SOURCE_DIR}/tests/vk/vk_harness.cpp"
        ${AULTRAI_VK_CASES}
        "${CMAKE_SOURCE_DIR}/src/vk/vk_ctx.cpp"
        "${CMAKE_SOURCE_DIR}/src/model/quant.cpp"
        "${CMAKE_SOURCE_DIR}/src/gguf.cpp")
    target_link_libraries(aultrai_vk_tests PRIVATE Vulkan::Vulkan)
    target_include_directories(aultrai_vk_tests PRIVATE
        "${CMAKE_SOURCE_DIR}/tests/vk"
        "${CMAKE_BINARY_DIR}")
    # vk_ctx.cpp includes "shaders_spv.h"; make the clean target build compile
    # the kernels and embed the header before any test object is built.
    add_dependencies(aultrai_vk_tests ${AULTRAI_SHADER_TARGET})
    if(NOT AULTRAI_PORTABLE_TESTS)
        set_target_properties(aultrai_vk_tests PROPERTIES EXCLUDE_FROM_ALL TRUE)
    endif()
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
            -P "${CMAKE_SOURCE_DIR}/cmake/CheckArtifacts.cmake")
    set_tests_properties(build_artifacts PROPERTIES LABELS portable)
endif()

if(NOT AULTRAI_PORTABLE_TESTS)
    message(STATUS
        "aultrai: test targets defined but excluded from ALL: portable test "
        "sources need the POSIX GGUF/quant backends (LIN-003/LIN-004).")
    return()
endif()

set(_aultrai_quant_cmd aultrai_quant)
if(AULTRAI_TEST_MODEL)
    list(APPEND _aultrai_quant_cmd "${AULTRAI_TEST_MODEL}")
endif()
add_test(NAME quant
    COMMAND ${_aultrai_quant_cmd})
set_tests_properties(quant PROPERTIES
    LABELS portable
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    SKIP_RETURN_CODE 2)

if(AULTRAI_TEST_MODEL)
    if(NOT EXISTS "${AULTRAI_TEST_MODEL}")
        message(WARNING "AULTRAI_TEST_MODEL does not exist: ${AULTRAI_TEST_MODEL}")
    endif()

    add_test(NAME chat
        COMMAND aultrai_chat "${AULTRAI_TEST_MODEL}"
                "${CMAKE_SOURCE_DIR}/tests/reference/inkling/chat-cases.json")
    set_tests_properties(chat PROPERTIES
        LABELS portable WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)

    add_test(NAME stream_policy
        COMMAND aultrai_stream_policy "${AULTRAI_TEST_MODEL}")
    set_tests_properties(stream_policy PROPERTIES
        LABELS portable WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)

    add_test(NAME server_chat
        COMMAND aultrai_server_chat "${AULTRAI_TEST_MODEL}"
                "${CMAKE_SOURCE_DIR}/tests/reference/inkling/chat-cases.json")
    set_tests_properties(server_chat PROPERTIES
        LABELS portable WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)

    add_test(NAME loader_check
        COMMAND aultrai_loader_check "${AULTRAI_TEST_MODEL}")
    set_tests_properties(loader_check PROPERTIES
        LABELS portable WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        SKIP_RETURN_CODE 2)
endif()

if(TARGET aultrai_vk_tests)
    add_test(NAME vk
        COMMAND aultrai_vk_tests)
    set_tests_properties(vk PROPERTIES
        LABELS gpu WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
endif()
