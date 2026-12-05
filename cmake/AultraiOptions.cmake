# Aultrai build options (LIN-002).
#
# Keep defaults compatible with build.bat: Vulkan on, tests on, WinHTTP on
# Windows, llama.cpp benchmark on Windows only.

option(AULTRAI_ENABLE_VULKAN "Build Vulkan compute support" ON)
option(AULTRAI_BUILD_TESTS "Build the C++ test executables" ON)
option(AULTRAI_BENCH_LLAMA "Enable the llama.cpp ggml benchmark path" ${WIN32})

# auto | winhttp | curl
set(AULTRAI_HTTP_BACKEND "auto" CACHE STRING "Outbound HTTP backend (auto, winhttp, curl)")
set_property(CACHE AULTRAI_HTTP_BACKEND PROPERTY STRINGS auto winhttp curl)

if(AULTRAI_HTTP_BACKEND STREQUAL "auto")
    if(WIN32)
        set(AULTRAI_HTTP_BACKEND "winhttp")
    else()
        set(AULTRAI_HTTP_BACKEND "curl")
    endif()
endif()

if(NOT AULTRAI_HTTP_BACKEND MATCHES "^(winhttp|curl)$")
    message(FATAL_ERROR
        "AULTRAI_HTTP_BACKEND must be auto, winhttp or curl (got '${AULTRAI_HTTP_BACKEND}')")
endif()

# The engine runtime (gguf/weights/server/main) is still Win32-only until
# LIN-003..LIN-006. Keep the targets defined on every platform but exclude the
# unported ones from the default build on non-Windows, so Linux can configure
# and build portable targets today. Override with -DAULTRAI_BUILD_RUNTIME=ON
# once the port lands.
if(WIN32)
    set(_aultrai_runtime_default ON)
else()
    set(_aultrai_runtime_default OFF)
endif()
option(AULTRAI_BUILD_RUNTIME
    "Build aultrai_core/aultrai (non-Windows runtime is LIN-003..LIN-006)"
    ${_aultrai_runtime_default})

# Tests that need the Win32 GGUF/quant backends are also optional on Linux
# until the port lands. This is derived on every configure (not cached) so it
# flips automatically once gguf.cpp/quant.cpp stop including windows.h; use
# -DAULTRAI_FORCE_PORTABLE_TESTS=ON|OFF only to override.
if(WIN32)
    set(_aultrai_portable_tests_default ON)
else()
    file(READ "${CMAKE_CURRENT_LIST_DIR}/../src/gguf.cpp" _aultrai_gguf_src LIMIT 4096)
    file(READ "${CMAKE_CURRENT_LIST_DIR}/../src/model/quant.cpp" _aultrai_quant_src LIMIT 4096)
    if(_aultrai_gguf_src MATCHES "windows\\.h" OR _aultrai_quant_src MATCHES "windows\\.h")
        set(_aultrai_portable_tests_default OFF)
    else()
        set(_aultrai_portable_tests_default ON)
    endif()
endif()

if(DEFINED AULTRAI_FORCE_PORTABLE_TESTS)
    set(AULTRAI_PORTABLE_TESTS "${AULTRAI_FORCE_PORTABLE_TESTS}")
else()
    set(AULTRAI_PORTABLE_TESTS "${_aultrai_portable_tests_default}")
endif()
# Drop the old sticky option from existing build directories.
unset(AULTRAI_PORTABLE_TESTS CACHE)
