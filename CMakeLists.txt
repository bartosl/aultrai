cmake_minimum_required(VERSION 3.25)

project(aultrai VERSION 2.2.1 LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(AultraiOptions)
include(Shaders)
include(WebUi)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# build_id.h: version/build/commit stamp. build.bat generates it for the MSVC
# manual build; CMake generates an identical header here for every platform so
# Linux and the CMake presets share the same source of truth. No network.
# ---------------------------------------------------------------------------
execute_process(COMMAND git rev-list --count HEAD
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    OUTPUT_VARIABLE _aultrai_build_no
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _aultrai_git_no_rc
    ERROR_QUIET)
if(NOT _aultrai_git_no_rc EQUAL 0 OR NOT _aultrai_build_no MATCHES "^[0-9]+$")
    set(_aultrai_build_no 0)
endif()
execute_process(COMMAND git describe --tags --match "v*" --always --dirty
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    OUTPUT_VARIABLE _aultrai_version
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _aultrai_git_ver_rc
    ERROR_QUIET)
if(NOT _aultrai_git_ver_rc EQUAL 0 OR _aultrai_version STREQUAL "")
    set(_aultrai_version "dev")
endif()
string(TIMESTAMP _aultrai_build_stamp "%Y-%m-%d %H:%M:%S")
set(AULTRAI_BUILD_NO "${_aultrai_build_no}")
set(AULTRAI_BUILD_STAMP "${_aultrai_build_stamp}")
set(AULTRAI_VERSION "${_aultrai_version}")
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/cmake/BuildId.h.in"
    "${CMAKE_BINARY_DIR}/build_id.h" @ONLY)
message(STATUS "aultrai: build ${AULTRAI_BUILD_NO} - ${AULTRAI_BUILD_STAMP} - ${AULTRAI_VERSION}")

# ---------------------------------------------------------------------------
# Compiler/link flags (design 3.2). No -march=native: the hot path is the GPU.
# ---------------------------------------------------------------------------
if(MSVC)
    # PKG-004: one self-contained aultrai.exe. Static MSVC CRT (/MT); no
    # msvcp140.dll/vcruntime140.dll at runtime. GCC/Clang are unaffected.
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    add_compile_options(/utf-8 /EHsc /W3 /MP)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    add_compile_options(
        $<$<CONFIG:Release>:/O2>
        $<$<CONFIG:Release>:/Ob3>
        $<$<CONFIG:Release>:/Oi>
        $<$<CONFIG:Release>:/Ot>)
    add_link_options($<$<CONFIG:Release>:/LTCG>)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
else()
    add_compile_options(-Wall -Wextra -Wno-unused-parameter)
    add_compile_options(-pthread)
    add_link_options(-pthread)
    add_compile_options(
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:Release>:-DNDEBUG>
        $<$<CONFIG:Release>:-flto>
        $<$<CONFIG:Release>:-ffile-prefix-map=${CMAKE_SOURCE_DIR}=.>)
    add_link_options($<$<CONFIG:Release>:-flto>)
endif()

# Tests are registered once, after all targets are defined (see the end).

# ---------------------------------------------------------------------------
# Vulkan
# ---------------------------------------------------------------------------
# Several model/core TUs include Vulkan headers even when the Vulkan backend is
# disabled, so locate an SDK/headers in both modes. Only ON links the loader and
# compiles shaders.
if(WIN32)
    find_package(Vulkan QUIET)
    if(NOT Vulkan_FOUND)
        # FindVulkan can miss a registry-less SDK install. Prefer $VULKAN_SDK,
        # then the highest C:/VulkanSDK/* directory.
        set(_aultrai_vulkan_sdk "")
        if(DEFINED ENV{VULKAN_SDK} AND EXISTS "$ENV{VULKAN_SDK}/Include/vulkan/vulkan.h")
            set(_aultrai_vulkan_sdk "$ENV{VULKAN_SDK}")
        else()
            file(GLOB _aultrai_vulkan_candidates LIST_DIRECTORIES true
                "C:/VulkanSDK/*")
            list(SORT _aultrai_vulkan_candidates COMPARE NATURAL ORDER DESCENDING)
            foreach(_cand IN LISTS _aultrai_vulkan_candidates)
                if(EXISTS "${_cand}/Include/vulkan/vulkan.h")
                    set(_aultrai_vulkan_sdk "${_cand}")
                    break()
                endif()
            endforeach()
        endif()
        if(_aultrai_vulkan_sdk)
            set(Vulkan_INCLUDE_DIR "${_aultrai_vulkan_sdk}/Include")
            set(Vulkan_FOUND TRUE)
            if(AULTRAI_ENABLE_VULKAN)
                add_library(Vulkan::Vulkan UNKNOWN IMPORTED)
                set_target_properties(Vulkan::Vulkan PROPERTIES
                    IMPORTED_LOCATION "${_aultrai_vulkan_sdk}/Lib/vulkan-1.lib"
                    INTERFACE_INCLUDE_DIRECTORIES "${_aultrai_vulkan_sdk}/Include")
            endif()
            message(STATUS "aultrai: Vulkan SDK = ${_aultrai_vulkan_sdk}")
        endif()
    endif()
else()
    find_package(Vulkan QUIET)
endif()

if(AULTRAI_ENABLE_VULKAN)
    if(NOT Vulkan_FOUND)
        message(FATAL_ERROR
            "Vulkan not found. Install the Vulkan SDK (set VULKAN_SDK) or "
            "configure with -DAULTRAI_ENABLE_VULKAN=OFF.")
    endif()
    message(STATUS "aultrai: Vulkan headers = ${Vulkan_INCLUDE_DIR}")
else()
    message(STATUS "aultrai: Vulkan disabled (AULTRAI_ENABLE_VULKAN=OFF)")
endif()

# ---------------------------------------------------------------------------
# Outbound HTTP backend (used by server/web.cpp once LIN-005 lands)
# ---------------------------------------------------------------------------
set(AULTRAI_HTTP_LIBS "")
if(AULTRAI_HTTP_BACKEND STREQUAL "winhttp")
    if(NOT WIN32)
        message(FATAL_ERROR "AULTRAI_HTTP_BACKEND=winhttp is Windows-only")
    endif()
    list(APPEND AULTRAI_HTTP_LIBS winhttp ws2_32)
    add_compile_definitions(AULTRAI_HTTP_BACKEND_WINHTTP=1)
else()
    find_package(CURL REQUIRED)
    list(APPEND AULTRAI_HTTP_LIBS CURL::libcurl)
    add_compile_definitions(AULTRAI_HTTP_BACKEND_CURL=1)
endif()

# ---------------------------------------------------------------------------
# Sources: mirrors build.bat globs so new files need no CMake edit.
# ---------------------------------------------------------------------------
file(GLOB AULTRAI_CORE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/src/*.cpp"
    "${CMAKE_SOURCE_DIR}/src/model/*.cpp"
    "${CMAKE_SOURCE_DIR}/src/server/*.cpp"
    "${CMAKE_SOURCE_DIR}/src/vk/*.cpp")

list(FILTER AULTRAI_CORE_SOURCES EXCLUDE REGEX "/src/main\\.cpp$")
if(NOT AULTRAI_ENABLE_VULKAN)
    # No shader header is generated and the Vulkan loader is not linked.
    list(FILTER AULTRAI_CORE_SOURCES EXCLUDE REGEX "/src/vk/")
endif()

set(AULTRAI_INCLUDE_DIRS
    "${CMAKE_SOURCE_DIR}/src"
    "${CMAKE_SOURCE_DIR}/third_party"
    "${CMAKE_BINARY_DIR}")
if(Vulkan_INCLUDE_DIR)
    list(APPEND AULTRAI_INCLUDE_DIRS "${Vulkan_INCLUDE_DIR}")
endif()

# ---------------------------------------------------------------------------
# aultrai_core (static) + aultrai (executable)
# ---------------------------------------------------------------------------
add_library(aultrai_core STATIC ${AULTRAI_CORE_SOURCES})
target_include_directories(aultrai_core PUBLIC ${AULTRAI_INCLUDE_DIRS})
target_link_libraries(aultrai_core PUBLIC Threads::Threads)
add_dependencies(aultrai_core ${AULTRAI_SHADER_TARGET} ${AULTRAI_WEBUI_TARGET})

if(AULTRAI_ENABLE_VULKAN)
    target_link_libraries(aultrai_core PUBLIC Vulkan::Vulkan)
endif()

if(AULTRAI_HTTP_BACKEND STREQUAL "winhttp")
    target_link_libraries(aultrai_core PUBLIC ${AULTRAI_HTTP_LIBS} windowscodecs mfplat mfreadwrite mfuuid psapi shell32 user32 comdlg32 ole32 uuid pdh dxgi advapi32 gdi32)
else()
    target_link_libraries(aultrai_core PUBLIC ${AULTRAI_HTTP_LIBS} ${CMAKE_DL_LIBS})
endif()

if(WIN32)
    target_link_libraries(aultrai_core PUBLIC windowscodecs mfplat mfreadwrite mfuuid psapi shell32 user32 comdlg32 ole32 uuid pdh dxgi advapi32 gdi32)
endif()

add_executable(aultrai "${CMAKE_SOURCE_DIR}/src/main.cpp")
target_link_libraries(aultrai PRIVATE aultrai_core)

source_group(TREE "${CMAKE_SOURCE_DIR}/src" FILES ${AULTRAI_CORE_SOURCES})

if(NOT AULTRAI_BUILD_RUNTIME OR NOT AULTRAI_ENABLE_VULKAN)
    set_target_properties(aultrai_core aultrai PROPERTIES EXCLUDE_FROM_ALL TRUE)
    if(NOT AULTRAI_ENABLE_VULKAN)
        message(STATUS
            "aultrai: runtime excluded from ALL with AULTRAI_ENABLE_VULKAN=OFF "
            "(aultrai_core can still be requested explicitly; it contains no "
            "Vulkan sources and needs no shaders_spv.h).")
    else()
        message(STATUS
            "aultrai: runtime targets excluded from ALL (non-Windows; LIN-003..006 "
            "must port gguf/weights/server/main). Use -DAULTRAI_BUILD_RUNTIME=ON "
            "to try the full build.")
    endif()
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(AULTRAI_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
