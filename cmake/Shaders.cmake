# SPIR-V compilation and embedding (LIN-002).
#
# Every src/vk/kernels/*.comp is compiled with glslc --target-env=vulkan1.3 -O
# into ${CMAKE_BINARY_DIR}/spv and embedded by tools/embed_spv.py into
# ${CMAKE_BINARY_DIR}/shaders_spv.h. The header is included by vk_ctx.cpp as
# "shaders_spv.h", matching build.bat.

set(AULTRAI_SHADER_TARGET "aultrai_shaders")
set(AULTRAI_SPV_DIR "${CMAKE_BINARY_DIR}/spv")
set(AULTRAI_SPV_HEADER "${CMAKE_BINARY_DIR}/shaders_spv.h")

file(GLOB AULTRAI_SHADER_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/src/vk/kernels/*.comp")

if(NOT AULTRAI_ENABLE_VULKAN)
    add_custom_target(${AULTRAI_SHADER_TARGET}
        COMMENT "AULTRAI_ENABLE_VULKAN=OFF: skipping shader generation")
    return()
endif()

# Prefer $VULKAN_SDK (Linux: bin, Windows: Bin), then PATH. On Linux only look
# for the native binary: a Windows glslc.exe from an inherited WSL PATH cannot
# execute, and CMake treats an empty normal variable as "already found".
if(DEFINED ENV{VULKAN_SDK})
    if(WIN32)
        find_program(_aultrai_glslc
            NAMES glslc.exe glslc
            HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
            NO_DEFAULT_PATH)
    else()
        find_program(_aultrai_glslc
            NAMES glslc
            HINTS "$ENV{VULKAN_SDK}/bin"
            NO_DEFAULT_PATH)
    endif()
endif()
if(NOT _aultrai_glslc)
    if(WIN32)
        find_program(_aultrai_glslc NAMES glslc.exe glslc)
    else()
        find_program(_aultrai_glslc NAMES glslc)
    endif()
endif()

if(NOT _aultrai_glslc)
    message(FATAL_ERROR
        "glslc not found. Install the Vulkan SDK (set VULKAN_SDK) or configure "
        "with -DAULTRAI_ENABLE_VULKAN=OFF.")
endif()

message(STATUS "aultrai: glslc = ${_aultrai_glslc}")

set(_aultrai_spv_files "")
foreach(_src IN LISTS AULTRAI_SHADER_SOURCES)
    get_filename_component(_name "${_src}" NAME_WE)
    set(_spv "${AULTRAI_SPV_DIR}/${_name}.spv")
    add_custom_command(
        OUTPUT "${_spv}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${AULTRAI_SPV_DIR}"
        COMMAND "${_aultrai_glslc}"
                --target-env=vulkan1.3 -O "${_src}" -o "${_spv}"
        DEPENDS "${_src}"
        COMMENT "glslc ${_name}.comp"
        VERBATIM)
    list(APPEND _aultrai_spv_files "${_spv}")
endforeach()

find_package(Python3 COMPONENTS Interpreter REQUIRED)

add_custom_command(
    OUTPUT "${AULTRAI_SPV_HEADER}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/embed_spv.py"
            "${AULTRAI_SPV_DIR}" "${AULTRAI_SPV_HEADER}"
    DEPENDS ${_aultrai_spv_files}
            "${CMAKE_SOURCE_DIR}/tools/embed_spv.py"
    COMMENT "embed SPIR-V -> shaders_spv.h"
    VERBATIM)

add_custom_target(${AULTRAI_SHADER_TARGET} ALL
    DEPENDS "${AULTRAI_SPV_HEADER}")

# If the kernel glob is empty (trimmed checkout), still leave a usable target.
if(NOT AULTRAI_SHADER_SOURCES)
    message(WARNING "aultrai: no src/vk/kernels/*.comp found; shader header skipped")
endif()
