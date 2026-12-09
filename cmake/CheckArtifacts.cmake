# Verify the generated build artifacts that LIN-002 owns. This test is
# portable: it only reads files produced by glslc/embed_spv.py/build_webui.py.
#
# Invoked by CTest as:
#   cmake -DAULTRAI_SPV_HEADER=... -DAULTRAI_WEBUI_HEADER=...
#         -DAULTRAI_BUILD_ID_HEADER=... -P CheckArtifacts.cmake

if(NOT DEFINED AULTRAI_BUILD_ID_HEADER OR NOT EXISTS "${AULTRAI_BUILD_ID_HEADER}")
    message(FATAL_ERROR "missing generated build id header: '${AULTRAI_BUILD_ID_HEADER}'")
endif()

file(READ "${AULTRAI_BUILD_ID_HEADER}" _build_id LIMIT 4096)
if(NOT _build_id MATCHES "AULTRAI_BUILD_NO [0-9]+")
    message(FATAL_ERROR "build id header has no numeric AULTRAI_BUILD_NO")
endif()
if(NOT _build_id MATCHES "AULTRAI_VERSION \"[^\"]+\"")
    message(FATAL_ERROR "build id header has no AULTRAI_VERSION")
endif()

if(NOT DEFINED AULTRAI_SPV_HEADER OR NOT EXISTS "${AULTRAI_SPV_HEADER}")
    message(FATAL_ERROR "missing generated shader header: '${AULTRAI_SPV_HEADER}'")
endif()

file(READ "${AULTRAI_SPV_HEADER}" _spv LIMIT 65536)
if(NOT _spv MATCHES "struct SpvBlob")
    message(FATAL_ERROR "shader header does not look like embed_spv.py output")
endif()
file(READ "${AULTRAI_SPV_HEADER}" _spv_all OFFSET 0)
string(REGEX MATCH "kSpvBlobCount = ([0-9]+)" _match "${_spv_all}")
if(NOT _match)
    message(FATAL_ERROR "shader header has no kSpvBlobCount")
endif()
set(_count "${CMAKE_MATCH_1}")
if(_count LESS 1)
    message(FATAL_ERROR "shader header has no embedded SPIR-V blobs")
endif()

if(NOT DEFINED AULTRAI_WEBUI_HEADER OR NOT EXISTS "${AULTRAI_WEBUI_HEADER}")
    message(FATAL_ERROR "missing generated web UI header: '${AULTRAI_WEBUI_HEADER}'")
endif()

file(READ "${AULTRAI_WEBUI_HEADER}" _webui LIMIT 4096)
if(NOT _webui MATCHES "const char\\* kIndexHtml")
    message(FATAL_ERROR "web UI header does not define aul::kIndexHtml")
endif()

message(STATUS "build artifacts OK: ${_count} SPIR-V blobs + web UI header + build id")
