# Web UI bundling (LIN-002).
#
# Keeps the current include contract: server.cpp includes
# "server/webui_html.h", so build_webui.py writes the header into the source
# tree. The target is intentionally phony: a tracked header can look newer
# than web/ on a fresh checkout, so always regenerate (the script is fast and
# deterministic) and let the compiler pick up real content changes.

set(AULTRAI_WEBUI_TARGET "aultrai_webui")
set(AULTRAI_WEBUI_HEADER "${CMAKE_SOURCE_DIR}/src/server/webui_html.h")

find_package(Python3 COMPONENTS Interpreter REQUIRED)

file(GLOB AULTRAI_WEBUI_INPUTS CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/web/*")

if(AULTRAI_WEBUI_INPUTS)
    add_custom_target(${AULTRAI_WEBUI_TARGET} ALL
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/build_webui.py"
        DEPENDS ${AULTRAI_WEBUI_INPUTS}
                "${CMAKE_SOURCE_DIR}/tools/build_webui.py"
        COMMENT "bundle web/ -> src/server/webui_html.h"
        VERBATIM)
else()
    add_custom_target(${AULTRAI_WEBUI_TARGET}
        COMMENT "web/ not found: keeping existing src/server/webui_html.h")
endif()
