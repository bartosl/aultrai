# Web UI bundling (LIN-002).
#
# Keeps the current include contract: server.cpp includes
# "server/webui_html.h", so build_webui.py writes the header into the source
# tree. Moving the generated header to build/gen is a later cleanup.

set(AULTRAI_WEBUI_TARGET "aultrai_webui")
set(AULTRAI_WEBUI_HEADER "${CMAKE_SOURCE_DIR}/src/server/webui_html.h")

find_package(Python3 COMPONENTS Interpreter REQUIRED)

file(GLOB AULTRAI_WEBUI_INPUTS CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/web/*")

if(AULTRAI_WEBUI_INPUTS)
    add_custom_command(
        OUTPUT "${AULTRAI_WEBUI_HEADER}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tools/build_webui.py"
        DEPENDS ${AULTRAI_WEBUI_INPUTS}
                "${CMAKE_SOURCE_DIR}/tools/build_webui.py"
        COMMENT "bundle web/ -> src/server/webui_html.h"
        VERBATIM)

    add_custom_target(${AULTRAI_WEBUI_TARGET} ALL
        DEPENDS "${AULTRAI_WEBUI_HEADER}")
else()
    add_custom_target(${AULTRAI_WEBUI_TARGET}
        COMMENT "web/ not found: keeping existing src/server/webui_html.h")
endif()
