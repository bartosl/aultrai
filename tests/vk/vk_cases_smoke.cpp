// Self-registration smoke case (INK-051). This file is picked up by the
// build_vk.bat glob and registers itself; vk_main.cpp does not list it.
#include "vk_harness.h"
#include <cstring>

namespace aul {
namespace {

bool c_smoke_registration(H& h) {
    bool found = false;
    for (const Case& c : registered_cases()) {
        if (std::strcmp(c.name, "smoke_registration") == 0) {
            found = true;
            break;
        }
    }
    h.report("smoke_registration", found, 1.0, 0.0);
    return found;
}

}  // namespace

VK_REGISTER_CASE("smoke_registration", c_smoke_registration);

}  // namespace aul
