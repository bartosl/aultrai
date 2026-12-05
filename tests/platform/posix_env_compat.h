// Test-only POSIX shim for MSVC CRT helpers used by existing test sources.
// Wired with -include for Linux/Clang test targets (LIN-007); not runtime code.
#pragma once

#if !defined(_WIN32)
#include <cstdlib>

// quant_test.cpp calls _putenv_s("AULTRAI_NO_DLL_DEQUANT", "1").
static inline int _putenv_s(const char* name, const char* value) {
    if (!name) return -1;
    if (!value || !*value) return ::unsetenv(name);
    return ::setenv(name, value, 1);
}
#endif
