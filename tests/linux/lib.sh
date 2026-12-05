#!/usr/bin/env bash
# Shared parsers/gates for LIN-009 smoke + device matrix.
# Sourced by smoke.sh, device_matrix.sh and self_test.sh.

# Print a Vulkaninfo summary field, robust to aligned output:
#   "\tdriverName        = radv"
vulkan_field() {
    local summary="$1" key="$2"
    awk -v key="$key" '
        $1 == key && $2 == "=" {
            sub(/^[^=]*=[[:space:]]*/, "");
            print;
            exit
        }' <<<"$summary"
}

vulkan_has_radv() {
    grep -Eiq 'driverName[[:space:]]*=[[:space:]]*radv|driverID[[:space:]]*=[[:space:]]*DRIVER_ID_MESA_RADV' <<<"$1"
}

vulkan_is_software() {
    grep -Eiq 'llvmpipe|lavapipe|swiftshader|software rasterizer' <<<"$1"
}

vulkan_has_coopmat() {
    # Full `vulkaninfo` output lists device extensions; --summary does not.
    command -v vulkaninfo >/dev/null 2>&1 || return 1
    vulkaninfo 2>/dev/null | grep -q 'VK_KHR_cooperative_matrix'
}

# First AMD RADV ICD on stock Ubuntu/Xubuntu. lavapipe is installed alongside
# mesa-vulkan-drivers, so smoke.sh pins this file when both are visible.
pick_radv_icd() {
    local f
    for f in \
        /usr/share/vulkan/icd.d/*radeon*icd*.json \
        /usr/share/vulkan/icd.d/*radv*.json \
        /etc/vulkan/icd.d/*radeon*icd*.json \
        /etc/vulkan/icd.d/*radv*.json \
        /usr/share/vulkan/icd.d/*amd*icd*.json \
        /etc/vulkan/icd.d/*amd*icd*.json; do
        [[ -f "$f" ]] && { printf '%s\n' "$f"; return 0; }
    done
    return 1
}

# All rel= values from a --test-prefill log (comma-separated for reports).
prefill_rel_values() {
    grep -oE 'rel[[:space:]]*=[[:space:]]*[^[:space:]]+' "$1" 2>/dev/null |
        sed -E 's/.*=[[:space:]]*//' | paste -sd, - || true
}

# Gate: 0 = all rel values are exactly zero and no MISMATCH/FAIL row,
#        1 = non-zero/MISMATCH/FAIL row, 2 = no rel= value at all.
prefill_gate() {
    local log="$1" rels v
    [[ -f "$log" ]] || return 2
    rels="$(prefill_rel_values "$log")"
    [[ -n "$rels" ]] || return 2

    # A first-line mismatch must never be hidden by a later zero row.
    if grep -E 'rel[[:space:]]*=' "$log" | grep -Eiq 'MISMATCH|FAIL'; then
        return 1
    fi

    IFS=',' read -r -a _vals <<<"$rels"
    for v in "${_vals[@]}"; do
        [[ -n "$v" ]] || return 1
        if ! awk -v x="$v" 'BEGIN{exit !(x+0 == 0)}'; then
            return 1
        fi
    done
    return 0
}
