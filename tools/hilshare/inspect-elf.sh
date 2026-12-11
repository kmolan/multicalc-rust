#!/bin/sh
# Prints what the optimization work reads from one Arm ELF of target/tab: the 30 largest symbols,
# the calls to soft-f64 routines, to libm and to the memory routines, and the count of `.f64` and
# `vsqrt` instructions. With a second argument, prints the size of each function whose demangled
# name contains it, and the call targets in those functions with a count for each.
# Usage: inspect-elf.sh <elf> [name part]
set -eu
elf=$1
objdump=${OBJDUMP:-arm-none-eabi-objdump}
nm=${NM:-arm-none-eabi-nm}
disassembly=$("$objdump" -d -C --no-show-raw-insn "$elf")
calls() {
    printf '%s\n' "$disassembly" | grep -cE "[[:space:]](bl|blx|b\.w)[[:space:]]+[0-9a-f]+ <$1" || true
}
if [ $# -ge 2 ]; then
    "$nm" -C -S --size-sort "$elf" | grep -F -- "$2" || true
    printf '%s\n' "$disassembly" | awk -v name="$2" '
        /^[0-9a-f]+ <.*>:$/ { inside = index($0, name) > 0; next }
        /^$/ { inside = 0 }
        inside && /[[:space:]](bl|blx|b\.w)[[:space:]]+[0-9a-f]+ </ {
            sub(/^.*</, ""); sub(/>$/, ""); count[$0]++
        }
        END { for (target in count) printf "%6d %s\n", count[target], target }' | sort -rn
    exit 0
fi
echo "largest symbols:"
"$nm" -C -S --size-sort "$elf" | tail -30
echo "calls to __aeabi_d*: $(calls '__aeabi_d')"
echo "calls to libm: $(calls 'libm::')"
echo "calls to memory routines: $(calls '(__aeabi_mem|memcpy|memset|memmove)')"
echo ".f64 instructions: $(printf '%s\n' "$disassembly" | grep -c '\.f64' || true)"
echo "vsqrt instructions: $(printf '%s\n' "$disassembly" | grep -c 'vsqrt' || true)"
