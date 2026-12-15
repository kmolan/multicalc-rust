#!/bin/sh
# Builds each app one time for each board, and packages each build as
# target/tab/multicalc-hilshare-<app>-<board>.tab with the one TBF of that board. Five TBFs of one
# app pass the 1048576 bytes of a HILShare TAB, because each Arm TBF pads to 256 KB. The TBFs are
# cortex-m4 for the Nucleo-F411RE,
# cortex-m4.0x10040080.0x20008000 for the Raspberry Pi Pico 2, rv32imc.0x42100080.0x3FCA0000
# for the XIAO ESP32-C3, cortex-m4.0x00040080.0x20010000 for the nRF52840-DK and cortex-m7 for the
# Nucleo-H753ZI. The ELF of each build is target/tab/multicalc-hilshare-<app>-<board>.elf,
# and elf2tab writes its TBF beside it. The apps are the Cargo features arm, drone and
# mobile_and_policy; HILSHARE_APPS selects a subset. elf2tab 0.13.0 is necessary.
# `--kernel-minor 3`: the Tock release-2.3.0 kernel reports version 2.3, and its loader skips an
# app that requires a later version.
# The Arm builds are hard-float. rustc warns that the libtock-rs syscall `asm!` clobbers
# D16–D31: FPv4-SP-D16 and FPv5-SP have no D16–D31, so the clobber has no effect.
set -eu
cd "$(dirname "$0")"
# RUSTFLAGS replaces each `target.*.rustflags` of the cargo configuration, also the embedded-smoke
# flags of the repository root. libtock-rs apps are statically relocated.
export RUSTFLAGS="-C relocation-model=static -C link-arg=-icf=all"
mkdir -p target/tab
# The apps of HILSHARE_APPS, separated by spaces. The default is all three.
# shellcheck disable=SC2086
for app in ${HILSHARE_APPS:-arm drone mobile_and_policy}; do
    # The addresses of [env] in .cargo/config.toml.
    # The Cortex-M4F of the Nucleo-F411RE and the nRF52840-DK: target-cpu=cortex-m4 emits VMUL.F32
    # and VADD.F32 (1 cycle each) in place of VMLA.F32 (3 cycles). VMLA is not fused, so the result
    # is the same.
    RUSTFLAGS="$RUSTFLAGS -C target-cpu=cortex-m4" HILSHARE_BOARD=nucleo-f411re cargo build --release --features "$app"
    cp target/thumbv7em-none-eabihf/release/multicalc-hilshare "target/tab/multicalc-hilshare-$app-nucleo-f411re.elf"
    # The fixed addresses of the Pico 2 kernel: app flash from 0x10040000 (with the TBF header)
    # and app RAM from 0x20008000.
    HILSHARE_BOARD=raspberry-pi-pico-2 \
        LIBTOCK_LINKER_FLASH=0x10040000 LIBTOCK_LINKER_FLASH_LENGTH=511K \
        LIBTOCK_LINKER_RAM=0x20008000 LIBTOCK_LINKER_RAM_LENGTH=484K \
        cargo build --release --features "$app"
    cp target/thumbv7em-none-eabihf/release/multicalc-hilshare "target/tab/multicalc-hilshare-$app-raspberry-pi-pico-2.elf"
    # The fixed addresses of the nRF52840-DK kernel: app flash from 0x00040000 (with the TBF
    # header) and app RAM from 0x20010000.
    RUSTFLAGS="$RUSTFLAGS -C target-cpu=cortex-m4" HILSHARE_BOARD=nrf52840-dk \
        LIBTOCK_LINKER_FLASH=0x00040000 LIBTOCK_LINKER_FLASH_LENGTH=511K \
        LIBTOCK_LINKER_RAM=0x20010000 LIBTOCK_LINKER_RAM_LENGTH=192K \
        cargo build --release --features "$app"
    cp target/thumbv7em-none-eabihf/release/multicalc-hilshare "target/tab/multicalc-hilshare-$app-nrf52840-dk.elf"
    # The fixed addresses of the Nucleo-H753ZI kernel: app flash from 0x08100000 (with the TBF
    # header) and app RAM from 0x20008000. The MPU gives a block of 32 KB at most at 0x20004000,
    # and of 64 KB at most at 0x20008000.
    # The Cortex-M7 of the Nucleo-H753ZI has an FPv5-D16 FPU, so target-cpu=cortex-m7 runs f64 in
    # hardware.
    RUSTFLAGS="$RUSTFLAGS -C target-cpu=cortex-m7" HILSHARE_BOARD=nucleo-h753zi \
        LIBTOCK_LINKER_FLASH=0x08100000 LIBTOCK_LINKER_FLASH_LENGTH=511K \
        LIBTOCK_LINKER_RAM=0x20008000 LIBTOCK_LINKER_RAM_LENGTH=96K \
        cargo build --release --features "$app"
    cp target/thumbv7em-none-eabihf/release/multicalc-hilshare "target/tab/multicalc-hilshare-$app-nucleo-h753zi.elf"
    # The fixed addresses of the XIAO kernel: app flash from 0x42100000 (with the TBF header) and
    # app RAM from 0x3FCA0000.
    HILSHARE_BOARD=xiao-esp32c3 \
        LIBTOCK_LINKER_FLASH=0x42100000 LIBTOCK_LINKER_FLASH_LENGTH=511K \
        LIBTOCK_LINKER_RAM=0x3FCA0000 LIBTOCK_LINKER_RAM_LENGTH=248K \
        cargo build --release --target riscv32imc-unknown-none-elf --features "$app"
    cp target/riscv32imc-unknown-none-elf/release/multicalc-hilshare "target/tab/multicalc-hilshare-$app-xiao-esp32c3.elf"
    for board_tbf in nucleo-f411re:cortex-m4 raspberry-pi-pico-2:cortex-m4.0x10040080.0x20008000 \
        xiao-esp32c3:rv32imc.0x42100080.0x3FCA0000 nrf52840-dk:cortex-m4.0x00040080.0x20010000 \
        nucleo-h753zi:cortex-m7; do
        board=${board_tbf%%:*}
        elf2tab --kernel-major 2 --kernel-minor 3 \
            --package-name "multicalc-hilshare-$app" \
            --stack 49152 --minimum-footer-size 256 \
            --output-file "target/tab/multicalc-hilshare-$app-$board.tab" \
            "target/tab/multicalc-hilshare-$app-$board.elf,${board_tbf#*:}"
    done
done
