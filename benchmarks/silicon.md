# Silicon benchmarks

Time of each check on five microcontrollers. Each run checks each answer against a golden or an
identity.

<!-- BEGIN generated: silicon -->
Commit `d5d9dfb`, 2026-12-05, 3 runs. Rust 1.92, `opt-level = 3`. `f32` runs on the FPU
of the four Arm boards; `f64` runs in software on each board, and the XIAO ESP32-C3 has no
FPU. Each cell is the best and the worst time of seven repeats.

| Board | Core | Clock |
|---|---|---:|
| Nucleo-F411RE | Cortex-M4F | 100 MHz |
| Raspberry Pi Pico 2 | Cortex-M33 | 150 MHz |
| XIAO ESP32-C3 | RV32IMC | 160 MHz |
| nRF52840-DK | Cortex-M4F | 64 MHz |
| Nucleo-H753ZI | Cortex-M7 | 400 MHz |

| What it runs | Scalar | Nucleo-F411RE | Raspberry Pi Pico 2 | XIAO ESP32-C3 | nRF52840-DK | Nucleo-H753ZI |
|---|---|---:|---:|---:|---:|---:|
| Dot product, 4 elements | `f64` | 16.99 µs / 17.69 µs | 28.64 µs / 47.06 µs | 6.63 µs / 7.90 µs | 28.70 µs / 29.71 µs | 3.43 µs / 3.71 µs |
| SVD, 3×3 | `f64` | 1.14 ms / 1.14 ms | 858.84 µs / 957.82 µs | 733.10 µs / 744.98 µs | 1.93 ms / 1.93 ms | 198.13 µs / 199.51 µs |
| Forward-mode autodiff of `x³` | `f64` | 1.76 µs / 2.65 µs | 8.30 µs / 17.61 µs | 3.45 µs / 14.73 µs | 4.20 µs / 4.96 µs | 0.40 µs / 0.66 µs |
| 101 PID updates with a first-order plant | `f64` | 3.03 ms / 3.03 ms | 1.68 ms / 1.70 ms | 1.61 ms / 1.61 ms | 4.97 ms / 4.97 ms | 511.37 µs / 511.72 µs |
| Singular LU and indefinite Cholesky return `Err` | `f64` | 26.19 µs / 26.77 µs | 37.85 µs / 62.44 µs | 13.44 µs / 17.28 µs | 44.40 µs / 45.15 µs | 4.63 µs / 5.48 µs |
| Franka Panda inverse dynamics (RNEA): `(q, q̇, q̈) → τ` | `f64` | 12.19 ms / 12.21 ms | 9.08 ms / 9.18 ms | 7.30 ms / 7.31 ms | 19.61 ms / 19.65 ms | 2.07 ms / 2.07 ms |
| Franka Panda mass matrix (CRBA): `q → H(q)` | `f64` | 11.49 ms / 11.51 ms | 8.41 ms / 8.70 ms | 6.75 ms / 6.76 ms | 18.47 ms / 18.51 ms | 1.93 ms / 1.94 ms |
| Franka Panda forward dynamics (ABA): `(q, q̇, τ) → q̈` | `f64` | 16.00 ms / 16.02 ms | 12.61 ms / 12.90 ms | 10.46 ms / 10.49 ms | 26.06 ms / 26.10 ms | 2.73 ms / 2.73 ms |
| Franka Panda control tick: computed torque and momentum observer | `f32` | 700.95 µs / 701.36 µs | 902.02 µs / 940.08 µs | 6.92 ms / 6.93 ms | 1.18 ms / 1.18 ms | 112.85 µs / 114.03 µs |
| Franka Panda exact `∂τ/∂q̈` column, one `Dual` RNEA pass | `Dual<f64>` | 30.79 ms / 30.81 ms | 24.51 ms / 24.98 ms | 19.10 ms / 19.59 ms | 48.85 ms / 48.89 ms | 5.13 ms / 5.14 ms |
| Skydio X2 control tick: ESKF, LQR, thrust, attitude, mixer | `f32` | 1.86 ms / 1.86 ms | 2.24 ms / 2.26 ms | 17.70 ms / 17.88 ms | 2.92 ms / 2.92 ms | 314.83 µs / 315.95 µs |
| Skydio X2 attitude control and mixer | `f32` | 16.05 µs / 16.62 µs | 66.88 µs / 117.32 µs | 284.76 µs / 295.75 µs | 27.70 µs / 30.50 µs | 4.68 µs / 5.25 µs |
| Mobile-robot control tick: 5-state EKF and pure pursuit | `f32` | 895.40 µs / 896.48 µs | 744.02 µs / 762.20 µs | 1.91 ms / 1.93 ms | 1.49 ms / 1.49 ms | 155.18 µs / 156.19 µs |
| MLP policy, 22→64→64→4 | `f64` | 16.46 ms / 16.46 ms | 15.28 ms / 15.49 ms | 10.64 ms / 10.65 ms | 26.68 ms / 26.72 ms | 2.91 ms / 2.92 ms |
| MLP policy, 22→64→64→4 | `f32` | 531.66 µs / 532.58 µs | 1.66 ms / 1.71 ms | 6.03 ms / 6.04 ms | 854.43 µs / 855.75 µs | 127.84 µs / 133.52 µs |
<!-- END generated -->
