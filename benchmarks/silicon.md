# Silicon benchmarks

Time of each check on five microcontrollers. Each run checks each answer against a golden or an
identity.

<!-- BEGIN generated: silicon -->
Commit `1b76bdd`, 2026-12-03, 3 runs. Rust 1.92, `opt-level = 3`. `f32` runs on the FPU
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
| Dot product, 4 elements | `f64` | 16.99 µs / 17.69 µs | 29.36 µs / 48.47 µs | 6.63 µs / 9.01 µs | 47.62 µs / 51.34 µs | 7.54 µs / 7.71 µs |
| SVD, 3×3 | `f64` | 1.14 ms / 1.14 ms | 847.22 µs / 982.38 µs | 733.10 µs / 745.98 µs | 3.42 ms / 3.42 ms | 494.87 µs / 495.11 µs |
| Forward-mode autodiff of `x³` | `f64` | 1.76 µs / 2.65 µs | 7.08 µs / 20.02 µs | 3.45 µs / 14.31 µs | 2.25 µs / 9.32 µs | 0.88 µs / 1.07 µs |
| 101 PID updates with a first-order plant | `f64` | 3.03 ms / 3.03 ms | 1.68 ms / 1.72 ms | 1.61 ms / 1.61 ms | 8.54 ms / 8.54 ms | 1.36 ms / 1.36 ms |
| Singular LU and indefinite Cholesky return `Err` | `f64` | 26.19 µs / 26.77 µs | 37.22 µs / 65.52 µs | 13.44 µs / 16.68 µs | 69.40 µs / 71.60 µs | 10.76 µs / 10.95 µs |
| Franka Panda inverse dynamics (RNEA): `(q, q̇, q̈) → τ` | `f64` | 12.19 ms / 12.21 ms | 9.05 ms / 9.19 ms | 7.30 ms / 7.31 ms | 35.54 ms / 35.60 ms | 5.47 ms / 5.48 ms |
| Franka Panda mass matrix (CRBA): `q → H(q)` | `f64` | 11.49 ms / 11.51 ms | 8.41 ms / 8.73 ms | 6.75 ms / 6.76 ms | 33.50 ms / 33.56 ms | 5.17 ms / 5.17 ms |
| Franka Panda forward dynamics (ABA): `(q, q̇, τ) → q̈` | `f64` | 16.00 ms / 16.02 ms | 12.62 ms / 12.93 ms | 10.46 ms / 10.49 ms | 46.96 ms / 47.02 ms | 7.12 ms / 7.12 ms |
| Franka Panda control tick: computed torque and momentum observer | `f32` | 700.95 µs / 701.36 µs | 894.22 µs / 949.69 µs | 6.92 ms / 6.92 ms | 1.91 ms / 1.91 ms | 258.88 µs / 259.07 µs |
| Franka Panda exact `∂τ/∂q̈` column, one `Dual` RNEA pass | `Dual<f64>` | 30.79 ms / 30.81 ms | 24.54 ms / 25.03 ms | 19.10 ms / 19.59 ms | 88.66 ms / 88.73 ms | 14.34 ms / 14.35 ms |
| Skydio X2 control tick: ESKF, LQR, thrust, attitude, mixer | `f32` | 1.86 ms / 1.86 ms | 2.24 ms / 2.26 ms | 17.70 ms / 17.88 ms | 4.17 ms / 4.17 ms | 476.04 µs / 476.30 µs |
| Skydio X2 attitude control and mixer | `f32` | 16.05 µs / 16.62 µs | 69.08 µs / 113.98 µs | 284.48 µs / 296.95 µs | 42.56 µs / 46.46 µs | 5.45 µs / 5.68 µs |
| Mobile-robot control tick: 5-state EKF and pure pursuit | `f32` | 895.40 µs / 896.48 µs | 740.30 µs / 762.52 µs | 1.91 ms / 1.93 ms | 2.73 ms / 2.73 ms | 414.19 µs / 414.35 µs |
| MLP policy, 22→64→64→4 | `f64` | 16.46 ms / 16.46 ms | 15.27 ms / 15.49 ms | 10.64 ms / 10.65 ms | 50.59 ms / 50.65 ms | 8.10 ms / 8.11 ms |
| MLP policy, 22→64→64→4 | `f32` | 531.66 µs / 532.58 µs | 1.66 ms / 1.72 ms | 6.03 ms / 6.04 ms | 1.69 ms / 1.69 ms | 302.13 µs / 302.31 µs |
<!-- END generated -->
