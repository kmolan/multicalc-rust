# Silicon benchmarks

Time of each check on five microcontrollers. Each run checks each answer against a golden or an
identity.

<!-- BEGIN generated: silicon -->
Commit `aea8309`, 2026-12-15, 3 runs. Rust 1.92, `opt-level = 3`. `f32` runs on the
FPU of the four Arm boards. `f64` runs on the FPU only on the Nucleo-H753ZI, whose Cortex-M7
has a double-precision one; everywhere else it's software, and the XIAO ESP32-C3 has no FPU
at all. Each cell is the best and the worst time of seven repeats.

| Board | Core | Clock |
|---|---|---:|
| Nucleo-F411RE | Cortex-M4F | 100 MHz |
| Raspberry Pi Pico 2 | Cortex-M33 | 150 MHz |
| XIAO ESP32-C3 | RV32IMC | 160 MHz |
| nRF52840-DK | Cortex-M4F | 64 MHz |
| Nucleo-H753ZI | Cortex-M7 | 400 MHz |

| What it runs | Scalar | Nucleo-F411RE | Raspberry Pi Pico 2 | XIAO ESP32-C3 | nRF52840-DK | Nucleo-H753ZI |
|---|---|---:|---:|---:|---:|---:|
| Dot product, 4 elements | `f64` | 16.44 µs / 16.47 µs | 9.14 µs / 14.18 µs | 6.62 µs / 6.63 µs | 26.29 µs / 26.42 µs | 0.14 µs / 0.14 µs |
| SVD, 3×3 | `f64` | 1.12 ms / 1.12 ms | 663.08 µs / 714.64 µs | 729.05 µs / 729.55 µs | 1.88 ms / 1.88 ms | 22.94 µs / 23.01 µs |
| Forward-mode autodiff of `x³` | `f64` | 1.67 µs / 1.67 µs | 0.98 µs / 2.44 µs | 3.45 µs / 3.46 µs | 2.73 µs / 2.73 µs | 0.04 µs / 0.04 µs |
| 101 PID updates with a first-order plant | `f64` | 2.62 ms / 2.62 ms | 1.47 ms / 1.47 ms | 1.39 ms / 1.39 ms | 4.18 ms / 4.20 ms | 17.54 µs / 17.55 µs |
| Singular LU and indefinite Cholesky return `Err` | `f64` | 25.42 µs / 25.42 µs | 13.76 µs / 21.43 µs | 13.45 µs / 14.61 µs | 43.17 µs / 43.21 µs | 1.27 µs / 1.37 µs |
| Franka Panda inverse dynamics (RNEA): `(q, q̇, q̈) → τ` | `f64` | 10.22 ms / 10.22 ms | 7.92 ms / 7.98 ms | 6.45 ms / 6.47 ms | 16.41 ms / 16.41 ms | 106.93 µs / 107.81 µs |
| Franka Panda mass matrix (CRBA): `q → H(q)` | `f64` | 8.41 ms / 8.41 ms | 6.13 ms / 6.22 ms | 5.17 ms / 5.18 ms | 13.51 ms / 13.51 ms | 90.23 µs / 90.75 µs |
| Franka Panda forward dynamics (ABA): `(q, q̇, τ) → q̈` | `f64` | 13.53 ms / 13.53 ms | 12.07 ms / 12.16 ms | 9.38 ms / 9.38 ms | 22.05 ms / 22.05 ms | 166.48 µs / 167.70 µs |
| Franka Panda control tick: computed torque and momentum observer | `f32` | 428.16 µs / 428.16 µs | 494.94 µs / 552.05 µs | 5.87 ms / 5.88 ms | 690.17 µs / 690.17 µs | 60.74 µs / 62.63 µs |
| Franka Panda inverse kinematics: pose → `q`, damped least squares | `f64` | 29.87 ms / 29.87 ms | 27.41 ms / 27.51 ms | 22.66 ms / 22.67 ms | 48.42 ms / 48.42 ms | 432.42 µs / 433.40 µs |
| Franka Panda exact `∂τ/∂q̈` column, one `Dual` RNEA pass | `Dual<f64>` | 24.72 ms / 24.72 ms | 19.49 ms / 19.64 ms | 14.24 ms / 14.29 ms | 39.06 ms / 39.06 ms | 278.62 µs / 280.01 µs |
| Skydio X2 control tick: ESKF, LQR, thrust, attitude, mixer | `f32` | 653.23 µs / 653.23 µs | 1.45 ms / 1.47 ms | 4.76 ms / 4.77 ms | 1.03 ms / 1.03 ms | 109.80 µs / 111.05 µs |
| Skydio X2 attitude control and mixer | `f32` | 15.70 µs / 15.70 µs | 11.67 µs / 41.40 µs | 207.31 µs / 222.94 µs | 28.09 µs / 28.09 µs | 3.40 µs / 3.66 µs |
| Mobile-robot control tick: 5-state EKF and pure pursuit | `f32` | 90.96 µs / 90.96 µs | 88.90 µs / 109.97 µs | 1.20 ms / 1.21 ms | 163.39 µs / 163.39 µs | 15.65 µs / 16.05 µs |
| MLP policy, 22→64→64→4 | `f64` | 15.98 ms / 15.98 ms | 14.67 ms / 14.72 ms | 10.43 ms / 10.44 ms | 25.19 ms / 25.19 ms | 216.70 µs / 218.58 µs |
| MLP policy, 22→64→64→4 | `f32` | 420.55 µs / 420.55 µs | 2.53 ms / 2.65 ms | 5.91 ms / 5.93 ms | 867.43 µs / 867.43 µs | 71.92 µs / 77.21 µs |
<!-- END generated -->
