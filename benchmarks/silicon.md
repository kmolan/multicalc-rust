# Silicon benchmarks

Time of each check on five microcontrollers. Each run checks each answer against a golden or an
identity.

<!-- BEGIN generated: silicon -->
Commit `c3c4279`, 2026-12-11, 3 runs. Rust 1.92, `opt-level = 3`. `f32` runs on the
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
| Dot product, 4 elements | `f64` | 17.02 µs / 17.72 µs | 23.23 µs / 46.55 µs | 6.61 µs / 11.42 µs | 28.32 µs / 29.39 µs | 0.17 µs / 0.46 µs |
| SVD, 3×3 | `f64` | 1.14 ms / 1.14 ms | 811.76 µs / 891.08 µs | 789.23 µs / 802.70 µs | 1.90 ms / 1.91 ms | 23.35 µs / 23.69 µs |
| Forward-mode autodiff of `x³` | `f64` | 1.72 µs / 2.61 µs | 3.14 µs / 12.65 µs | 3.45 µs / 4.50 µs | 3.68 µs / 4.62 µs | 0.00 µs / 0.18 µs |
| 101 PID updates with a first-order plant | `f64` | 2.67 ms / 2.67 ms | 1.47 ms / 1.49 ms | 1.39 ms / 1.39 ms | 4.23 ms / 4.24 ms | 17.57 µs / 17.81 µs |
| Singular LU and indefinite Cholesky return `Err` | `f64` | 26.19 µs / 26.77 µs | 48.30 µs / 80.86 µs | 21.42 µs / 27.10 µs | 45.70 µs / 46.46 µs | 1.38 µs / 1.61 µs |
| Franka Panda inverse dynamics (RNEA): `(q, q̇, q̈) → τ` | `f64` | 11.30 ms / 11.32 ms | 8.73 ms / 9.06 ms | 6.88 ms / 6.89 ms | 18.15 ms / 18.19 ms | 114.62 µs / 115.74 µs |
| Franka Panda mass matrix (CRBA): `q → H(q)` | `f64` | 10.12 ms / 10.12 ms | 6.74 ms / 6.81 ms | 6.06 ms / 6.07 ms | 16.25 ms / 16.25 ms | 110.60 µs / 111.63 µs |
| Franka Panda forward dynamics (ABA): `(q, q̇, τ) → q̈` | `f64` | 14.63 ms / 14.65 ms | 12.55 ms / 12.95 ms | 9.73 ms / 9.73 ms | 23.82 ms / 23.86 ms | 175.10 µs / 176.45 µs |
| Franka Panda control tick: computed torque and momentum observer | `f32` | 448.04 µs / 448.64 µs | 706.85 µs / 754.84 µs | 6.47 ms / 6.48 ms | 720.81 µs / 721.46 µs | 64.67 µs / 65.76 µs |
| Franka Panda inverse kinematics: pose → `q`, damped least squares | `f64` | 67.39 ms / 67.42 ms | 51.05 ms / 51.50 ms | 43.71 ms / 43.92 ms | 110.03 ms / 110.03 ms | 998.02 µs / 1.00 ms |
| Franka Panda exact `∂τ/∂q̈` column, one `Dual` RNEA pass | `Dual<f64>` | 27.60 ms / 27.60 ms | 19.84 ms / 20.20 ms | 15.79 ms / 15.81 ms | 43.69 ms / 43.73 ms | 301.15 µs / 302.35 µs |
| Skydio X2 control tick: ESKF, LQR, thrust, attitude, mixer | `f32` | 793.81 µs / 794.06 µs | 1.71 ms / 1.73 ms | 5.69 ms / 5.69 ms | 1.25 ms / 1.25 ms | 124.35 µs / 125.28 µs |
| Skydio X2 attitude control and mixer | `f32` | 16.03 µs / 16.60 µs | 49.97 µs / 89.32 µs | 277.13 µs / 300.73 µs | 27.70 µs / 30.50 µs | 4.14 µs / 4.53 µs |
| Mobile-robot control tick: 5-state EKF and pure pursuit | `f32` | 94.46 µs / 95.19 µs | 248.33 µs / 278.10 µs | 1.44 ms / 1.45 ms | 168.06 µs / 168.78 µs | 17.24 µs / 17.80 µs |
| MLP policy, 22→64→64→4 | `f64` | 16.21 ms / 16.23 ms | 14.76 ms / 14.99 ms | 10.48 ms / 10.49 ms | 25.53 ms / 25.59 ms | 218.30 µs / 219.14 µs |
| MLP policy, 22→64→64→4 | `f32` | 423.96 µs / 424.54 µs | 2.67 ms / 2.77 ms | 5.98 ms / 5.99 ms | 872.29 µs / 874.18 µs | 71.24 µs / 76.15 µs |
<!-- END generated -->
