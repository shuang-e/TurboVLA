# Evaluation Results

This directory contains the completed TurboVLA LIBERO evaluation and NumericBridge evidence.

## LIBERO 2,000-episode evaluation

The run uses TurboVLA commit `34b8b94faff3572eecb5bfd225ea84e6cd1a87d3`, seed `7`, BF16 precision, 50 episodes per task, 12-step open-loop execution, and 12-action chunks.

| Suite | Episodes | Successes | Success rate |
| --- | ---: | ---: | ---: |
| `libero_10` | 500 | 480 | 96.00% |
| `libero_spatial` | 500 | 486 | 97.20% |
| `libero_goal` | 500 | 483 | 96.60% |
| `libero_object` | 500 | 494 | 98.80% |
| Total | 2,000 | 1,943 | 97.15% |

The full suite summary is in `libero-2000-r2/summary.json`. Each task directory contains the result JSON, command JSON, timing JSON, raw stdout, run log, and completion marker. The launcher log is `libero-2000-r2.launcher.log`.

The checkpoint used for this evaluation was `/public_data/numericbridge/TurboVLA/checkpoints/libero/turbovla_libero.pth` with SHA256 `d031ad7be05a2f5d04afb3194ed26b0cb46083685edee7a5e145078a37d26bab`.

## NumericBridge evidence

`numericbridge/turbovla_libero_12_30/` contains the request, plan, environment receipt, case state, and evidence index. `numericbridge/profile-a/`, `numericbridge/profile-b/`, and `numericbridge/profile-diff.json` contain the synchronized NPU latency and repeated-output comparison.

The CPU reference was not run because the execution constraint required NPU-only execution. The NumericBridge case state records this as a partial cross-platform comparison.
