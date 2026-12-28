# Remaining sm_120 performance targets

These are reported results after the linked merges. Keep the three issues open until a new run meets each issue’s full criteria.

| Issue and evidence | Merged PR | Remaining gap | Regression checks |
| --- | --- | --- | --- |
| [#304 linear attention](https://github.com/EfficientMoE/MoE-Infinity/issues/304#issuecomment-6848019538) | [#344](https://github.com/EfficientMoE/MoE-Infinity/pull/344) | At 9K, reduce KDA from 2,066 to ≤1,153 µs and GDN from 669 to ≤407 µs. | Verify chunked execution for both models, ≥50% of the applicable roof from 9K onward and constant launch count per decode step. |
| [#311 offloaded GPT-OSS](https://github.com/EfficientMoE/MoE-Infinity/issues/311#issuecomment-6848019911) | [#345](https://github.com/EfficientMoE/MoE-Infinity/pull/345) | Raise M=32 from 69.2–69.3% to ≥85% of the ceiling. | Preserve M=8 at 85.5–85.6%. Check ≤3 kernels per expert (≤2 per grouped layer), DRAM amplification ≤1.1 and prefill at M≥1600 against the FP4 or BF16 target. |
| [#315 routing](https://github.com/EfficientMoE/MoE-Infinity/issues/315#issuecomment-6848020685) | [#347](https://github.com/EfficientMoE/MoE-Infinity/pull/347) | Check large expert counts across 9K–50K. GLM-5.3-Flash at 9K reached 44.9% against the 80% compute target. Document input bandwidth if memory-bound. | Preserve passing 200K cases, ≤15 µs decode, ≤2 launches and zero host syncs per layer. |

## Reproduction checklist

From the repository root, list the available cases before selecting shapes. Replace `--mode list` with `--mode time` for timing on the target GPU.

```sh
python -m benchmarks.kernel_audit.run_cases --suite gdn --impl '^(kda|gdn)_fused' --mode list
python -m benchmarks.kernel_audit.run_cases --suite expert --impl '^gptoss_offload$' --mode list
python -m benchmarks.kernel_audit.run_cases --suite router --impl '^router_fused$' --mode list
```

Record commit, GPU SKU, power limit, measured ceilings, exact shape and implementation for each point. For GPT-OSS 20B, b64 gives M=8 and b256 gives M=32. Also check GPT-OSS 120B at 1K for M=32. Exclude skipped cases from coverage. Attach raw timings, profiler counters and parity results to the corresponding issue. Compare against the merged baseline on the same device using the [audit methodology](REPORT.md).
