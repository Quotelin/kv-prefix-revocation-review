# Revision 7 results

The table and figure numbers refer to the included 16-page PDF. CSV and
JSON records preserve their archived precision. Shell commands and software
pins appear in [the reproduction guide](../reproduce/README.md).

| Paper item | Archived evidence | Reproduction route |
| --- | --- | --- |
| Table 1. Adversaries | Design and threat model in the PDF | Read the paper |
| Table 2. Restore validation | [Engine summary](engine/summary.csv), [verification](engine/verification.json), [application-verifier checks](fit/adapter-rejection.json) | `engine` and CPU verifier tests |
| Table 3. Restore and recomputation | [Eight-pair samples](restore/paired-samples.csv), [aggregate](restore/summary.json), [bootstrap](restore/replication.json) | `restore` |
| Table 4. Memory controls | [Logical host](host-tier/cpu-samples.csv) and [GPU](gpu-tier/gpu-samples.csv) samples, with separate cold controls | `memory` |
| Table 5. Publication | [Per-seed samples](publication/samples.csv), [round medians](publication/round-medians.csv), [stages](publication/protected-stage-medians.csv), [paired bootstrap](publication/paired-bootstrap.csv) | `publication` |
| Table 6. Sharing lifecycle | Design matrix for D0 through D3 in the PDF | Read the paper |
| Table 7. Tenant partitioning | [Nine paired groups](sharing/pairs.csv) and [tenant-count summary](sharing/summary.csv) | `sharing` |
| Table 8. Reader TTFT | [Qualified seed-level costs](scale-combined/qualified-cell-costs.csv) and [geometry aggregation](scale-combined/qualified-by-geometry.csv) | `scale` |
| Figure 1. Trust boundary | [Diagram source](../reproduce/analysis/plot_trust_boundary.py) | Offline review |
| Figure 2. Crossover | [Host-tier sweep](crossover/crossover-summary.csv), [cold controls](host-tier/cpu-summary.csv), [fit](fit/analysis.json) | `host-tier`, `memory` and offline review |
| Figure 3. Scale qualification | [Original coverage](scale-original/coverage.csv) and [combined-profile coverage](scale-combined/coverage.csv) | `scale --original`, `scale` and offline review |
| Figure 4. Reader TTFT | [Seed-level paired costs](scale-combined/qualified-cell-costs.csv) | `scale` and offline review |

Additional evidence includes [three-tenant revocation](revocation/summary.csv),
[fixed-layout and Grace ARM cryptography](ablation/), [checkpoint lifecycle
measurements](lifecycle/), [original support-ticket trials](support/),
[clean support-ticket confirmation](support-clean/), and the [D3 support
repeat](support-D3/). The [targeted KV/logit diagnosis](numerical-diagnostics/)
and [normalization throughput pilot](normalization-cost/) are archived
controls. These support-ticket, targeted diagnostic, and throughput
comparisons are provided as archived evidence in this compact kit.

The protected engine denial cases cover controlled responses on intact
synthetic checkpoints and actual authority retirement. The invalid-object
categories in Table 2 were exercised at the application-verifier boundary.
This package carries the Spark evidence. The manuscript's Appendix D
includes archival server context.
