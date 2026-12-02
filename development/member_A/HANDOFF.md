# Member A handoff

**Starting brief · December 3, 2026.** Repository setup supplied the folders, official baseline reproduction instructions and a draft [interface contract](../INTERFACE_CONTRACT.md). The engineering milestones A1–A4 are open. This brief records the starting point for your first session.

1. Follow [ENVIRONMENT.md](../../context_files/ENVIRONMENT.md), record your actual environment and trace the pinned upstream cache through initialization and eviction.
2. Own the tracked adapter under `adaptive_memory/`. Use the [one-event probe](../../experiments/anchor-probe/run_anchor_probe.py) to inspect pooling and first-anchor substitution. The historical parallel runner fixes slot zero.
3. Give B a callable before-prediction reset interface and C the raw output/identity fields. Record verified tensor details and signatures in the contract. Establish fixed + disabled parity before enabling policies.

Review [D01–D04](../DECISIONS.md) and the [status board](../STATUS.md). End your session with the commands, evidence, remaining dependencies and a new log in `sessions/` following PROJECT_CONTEXT.md §§10.3–10.4.
