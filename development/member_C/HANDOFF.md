# Member C handoff

**Starting brief · December 3, 2026.** Before any repository or evaluation work, ask the human about their testing environment and wait for their answer as specified in AGENTS.md. The historical Colab T4 run documents a previous experiment. The current evaluation environment is pending.

After that conversation:

1. Verify the environment and record it alongside [ENVIRONMENT.md](../../context_files/ENVIRONMENT.md). Choose feasible, scene-disjoint development and held-out material. Document source/processed frame IDs and annotate the first processed frame of each new shot.
2. Create `context_files/DATASET_MANIFEST.md`, its machine-readable counterpart and `development/EXPERIMENT_PROTOCOL.md`. Specify alignment and cut boundaries, metrics, timing and artifact fields. Read [BASELINES.md](../../context_files/BASELINES.md) before interpreting historical results.
3. Review [the contract](../INTERFACE_CONTRACT.md) with A/B. Use run-level config/metadata and per-sequence outputs under the [D03 layout](../DECISIONS.md). Verify E0 parity on the integrated revision, then pilot E6 with B.

End your session with a new log in `sessions/` and update this handoff. Add environment, split, command and verification evidence as they become available.
