# Member B handoff

**Starting brief · December 3, 2026.** Your component is hard-cut detection and reconstruction. The old `experiments/parallel/B/` is a second-reference experiment. B1 can start with the [draft contract](../INTERFACE_CONTRACT.md) and the pinned upstream first-frame path described in [ENVIRONMENT.md](../../context_files/ENVIRONMENT.md).

1. Agree with A on requesting a reset **before prediction** at the first processed frame of the new shot. A owns the controller that applies it. You own reconstruction behavior and detector tests.
2. Design an oracle-versus-fresh-shot test covering output order, continued global IDs, cleared old references, pending candidates and detector history. Request processed cut indices from C when the manifest is available.
3. Integrate the oracle after A publishes the callable hook. Pilot E6 with C before calibrating the automatic detector. Use A's shared descriptors for automatic decisions.

Review [D01–D04](../DECISIONS.md). Callable reset, GPU proof and known-cut fixtures are pending. End your session with a new log in `sessions/` and update this handoff with actual results and dependencies.
