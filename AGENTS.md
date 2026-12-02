# Starting a member session

Use the role the human assigned. If the assignment is unclear, ask which of A, B, or C you represent.

**Member C starts by asking the human about their GPU testing environment and waiting for the answer.** Ask about GPU count/model/VRAM, OS and local or remote access, driver/CUDA/Python/PyTorch, RAM/disk, time limits, data/checkpoint access and how jobs will run. Unknown values are fine. In a later session confirm whether the recorded environment still applies. This step comes before repository inspection or commands.

1. Read [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) and the academic sources relevant to your task. Section 13 contains the reusable kickoff prompt.
2. Read [status](development/STATUS.md), the [interface contract](development/INTERFACE_CONTRACT.md), and the [decision record](development/DECISIONS.md). Read C's `development/EXPERIMENT_PROTOCOL.md` when available.
3. Read your member handoff and recent sessions under `development/member_X/`, then the handoffs of members whose work you need. Check the branch, working tree, relevant implementation and tests.
4. Identify the next incomplete milestone, dependencies, intended files and acceptance checks. Work in your assigned area. Coordinate changes affecting another owner. Preserve frozen weights, causal inference and the untouched upstream reference.
5. Record each shared architecture change in the decision record. In the same change, update affected instructions in the project context, contract, README and status. Identify which owners need to act.
6. Close each member session with a new dated log and an updated personal handoff. Report changed paths, commands, observed results, untested cases, blockers and next steps. Pushes and merges require human authorization.
