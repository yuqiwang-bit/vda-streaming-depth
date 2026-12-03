# PROJECT_CONTEXT.md — Scene-Adaptive Temporal Memory for Training-Free Streaming Video Depth

**Project:** Computer Vision final project, Track 2 — Adaptive Memory for Training-Free Streaming Video Depth  
**Team repository:** https://github.com/yuqiwang-bit/vda-streaming-depth  
**Upstream:** https://github.com/DepthAnything/Video-Depth-Anything  
**Submission deadline:** December 15, 2026 (iSpace; consult the handbook for exact submission requirements).  
**Document version:** 1.2, December 4, 2026. Member A implemented the first controller interface on the shared scaffold at `932c986`.
**Status:** The official baseline and historical probes are available. The A branch has a CPU-tested fixed-reference controller, before-head reset hook, shared descriptors and an executable E0 replay. Pretrained GPU parity, adaptive policies and scientific comparisons are pending. [Status](development/STATUS.md) · [Architecture decisions](development/DECISIONS.md)

## 0. START HERE — instructions for every new agent/session

This document is designed to onboard a developer or AI coding assistant without access to prior team chats. All three members work in **one repository, one pretrained model, one configurable streaming engine, and one evaluation framework**. A/B/C identify workstream owners, not separate projects. A and B's modifications must be independently switchable. C evaluates and integrates them, not a separate implementation of VDA.

### 0.1 Mandatory entry gate

- Determine which role (A, B, or C) the human has assigned. If unspecified, ask for the role; do not guess.
- **SPECIAL RULE FOR MEMBER C: Before starting ANY work at all, explicitly ask the human Member C to explain their GPU testing environment. Wait for the answer. Do not inspect the repository, run commands, install dependencies, download data, write code, or start evaluation before receiving this information.** This is mandatory even if another member documented an environment. Ask for GPU model and VRAM, number of GPUs, OS/local or remote setup (e.g. WSL, server, cluster), driver/CUDA/Python/PyTorch versions if known, available disk/RAM, compute/time limits, access to checkpoints/datasets, and how experiments are intended to run. Unknown details may be reported as unknown; after the human responds, verify them with safe environment probes and document actual results. On later sessions, confirm whether the previously documented environment still applies before doing work. Never assume RTX 4090 availability merely because the guide recommends it. No requirement that C's machine be identical to A's development machine; the comparison runs must use a consistent environment.
- For all roles after any applicable gate: read this entire file and relevant academic references; then inspect `development/STATUS.md`, `development/INTERFACE_CONTRACT.md`, `development/DECISIONS.md`, `development/EXPERIMENT_PROTOCOL.md`, your own HANDOFF and recent session logs, and the latest handoffs of any dependency owners, if these files exist. Missing documents are expected during bootstrap; create only those assigned to you, flag missing dependencies, and do not pretend they exist.
- Inspect the actual checked-out repository, branch, Git status, current commit, existing code, tests, and relevant upstream revision. Never invent file names, signatures, dependencies, test results, or functionality from this document. Proposed paths and config keys below are starting specifications, not a statement about the current repository.
- Identify the next incomplete milestone, blockers, files you intend to own/change, and acceptance tests. Proceed within assigned scope; resolve normal implementation decisions during the session, record the rationale, and coordinate any breaking/shared contract change. If blocked, work on independent assigned tasks or tests; do not fabricate a dependency or duplicate another member's implementation.
- Work incrementally. Run relevant tests when possible; record exact commands, actual results, and any untested cases. Close every substantive work session with a **new per-member session log AND an updated per-member HANDOFF.md**. Report status and unresolved decisions to the human. Never represent proposed or untested work as verified.

### 0.2 Authority and coordination

1. Track 2 guide and final project handbook define academic scope and submission requirements.
2. This document defines the approved research objectives, ownership, required comparisons, and coordination rules. The method details explicitly marked as proposed or unresolved are not yet binding implementations.
3. Team-approved decisions and versioned interface/experiment contracts refine the plan. Record any changes and notify affected owners; do not silently supersede requirements.
4. Actual checked-out source and tests establish what exists and how it behaves. If documentation conflicts with code, investigate and document the discrepancy rather than treating either as automatically correct.
5. External sources establish prior work only to the extent actually inspected. Missing or inaccessible material is not a reason to invent its content or block unrelated development.

All members are accountable for understanding their implementation and evidence. Do not fabricate measurements, claim novelty without a literature check, present hypothetical examples as results, overwrite teammates' changes, expose credentials, or execute destructive/remote Git actions without explicit authorization.

## 1. Research brief and academic requirements

The professor's one-page guide (`Track 2 - Adaptive Memory for Training-Free Streaming Video Depth.pdf`) asks students to start from an official pretrained Video Depth Anything checkpoint and investigate training-free retention, update and removal of cached temporal information during streaming. Cached past features may be outdated as the scene, motion or appearance changes. Suggested directions include adaptive keyframe selection, motion-aware updates, confidence-based replacement and refresh after large scene changes. Required study: trade-offs among depth accuracy, temporal consistency, memory usage and inference speed. Small or Base is recommended for a single RTX 4090, not mandated hardware.

The `context_files/academic/Final_Project_Handbook..pdf`, §§2–4 and §5.2, identifies this as a research-oriented project: understand prior work and its implementation, identify a weakness, propose a concrete extension and evaluate it carefully. Simple hyperparameter tuning alone is insufficient. Improvement over the baseline is not necessary for a strong outcome if the methodology and analysis are rigorous. Final submission is at least a PDF report; LaTeX and the NeurIPS 2026 style are encouraged, with at least four pages of main content excluding references using that format as a reference. A demo/video or short presentation is encouraged. Groups of up to three; submission December 15.

**Unified research question:** Can a content-adaptive temporal memory policy improve the robustness of pretrained streaming VDA under gradual and abrupt scene changes without additional training and without substantially compromising efficiency?

**Primary contribution (A):** adapt the fixed long-term reference via local visual feature similarity. **Complementary contribution (B):** detect hard cuts and reconstruct obsolete temporal context. **Experimental contribution (C):** establish whether either or both modifications work, when they fail, and what accuracy/consistency/speed/memory trade-offs result.

The goal is to improve memory *relevance*, not necessarily decrease its size. A fixed-capacity cache can become more useful without using fewer bytes. Additional scoring descriptors, candidates and detector history must be included in memory/performance accounting.

### 1.1 Scope boundaries

In scope: official causal streaming mode; unchanged pretrained weights and backbone/head architecture; reusable encoder features; fixed-grid regional similarity; reference replacement; hard-cut reset/reconstruction; four independently configurable main modes; controls/ablations; quantitative metrics and qualitative failure analysis. Rule thresholds may be selected on development sequences; no gradient updates or learned replacement model.

Out of primary scope: retraining/fine-tuning/LoRA, new depth architecture, changing original offline stitching, optical-flow-based training changes, motion compensation (Direction 3: future work only unless team approves after core completion), unbounded cache expansion, adding future frames or ground truth to automatic inference decisions. Do not turn the project into an implementation of oVDA or StreamingVDE. Offline VDA may be used as an optional descriptive reference, never substituted for the streaming control.

## 2. Technical background — what everyone must understand

### 2.1 Depth and temporal consistency

Monocular depth estimation predicts a dense scalar map from RGB without requiring a second camera. Single-image depth models lack explicit temporal context, so successive plausible predictions can exhibit flicker, scale/shift drift, or inconsistent geometry. Correct temporal consistency is not identical depth over time: scene motion, camera movement and occlusion create legitimate changes. Relative inverse depth is not measured in meters; metric depth is a separate checkpoint/output convention. For our default relative model the evaluation must align predictions appropriately before comparing against metric ground truth.

Notation: `I_t` current RGB frame; `F_t` DINO features; `H_t` collection of temporal hidden-state tensors generated for a frame; `M_(t-1)` memory available before processing t; `Dhat_t = f_theta(I_t, M_(t-1))` conceptual depth prediction, `M_t = U(M_(t-1), H_t)` conceptual update. `theta` is frozen; `U` is the research target. These are project abstractions, not equations from VDA.

### 2.2 VDA paper (Chen et al., CVPR 2025; arXiv:2501.12375v4, 14 Oct 2026)

Read §3.1 and Figure 2 for architecture, §3.2 for training context, §3.3 and Figure 3 for the **offline** long-video scheme, §4.1 and supplementary §5 for evaluation, §4.3 for ablations, supplementary §3 for limitations, and supplementary §4/Figure 10 for temporal layers. Local PDF is the authoritative version for this project.

- Architecture: VDA uses the pretrained Depth Anything V2/DINOv2 encoder with four selected intermediate feature outputs, a DPT-style dense prediction head with Reassemble and Fusion blocks, and four temporal layers inserted at lower spatial resolutions. Reassemble reshapes/project/resizes ViT tokens into a multi-scale spatial representation; Fusion combines coarse and fine representations progressively; temporal attention exchanges information along time at each spatial feature location. This is not explicit physical point tracking. During original VDA training the encoder is frozen and head learned; during our inference both are frozen.
- Attention intuition: `softmax(Q K^T / sqrt(d_k)) V` combines available values according to query/key relevance. Temporal attention is applied over frame positions at a spatial location. Memory selection determines what context is available, not the learned attention weights themselves. Do not label arbitrary cached hidden states as KV tensors without inspecting the implementation.
- Training: Optical Flow Based Warping (OPW) penalizes discrepancies between spatially corresponding depths but can penalize legitimate depth changes. Stable Error (SE) compares predicted and true change magnitudes at warped correspondences. Temporal Gradient Matching (TGM, Eq. 3) instead compares magnitudes of aligned predicted and ground-truth depth changes at identical image coordinates, restricted to small ground-truth changes (threshold 0.05), avoiding optical-flow dependency. It is combined with spatial scale-and-shift-invariant supervision (Eq. 4). TGM is a training loss, not an automatic cache trigger or evaluation metric for our project. Its magnitude comparison alone does not enforce direction or spatial accuracy.
- Offline inference: the paper's long-video approach constructs length-32 clips (two historical keyframes, eight overlapping recent frames, 22 new frames after the initial clip), uses scale/shift alignment to prior predictions and blends overlapping depth maps. Keyframe sampling interval 12. The first frame is retained as a reference. This strategy uses clip-level input and output stitching, not our one-frame causal cache policy. No need to implement it. The paper's supplementary limitations explicitly leave streaming video inference as future work; the public implementation later exposes an experimental training-free streaming mode.
- Evaluation: §4.1 and supplementary §5 align predicted **video inverse depth** to GT inverse depth with a shared least-squares scale and shift, then convert to depth and compute metrics. AbsRel, delta1 and TAE are key metrics. TAE is based on bidirectional reprojection using known camera transformations, not simple same-pixel depth difference. The paper uses KITTI, ScanNet, Bonn, NYUv2 and Sintel for video evaluation; this is a menu of precedents, not a requirement to run all datasets.

### 2.2.1 Official streaming implementation — verified upstream reading, not team-fork inspection

Source inspected at https://raw.githubusercontent.com/DepthAnything/Video-Depth-Anything/main/video_depth_anything/video_depth_stream.py (public `main`; mutable, not pinned). The team baseline already pins official commit `4f5ae23172ba60fd7bc11ef671cca678842c7072`. A must verify the behavior described here against the pinned checkout and record the cache trace before relying on it. The public upstream snapshot exposes `VideoDepthAnything.forward_features`, `forward_depth`, and `infer_video_depth_one`. It extracts current features separately, then feeds current features plus concatenated cached states into the temporal head. Cache state includes `frame_cache_list`, `frame_id_list`, `id`, preprocessing transform, input/output dimensions, and a gap calculation. `INFER_LEN=32`, `OVERLAP=10`, `INTERP_LEN=8`, `gap=41` in that snapshot. The streaming runner is distinct from original offline inference.

- Initialization: first frame is processed without historical cache. Its cached-state list is replicated across 32 logical cache entries; repeated Python references are not necessarily 32 physical GPU allocations. Its frame IDs are likewise repeated. This provides the expected temporal context during warm-up. Treat stored state as read-only/immutable or ensure safe ownership; avoid in-place mutation of aliases.
- On later frames: `frame_cache_list[0:2] + frame_cache_list[-INFER_LEN+3:]` supplies 31 historical positions (2 oldest selected + 29 recent) to the head, plus current frame = 32 temporal positions. For each hidden-state index, selected tensors are concatenated along the temporal dimension. New hidden states are appended; after warm-up the entry at index 1 is evicted according to the gap condition. Index 0 persists. The underlying buffer is larger than the selected attention context; do not confuse number of stored entries with number of attended positions. Warm-up repeats IDs; use unique identities when deciding candidate eligibility. Do not conflate the offline overlap constants with stitching in streaming.
- Example after warm-up, zero-based current t=100: first anchor 0, older reference 59, recent 71–99, current 100 (derived from the public code; verify via trace). This is a conceptual example, not a measured result from the team fork.
- A must trace actual tensor count, shapes, dtype, device, layer meanings, temporal positions/positional encoding, insertion/eviction order, aliases, transform initialization and frame IDs. Check source of temporal head and its attention submodules, not just entry point. Determine safe replacement/reset without changing attention shape or position semantics. Context for predictions must be causal and bounded.
- Important: baseline must retain the original behavior exactly, including warm-up, ordering and positional semantics. A-only is intended to replace the persistent anchor, leaving the second older reference and recent-selection policy unchanged unless a team-approved reason requires otherwise. B resets all old-scene temporal memory, including both historical positions, recent buffer, and associated descriptors/candidates. After reset, the first frame of the new shot acts as its fixed anchor in B-only; in combined it is eligible for later adaptive replacement.

**Key distinction:** pooled encoder descriptors are used to *score* frames; full temporal hidden-state bundles are used to *condition* inference. They are different tensors. A candidate can only be selected if its correct cached-state bundle is still accessible (or an explicitly tested alternative is approved). Do not insert pooled descriptors into the head as memory.

## 3. Inline team proposal (replaces missing TEAM_PROPOSAL.md)

The following paraphrases the teammate's supplied directions and comparison table. No separate proposal file is required. Methods are hypotheses to test, not measured improvements.

| Direction | Proposed method | Target scenarios | Status |
|---|---|---|---|
| 1. Local Matching for Long-Term Reference Selection | Reuse DINO features; pool into a 4×4 grid; compare corresponding cells using cosine similarity; aggregate 16 scores with median. Replace long-term reference only if candidate consistently outperforms old reference. | Slow pans, moving into new regions, outdated first reference; isolated dynamic-object occlusions. | Primary, approved; A owns. |
| 2. Cache Reconstruction After Hard Cuts | Trigger reconstruction if similarities to multiple recent frames drop sharply together. First test resets at known cut points, then automatic detection. | First frames after a new shot, with recent cache still dominated by old scene. | Secondary, approved; B owns. |
| 3. Frame Selection After Motion Compensation | Establish coarse spatial correspondences before local matching for large camera turns. | Same object moves to different parts of image; fixed-grid matching becomes unreliable. | Deferred, not a required deliverable. |

Original comparison rationale: official fixed reference establishes control; periodic replacement with local scores and development-set matched update rate isolates adaptive timing; adaptive global pooling with same candidate pool and triggering structure isolates the value of regional features; adaptive median local scoring is the proposed method. Related references supplied by teammate are listed in §12. The image proposals are optional provenance if available; this transcription provides the operative content.

## 4. Hypotheses, component specifications and combined policy

### 4.1 Main hypothesis and research subquestions

**H-main:** A training-free memory policy that combines similarity-based long-term reference selection with scene-change-aware cache reconstruction will improve robustness of streaming VDA across gradual and abrupt scene changes while maintaining acceptable inference efficiency.

| ID | Testable hypothesis | Evidence needed |
|---|---|---|
| H1 | Adaptive local reference selection improves geometric accuracy and/or temporal stability during gradual changes compared with a fixed first-frame reference. | E1 vs E0 on continuous gradual-motion sequences; inspect drift and replacement events. |
| H2 | Removing obsolete temporal context at hard cuts improves post-cut accuracy and within-shot temporal stability/recovery. | E6 (oracle) vs E0; E2 vs E0, E2 vs E6 after cuts. |
| H3 | A and B are complementary: combined policy handles both change types without harming stable sequences disproportionately. | E0–E3 on all scenarios including mixed; evaluate interaction and failure cases. |
| H4 | Local descriptors preserve relevant spatial information and median reduces sensitivity to localized occlusion, outperforming global scoring where appropriate. | E1 vs E5 with matched candidate pools and trigger logic; optional local-mean ablation. |
| H5 | Adaptive timing is beneficial beyond merely replacing a reference periodically. | E1 vs E4 with comparable development-set update frequency. |

Negative results are valid. More similar references need not improve depth; replacing an anchor may introduce drift; a reset removes useful context and may cause a scale jump; fixed-grid local scores may confuse camera motion with scene change. Do not promise an improvement or optimize only on examples that favor the proposed method.

### 4.2 Component A — reference selection

**Agreed method:** reuse already computed DINO patch features (no second encoder pass). Select an intermediate layer or a justified combination; reshape patch tokens to their spatial lattice (exclude class token unless a separate experiment justifies it), pool each cell of a 4×4 grid to a C-dimensional descriptor, and normalize safely. A reasonable initial implementation is adaptive average pooling of the spatial tensor to 4×4, followed by L2 normalization, with epsilon for zero norm; A must verify shape/ordering for the actual encoder output. Record median convention for 16 values (standard midpoint of two middle values vs a library's lower median), use it consistently. Do not mix score conventions across methods.

For current frame t and historical frame r:

```math
s_j(t,r) = f_{t,j}^T f_{r,j} / (||f_{t,j}||_2 ||f_{r,j}||_2)
S_local(t,r) = median_{j=1..16} s_j(t,r)
```

Cosine similarity is in [-1,1]; it is not a probability. Median is robust to a minority of badly matching cells, not a guarantee of correct matches. Global baseline pools the same feature layer into a single descriptor before normalization; compare via cosine similarity. Avoid confusing average of per-cell cosine scores with cosine of globally pooled features.

**Proposed decision rule (A resolves):** choose a valid historical candidate `c* = argmax_c S(t,c)` from a bounded eligible pool; compare to active reference r. Require `S(t,c*) - S(t,r) > margin` for K observations, optionally with a minimum absolute similarity and a cooldown. Define whether the same candidate must win for K consecutive frames (recommended starting interpretation), what happens if it is evicted or changes identity, how ties are broken, and how age/scene membership are checked. If no valid candidate, retain. Current frame cannot be its own comparison candidate. Restrict candidate pool initially to unique IDs with valid states already in the cache; no unbounded history or extra full-state bank by default. If the chosen anchor also occupies a recent slot, explicitly define duplicate handling in the attention context and record any deviations from baseline. Preserve the original second reference and recent-cache scheduling as closely as possible; a dedicated persistent-anchor slot with separate bookkeeping may be safer than mutating index 0's identity in a way that breaks eviction. A decides with tests. Keep descriptors and hidden-state identity aligned on eviction/reset, including replicated warm-up positions.

**Required modes owned by A:** fixed (unchanged official policy), periodic (fixed interval, choose candidate via same local scores), global (adaptive with globally pooled features), local (adaptive median regional scores). Periodic interval calibrated on dev to approximate E1 update frequency; record actual counts on test. Global/local use same candidate eligibility, decision structure and comparable tuning budget; thresholds may need calibration for different score distributions, documented in advance. Avoid a biased comparison using different candidate pools. Optional local mean, alternate grid sizes, or no-anchor sliding window only after core experiments and explicit decisions.

**Acceptance tests:** identical/reflexive descriptors (nonzero norm), opposite/orthogonal vectors, zero vector handling, expected pooling shape and correct patch order; median robustness toy case and even-count convention; candidate age/identity/tie handling; persistence, margin, cooldown, no eligible candidate and eviction; no extra encoder pass; bounded descriptor memory; warm-up and long-stream state invariants; no future frame usage; reset invalidates pending selections; baseline outputs unchanged when disabled. Test anchor replacement using actual temporal-head tensors on GPU when feasible, not only mocks.

### 4.3 Component B — hard-cut detection/reconstruction

**Agreed method:** compare current descriptors against multiple recent, unique historical frames; a simultaneous sharp drop in similarity suggests a new shot. Reuse A's descriptor and score implementation rather than recomputing encoder features. Do not assume low similarity always means a cut (rapid camera motion, blur, lighting, occlusion can cause false positives).

**Stage 1: oracle reset.** Provide exact zero-based cut positions via dataset manifest or explicit sidecar, where a cut index is the first frame of the new shot. Reconstruct before its prediction if feasible. Oracle mode is diagnostic only and can use annotated cut times; label it as non-deployable ground-truth event information, not a causal automatic method. If a reset is harmful even when cut times are known, document that before investing in detector complexity. Oracle must not access depth ground truth during inference.

**Stage 2: automatic reset.** B defines bounded recent history m, score statistic, threshold, drop relative to a past baseline, number/proportion of agreeing comparisons, handling of warm-up/insufficient history, cooldown or refractory rule and threshold selection on development data. Possible starting statistic: median or fraction of `S_local(t,h)` below threshold over unique recent h; require a sharp decline relative to an explicitly defined preceding score history. Specify whether thresholds alone or a combined condition triggers. C supplies known-cut dev/test sequences and labels. B tests false positives on continuous fast turns, lighting changes and dynamic objects. Do not silently label threshold hits as verified scene cuts.

**Reset semantics:** B requests an engine-level reconstruction; B owns design and validation of reconstruction behavior and works with A on implementation placement. Recommended first implementation: reproduce the official first-frame path with the new shot's first frame, using current encoder features and no old temporal states; seed the temporal cache with the new frame's hidden states as the official initialization requires, then resume normal warm-up/scheduling using shot-relative state. Preserve global frame index and output order. Clear old cache, descriptors, reference candidates, histories, persistence counters and stale state; maintain separate scene generation IDs/counters; prevent cross-shot reuse. Do not simply clear a list and call the normal path that expects 31 cache entries. Preserve/revalidate transforms, resolution and device; document whether resolution changes are supported or rejected. Avoid running encoder twice or unnecessary head calls; count any extra inference in timing. No retrospective alteration of already emitted predictions. If reset is applied after current inference, log the exact effective frame and evaluate delay honestly; preferred same-frame reset.

**Acceptance tests:** oracle trigger exactly at specified new-shot index; no extra/missing/reordered predictions; no old-scene memory after reset; reset behavior equivalent to starting fresh on that shot under equivalent settings (where expected); global IDs monotonic; local warm-up and cache size valid; consecutive/nearby cuts, first frame, empty/short sequence, no-cut control, repeated cuts, cooldown and low-history behavior; detector toy sequences for abrupt/gradual/noisy changes; actual GPU smoke test; B-only preserves fixed reference within each shot; disabled mode identical to baseline. Log false alarms, missed cuts, and detection delay, not just accuracy.

### 4.4 Combined controller (A owns engine, B owns reset behavior, C verifies integration)

For each frame: preprocess and encode once → construct current descriptor → evaluate B using pre-update recent history → if reset is requested, reset/reinitialize before prediction and discard A's obsolete candidate/history state → else evaluate A and apply any valid anchor replacement before attention → run temporal head with selected states (or fresh first-frame path) → append new state, synchronize metadata/eviction → emit raw depth and telemetry. Initialization of the first global frame is ordinary startup, not a detected cut.

| Cut policy requests reset | A requests replacement | Controller action |
|---|---|---|
| No | No | Retain |
| No | Yes | Replace anchor only |
| Yes | No | Reset/reconstruct |
| Yes | Yes | Reset wins; cancel replacement and clear pending state |

One shared controller is the only authority that applies cache changes; policies return decisions or call explicit controlled interfaces rather than independently mutating tensors. A and B must agree on precise sequencing, particularly score histories vs current descriptor insertion, same-frame reset, post-reset initialization, frame ID mapping and warm-up. Log what was requested vs actually applied. Policies are independently configurable; when both disabled, engine preserves official behavior. This priority rule is approved; exact interface is to be finalized by A with B and C.

## 5. Repository setup, ownership, shared interface and configuration

### 5.1 Setup and upstream preservation (A)

Develop in the team repository. Its inspected base is `2d1c33e02d4e69c25b6cd4c7d5ce1e6483dbc5dc`. The tracked code invokes a separate official checkout at `upstream/`, prepared at `4f5ae23172ba60fd7bc11ef671cca678842c7072`. Keep that checkout clean for reference runs. Put the team adapter and policies in the tracked `adaptive_memory/` area. If direct upstream changes become necessary, coordinate a versioned patch and a separate modified checkout. Record the team and upstream SHAs for every comparison and preserve upstream license and attribution. See [D01](development/DECISIONS.md) and the [setup commands](context_files/ENVIRONMENT.md).

Consult the actual upstream README, dependency requirements and checkpoint download instructions at the pinned revision. Candidate setup: Python virtual environment/conda, compatible CUDA-enabled PyTorch/torchvision, repository requirements, official relative VDA Small (`vits`) checkpoint, CUDA inference, nominal input size 518 with official aspect-ratio handling, original preprocessing and precision. All are subject to actual environment verification; no exact package version or GPU is assumed. Use Small initially, Base only if feasible and as separately identified experimental stratum. Do not substitute randomly initialized or different checkpoint models. Record checkpoint filename, provenance, model variant and SHA-256; don't commit weights or secrets. `run_streaming.py`, `video_depth_anything/video_depth_stream.py`, `video_depth_anything/dpt_temporal.py`, and `benchmark/` are paths relative to the prepared upstream checkout. Verify CLI options via actual source/`--help` before issuing commands. Run an untouched baseline smoke test on a short video, save raw numerical predictions and relevant metadata for regression. If no GPU is available to A, use safe CPU/unit checks where supported and mark GPU parity pending; C verifies on actual testing GPU before final experiments.

**A maintains [ENVIRONMENT.md](context_files/ENVIRONMENT.md)** with repeatable clone/setup/checkpoint/run/test commands, package versions/lock or `pip freeze`, Python, OS, CUDA/PyTorch/driver compatibility and expected directory layout. Include A's environment and how C should append a separate test environment record or link. Capture actual output of safe probes such as `nvidia-smi`, `python --version`, PyTorch CUDA availability and device names when available; never claim GPU success without executing. Commands must be usable by teammates and must not include credentials or machine-specific private absolute paths. If installing dependencies, obtain consent as appropriate; avoid modifying global environment unnecessarily.

### 5.2 Repository layout and work areas

The onboarding scaffold defines these work areas. Bracketed notes distinguish future deliverables and machine-local assets from files a fresh checkout contains.

```text
vda-streaming-depth/
  AGENTS.md, PROJECT_CONTEXT.md, README.md
  context_files/
    ENVIRONMENT.md, BASELINES.md
    academic/, Papers/, lectures/
    DATASET_MANIFEST.md                [C creates after the environment gate]
  experiments/                        official baseline and archived studies
  references/                         existing bibliography
  adaptive_memory/                    A's engine and reference policies, B's cut/reset logic
  configs/                            A owns schema, C freezes experimental settings
  scripts/                            A's E0 parity replay; C experiment runner [planned]
  evaluation/                         C's loaders, metrics and readers [planned]
  tests/                              saved baseline checks, then component and integration tests
  development/
    STATUS.md, INTERFACE_CONTRACT.md, DECISIONS.md
    EXPERIMENT_PROTOCOL.md            [C creates after the environment gate]
    member_A/, member_B/, member_C/   each has HANDOFF.md and sessions/
  upstream/video_depth_anything/      [local after official source setup]
  upstream/checkpoints/               [local weights]
  data/                               [local datasets]
  runs/                               [local historical reproductions]
  outputs/                            [local team experiment runs, §8]
```

Under `adaptive_memory/`, A's `upstream.py` loads pinned VDA-S, `controller.py` owns streaming state, and `descriptors.py` implements local and global matching. The [interface contract](development/INTERFACE_CONTRACT.md) gives callable signatures and evidence. `scripts/check_streaming_parity.py` runs an independent reference replay. Reference-selection policy and B's detector modules remain planned. Keep the old runners in place for reproduction. The old parallel A/B/C labels denote three second-reference methods. §3 contains the proposal and §12 the reference index.

### 5.3 Shared interface contract (A maintains, B/C review)

Contract 0.2 exposes `StreamingEngine.step(rgb)`, raw inverse depth and ordered IDs. B may supply a retry-safe `CutPolicy.decide(frame_index, current, history)` that returns a same-frame reset request. Descriptors use the last VDA-S patch output, float32 pooling and the midpoint median. D05–D06 describe ownership and verification. The table below defines the full target, including operations still under development. [Callable interface](development/INTERFACE_CONTRACT.md)

| Interface / field | Meaning and invariant |
|---|---|
| Frame input | RGB layout, dtype, range, dimensions, preprocessing documented; deterministic per run. |
| Frame identity | Zero-based global stream index, sequence ID, scene-generation ID, optional timestamp/source frame ID; global index never resets at a hard cut. |
| Current encoder output | Actual DINO feature tensors + patch grid info; available before head; no second encoder pass for policies. |
| Descriptor | Pooled global vector and/or 16 regional vectors; shape, normalization, epsilon, dtype/device and median convention documented. |
| Cache entry | Identity + complete temporal-state bundle + corresponding descriptor or lookup; validated shape and scene ownership. |
| Memory snapshot | Read-only active anchor, other historical reference, recent unique IDs, selected attention positions, candidates and relevant counters; distinguish logical slots from unique entries. |
| Reference policy decision | Retain or replace with candidate ID; score(s), rationale and pending state; no stale candidate at application. |
| Cut policy decision | No reset or reset request; score/history/threshold evidence, oracle vs automatic, requested effective frame. |
| Controller operations | Initialize stream, reset shot, replace anchor, select/concatenate head context, append/evict/sync metadata. Centralizes precedence and invariants. |
| Output | One raw depth/inverse-depth map per input frame plus stable identity and optional visualization/telemetry; explicit representation and shape. |
| Profiling / events | Configurable low-overhead hooks; standard schema C consumes; no depth ground truth in decision objects. |

Contract must specify head tensor dimensions, temporal axis, attention context length, position embeddings, cache lifetime and ownership/aliasing, precision/device, shot/global counters, candidate identity/eviction, ordering before/after head, first-frame/reset initialization, error behavior, telemetry and config validation. All owners agree on required public APIs and acceptance tests. Version contract changes; identify dependent code and provide migration or compatibility. No interface change without coordination. A owns code around the upstream encoder/head and validates parity before A/B modifications are merged.

### 5.4 Configurable modes

The current E0 entry is `python -m scripts.check_streaming_parity --output outputs/e0-parity-001`. It defaults to 48 deterministic RGB frames at input size 518 and records both raw replays. Use the same streaming entry point for subsequent independently switchable policies. The following YAML is the target experiment configuration. Unresolved parameters need development calibration before experimental execution.

```yaml
model:
  encoder: vits
  depth_type: relative
  checkpoint: null            # official path/hash supplied by A/C
  input_size: 518
  precision: null             # match upstream baseline initially; freeze by protocol
memory:
  reference_policy: local     # fixed | periodic | global | local
  cut_policy: automatic       # disabled | oracle | automatic
reference_selection:
  feature_layer: null
  grid_size: 4
  pooling: average
  aggregation: median
  candidate_pool: existing_cache
  candidate_min_age: null
  improvement_margin: null
  persistence_frames: null
  cooldown_frames: null
  periodic_interval: null
hard_cut_detection:
  history_size: null
  similarity_threshold: null
  drop_threshold: null
  agreement_rule: null
  cooldown_frames: null
  oracle_cut_file: null
outputs:
  save_raw_depth: true
  log_memory_events: true
  profile_latency: true
  profile_vram: true
```

Baseline mode `fixed + disabled` must reproduce official behavior; scoring computation should be bypassed if neither policy needs it, unless an explicitly separate instrumentation run is requested. Do not bias timing by forcing baseline to perform unnecessary scoring. A defines documented invocation for all main/ablation configurations. C saves fully resolved configs, not only overrides. A/B supply parameter ranges/defaults with evidence from dev experiments; C freezes final config prior to test. Never fill null thresholds with undocumented arbitrary values.

## 6. Experiment matrix and baseline definitions

A maintains [BASELINES.md](context_files/BASELINES.md). For each available mode, record the upstream and team revisions, checkpoint, command, policy behavior, invariant tests, limitations and output format. C reviews and incorporates it into `development/EXPERIMENT_PROTOCOL.md`. Main experiment is a 2×2 factorial design (A on/off, B on/off), not simply control vs combined.

| ID | Reference policy | Cut policy | Purpose / expected benefit |
|---|---|---|---|
| E0 | fixed | disabled | Official streaming control. Validate refactored baseline against untouched upstream on same input. |
| E1 | local | disabled | Direction 1 only; gradual adaptation. |
| E2 | fixed | automatic | Direction 2 only; fixed first frame **per shot** after reset, not permanent global anchor. |
| E3 | local | automatic | Combined proposed system; gradual + abrupt robustness. |
| E4 | periodic | disabled | Adaptive timing control; local scoring, interval tuned on dev to approximate E1 update frequency. |
| E5 | global | disabled | Spatial scoring control; same candidate pool/trigger structure as E1; documented comparable calibration. |
| E6 | fixed | oracle | Known cut positions; diagnostic isolation of reset value from detector performance. |
| E7 (optional) | no persistent anchor / bounded sliding window | disabled | Tests whether sophisticated selection is needed at all; keep attention capacity comparable, document selection semantics. |

E0–E3 mandatory core modes. E4–E6 planned supporting ablations; prioritize E6 early before automatic detector complexity, then E4/E5 as resources allow; report omitted runs and why rather than fabricate. E7, local-mean comparison, grid sensitivity and combined oracle are optional, not reasons to delay core results. E0 vs E1 tests replacing reference; E0 vs E6 tests reset with known cuts; E0 vs E2 tests practical reset; E2 vs E6 tests detection cost; E1 vs E4 tests adaptive timing; E1 vs E5 tests local vs global scoring; E3 vs E1 and E3 vs E2 assess additional benefit/interaction; E3 vs E0 assesses whole system. Do not report only best examples or aggregated scores without scenario breakdown. Matching periodic update frequency is approximate and measured, not enforced using future/test knowledge.

## 7. Dataset selection, evaluation protocol and scientific controls (C)

C starts only after §0.1 GPU environment response. C owns dataset access, manifest, loaders, experiment protocol, metric verification, profiling and final comparisons, in consultation with A/B. Start small enough to fit GPU/time budget; use actual evidence from a short pilot to estimate feasibility. ScanNet is specifically suggested by Track 2; VDA also evaluates KITTI, Bonn, NYUv2 and Sintel. Prefer RGB-D sequences with synchronized valid depth and, for TAE, camera poses/intrinsics. ScanNet access/terms, storage, and sequence extraction must be checked before committing. Choose feasible alternatives if access or poses are missing; document why. Self-captured/ordinary edited RGB videos are useful qualitative demos but cannot support GT-based metrics without actual GT. Do not use another monocular network's predictions as ground truth without explicitly labeling them pseudo-labels and separating the analysis.

### 7.1 Dataset manifest and split

C creates `context_files/DATASET_MANIFEST.md` and a machine-readable manifest (JSON/YAML/CSV) with dataset version/source, access/license instructions, stable sequence IDs, paths relative to a configurable dataset root, GT units/representation and masks, RGB/depth/pose/intrinsics alignment, timestamp/source frame mapping, selected range, sampling rate, effective FPS, resolution, scenario tags, development vs held-out test assignment, and known-cut indices/shot boundaries. Store hashes or file list where feasible. No credentials or personal local paths. Provide exact preprocessing/loader commands and small smoke-test sequences. Split by underlying scene/sequence (not randomly by individual frames from same clip); avoid sharing constituent shots between dev and held-out composites. Freeze split before tuning; if a test set has been used to tune, label it development and create an untouched test set where feasible. Do not choose held-out examples based on proposed-method wins. Frame index means index in the *processed* stream after sampling; map source indices explicitly.

Required scenario coverage: stable/continuous (no unnecessary switches/resets), gradual pan/movement into a new region (H1), long continuous trajectory (drift), abrupt cuts (H2), mixed changes (H3); include dynamic occlusion, fast turns and illumination changes as challenge/negative cases when feasible. For quantitative hard cuts, concatenate distinct RGB-D shots with consistent input geometry, retain corresponding GT and per-shot camera metadata, label first frame of each new shot. Cuts are artificial but controlled; disclose their construction, and add real edited qualitative examples if available. Do not assume continuity across unrelated cameras or scenes. Use same input frames for E0–E6 comparisons on relevant subsets. All variants must process causal input in identical order.

### 7.2 Ground-truth alignment and metrics

Use raw numeric output, never colorized MP4 values. Verify whether the selected model outputs relative inverse depth or metric depth; document convention from code and checkpoint. For relative VDA follow paper §4.1/supplementary §5: solve a single scale `a` and shift `b` by least squares across valid pixels of the whole continuous video in inverse-depth space, then convert aligned inverse depth to metric depth using a documented positive clamp/validity/range convention matching benchmark implementation. Do not fit separate transforms to individual frames for main metrics; that would hide temporal drift. Use identical masks, units, resizing/interpolation, depth clipping and aggregation for all variants. Ground truth and future frames may be used **only in offline evaluation** (and cut annotation in oracle mode), never to guide automatic memory decisions. Validate metric implementation against upstream benchmark or hand-calculated toy cases; do not assume all benchmark scripts already exist.

For composites of unrelated shots: predefine both (i) per-shot shared alignment to evaluate within-shot accuracy/stability and post-cut recovery, and (ii) a whole-composite shared alignment or anchor-scale diagnostic if GT units and convention permit, to reveal reset-induced scale discontinuity. Report separately and explain that unrelated shots need not have shared geometry; per-shot fits can conceal global scale changes. Use consistent fitting granularity across methods and never compare TAE across a cut. If claiming improved cross-shot absolute calibration, use a metric checkpoint or a defensible metric reference, not color consistency. For continuous sequences retain one fit across entire sequence. Log alignment coefficients, sample counts, invalid/clipped output statistics and fitting failures; do not silently drop problematic predictions.

| Metric | Definition / requirements | Desired trend |
|---|---|---|
| AbsRel | Mean over valid pixels of `abs(Dhat-Dgt)/Dgt`; metric depths after prescribed alignment. | Lower |
| delta1 | Fraction of valid pixels with `max(Dhat/Dgt,Dgt/Dhat) < 1.25` (use validated benchmark convention). | Higher |
| TAE | VDA supplementary Eq. 5: mean of forward and backward adjacent-frame reprojection AbsRel, using camera intrinsics/relative transforms and valid projection/visibility masks. Requires valid geometry and pose conventions. | Lower |
| Latency | Synchronized GPU inference latency per frame; separate steady-state, startup and reset; also end-to-end time including policy work. | Lower |
| FPS | Frames / elapsed time for explicitly defined inference or end-to-end measurement boundary. | Higher |
| Peak VRAM | Peak allocated and reserved GPU memory as supported, including scoring/candidates and cache; distinguish GPU memory from CPU RSS and logical slots. | Lower or acceptably bounded |
| Reference events | Count/rate, candidate age, score margin, time since anchor update, update-induced error changes. | Appropriate frequency, not necessarily minimum |
| Cut detection | Precision/recall/F1, FP rate, missed cuts, signed/absolute detection delay using predeclared matching tolerance and one-to-one event matching. | High precision/recall, low delay |
| Post-cut recovery | Depth error on first K frames, fixed windows (e.g. 1/5/10/30 frames as proposed), predeclared recovery threshold/criterion; report censored cases if never recovers. | Smaller post-cut error, faster recovery |
| Drift / stability | Video-aligned error over time; optional time-window alignment coefficients and pre/post update jumps as separate diagnostics. | Lower undesirable drift |

TAE is not temporal absolute difference or TGM loss. If TAE cannot be computed (no poses/intrinsics, invalid geometry), state N/A and reason; use a separately named validated stability proxy only if necessary, not mislabelled TAE. Camera-motion/dynamic-object/occlusion handling affects reprojection metrics; document limitations. For visual inspection, use consistent colormap/range per sequence/method comparison, not independent frame normalization that hides flicker. Quantitative metrics must not depend on visualization.

### 7.3 Fairness, statistics, timing and reproducibility

Hold fixed across compared variants: checkpoint/hash, model size, input preprocessing/resolution, frame sampling, precision, device, attention context capacity, data/masks, alignment, software revision, profiling boundary and experiment conditions. Keep original frame outputs count/order, no future context. Seed any stochastic operations and document determinism limits. Measure refactored baseline parity on same environment and inputs (raw output arrays, shape/order, max/mean error; tolerance justified by precision/backend; also compare cache ID traces). A verifies before adding policies; C reruns parity on evaluation GPU and integrated revision. Baseline vs untouched is a regression gate, not the scientific E0–E3 comparison itself. Do not alter baseline to improve it.

Use a common development-set calibration budget for thresholds, choose before held-out runs, log selection objective and candidate settings. Record actual update frequencies and resets on dev/test. Use paired per-sequence comparisons and report number of sequences, valid pixels and frames; report aggregate (state macro vs micro weighting), per-scenario/per-sequence results, paired differences, spread/uncertainty if feasible. Frames within a video are correlated; do not treat them as independent samples for statistical significance. If sample count is small, report descriptive results without exaggerated significance. Predeclare primary metrics and overhead budget after pilot on C's hardware, not post hoc after seeing favorable tests. No predetermined improvement percentage required. Ideal result: lower errors and TAE under intended changes, no substantial harm on stable sequences, low overhead; mixed/negative outcomes are informative.

Profile GPU using CUDA events or synchronized timers with appropriate synchronization around measured work; specify warm-up, number of repeats, allocation reset, batch/frame semantics, whether preprocessing/transfers/output saving are included. Distinguish total latency vs neural inference vs policy overhead; include reset cost and p50/p95 or comparable spread. Do not include video disk writes in one mode but exclude them in another; run instrumented accuracy and standardized timing passes separately if necessary. Record GPU model/VRAM/driver, Python, PyTorch/CUDA, OS, checkpoint, git SHA and config hash. Ensure measurements under comparable GPU load and avoid stale allocations between methods (fresh process if appropriate). No CPU-only timing as a substitute for GPU comparison. C may use bounded chunked disk storage for raw arrays rather than buffering full streams in RAM.

## 8. Output contract and experimental evidence

A exposes raw predictions and policy telemetry; B contributes detector/reset events; C owns evaluation and common artifact format. C proposes schema early (after environment gate), A integrates it before final component testing. A run must be reproducible without relying on console screenshots. Use one unique run ID per execution, including repeats of the same E-mode. Store the experiment ID in run_metadata.json. Keep that file and the resolved config at the run root for all sequences. D03 records this path convention. The following is a minimum logical schema; C may choose chunked files instead of NPZ for large arrays, record actual convention and make all methods use the same reader.

```text
outputs/<run_id>/
  config.yaml                 # resolved config, not just overrides
  run_metadata.json            # mode, git SHA, checkpoint SHA, environment, input manifest hash
  <sequence_id>/
    predictions.npz           # or chunked raw arrays, representation and frame IDs recorded
    frame_metrics.csv         # generated by evaluator, not inference policy
    memory_events.jsonl       # sparse update/reset/error records
    frame_telemetry.csv       # optional per-frame IDs, scores, timings, cache stats
    summary_metrics.json      # valid counts, metrics, alignment, overhead
    depth_visualization.mp4   # optional qualitative artifact, fixed visualization protocol
  aggregate_metrics.csv       # per-sequence and scenario rows, plus aggregate
```

Required identity metadata: unique run ID, experiment ID E0–E7, sequence ID, processed frame index, source frame index/timestamp, scene/shot ID (annotated shot IDs for evaluation separate from detector-assigned generation), global input shape and output representation. Distinguish missing data from 0; document schema version and units. Preserve failure logs with traceback/error context, partial-run status and counts; never silently compare incomplete runs with complete runs. Use stable ordering and avoid overwriting existing run directories. C should be able to load a run without importing policy implementations.

Illustrative event schema (not measured values):

```json
{"schema_version":1,"frame":184,"scene_generation":0,"event":"reference_replacement","old_reference":0,"new_reference":142,"old_similarity":0.42,"new_similarity":0.87,"reason":"persistent_similarity_improvement","applied":true}
{"schema_version":1,"frame":310,"effective_frame":310,"event":"cache_reset","policy":"automatic","recent_ids":[307,308,309],"recent_similarity_scores":[0.18,0.21,0.16],"reason":"hard_cut_rule","applied":true,"new_scene_generation":1}
```

Also log active anchor ID/age, candidate IDs/eligibility and winning scores (at least around events), cache logical and unique counts, reset/replacement cancellations, detector history summary, timing and VRAM where practical. Keep high-volume instrumentation configurable, not a requirement for every timing run. C supplies readers and schema checks, documents required vs optional columns. Record failures/aborted runs explicitly. A/B never read ground-truth metrics to decide during automatic streaming.

C's final evidence package: comparison table E0–E3 (plus E4–E6 where run); results split by stable/gradual/hard-cut/mixed scenarios; per-sequence raw summaries; plots of aligned depth error and anchor/reset events over time; post-cut error/recovery curves; detection confusion and delay statistics; performance table latency/FPS/VRAM; qualitative RGB/depth panels with fixed visualization convention; representative successes **and failures**; explanation of what results support/contradict each hypothesis; exact reproduction commands and config/commit hashes. Report missing TAE or other unavailable metrics honestly with limitations. Do not invent data, extrapolate unmeasured hardware performance, or claim statistical significance without evidence.

## 9. Work division, dependencies and acceptance criteria

### Member A — shared engine, baseline and Component A

A is the architecture owner; deliver an early interface and runnable baseline so B and C do not wait for the full local-matching implementation. A should not implement B's detector or C's evaluation wholesale. Responsibilities:

| Stage | Deliverable / acceptance evidence |
|---|---|
| A1 | Confirm the two recorded revisions, verify the pinned setup on A's system and extend `context_files/ENVIRONMENT.md` with observed commands, versions and hardware limitations. |
| A2 | Trace official streaming cache and positional encoding; short baseline smoke test and raw outputs/cache trace. Establish baseline regression tests/tolerance and exact original execution command. |
| A3 | Review the existing onboarding scaffold with B/C. Complete the contract with actual API, config and event schemas, indicate supported execution modes and publish A's verified handoff. |
| A4 | Refactor to one shared engine supporting independently configurable A/B policies, retain/replace/reset controller hooks, standardized raw output. Verify `fixed+disabled` parity against untouched original before implementing adaptive policy; if unavailable document actual blockers and C's required parity check. |
| A5 | Implement shared DINO descriptor pooling and similarity; candidate identity/state linkage, bounded retention, fixed/global/local/periodic reference policies; persistence and cooldown behavior. Test correctness and cache invariants. |
| A6 | Maintain `context_files/BASELINES.md` with E0/E1/E4/E5 commands and parity evidence as available. Add B's E2/E6 and combined E3 commands after integration. |
| A7 | Integrate B's reset hook through central controller (B supplies logic), verify reset precedence and invalidation, shared telemetry and all core modes runnable. Coordinate with C on final configuration and freeze. |

A final deliverables: reusable engine, preserved official baseline, local/reference ablation policies, config and tests, environment and baselines docs, contract, logs and actionable handoff. If A cannot test a GPU path, mark unverified and give C specific reproduction command, expected invariants and diagnostic output. A is responsible for engine changes required to expose B's operations; B is responsible for reset behavior correctness. Neither should silently implement the other's full task.

### Member B — Component B: scene cuts and cache reconstruction

B may study pinned upstream reset logic, design detector and unit tests while A scaffolds; must use shared interface before integration. Responsibilities:

| Stage | Deliverable / acceptance evidence |
|---|---|
| B1 | Read A's initial contract and upstream warm-up/cache implementation; identify reset prerequisites and agree interfaces; coordinate with C on cut labels/dev scenarios. |
| B2 | Implement oracle reset policy with exact cut-index convention and safe new-shot cache reconstruction. Test reset vs fresh shot, no old-scene entries, global ID preservation, exact one-frame output. |
| B3 | Run oracle diagnostic smoke test; coordinate with C to compare E6 vs E0 before investing in automatic rule. Report negative result if no benefit. |
| B4 | Implement automatic multi-history similarity detector using A's descriptors/scoring, documented thresholds/drop/agreement/cooldown, bounded history and reset invalidation. |
| B5 | Test known cut and continuous false-positive cases, short histories, rapid consecutive cuts, resets before head, warm-up; expose config and event metadata. |
| B6 | Integrate with A's controller, validate B-only and combined behaviors, document all reset state changes, effective frame and limitations; hand off exact commands/events/threshold semantics to C. |

B final deliverables: oracle/automatic/disabled detector, reconstruction behavior, tests, actual integration instructions, parameter definitions/ranges and telemetry, logs/handoff. B should not redesign shared engine or use an extra encoder without approved change. No need to build motion compensation.

### Member C — integration, reproducibility and experimental evaluation

**Before ANY work, ask human C about GPU testing environment and wait (§0.1).** Once answered, C can start before A/B complete. C must not simply receive the final system and invent metrics afterwards.

| Stage | Deliverable / acceptance evidence |
|---|---|
| C0 | Mandatory human GPU environment response; verify environment, resource/access constraints, record actual details alongside A's setup instructions. |
| C1 | Select feasible RGB-D sequences and develop/test split, scenario coverage, annotated controlled hard cuts; create `context_files/DATASET_MANIFEST.md` and machine-readable manifest. |
| C2 | Define `development/EXPERIMENT_PROTOCOL.md`, output schema and primary/secondary metrics, alignment/TAE requirements, timing and overhead budget, calibration rules; review with A/B. |
| C3 | Implement/adapt dataset loaders, metric and telemetry readers, tests using known toy depths/poses, evaluation runner and artifacts; verify baseline raw output compatibility. |
| C4 | Execute original official baseline and refactored baseline parity on actual GPU; record initial error/consistency/performance traces, identify target failure cases. |
| C5 | Coordinate oracle reset pilot and threshold development with B; periodic/global/local calibration with A; freeze configs, splits, source revision, checkpoint and measurement protocol before held-out tests. |
| C6 | Verify all four core modes run with correct flags, same preprocessing and comparable outputs; integration tests for reset precedence, no stale references, output counts/IDs. Work with A/B to fix owned issues, do not silently patch science/algorithm differences. |
| C7 | Run E0–E3 on agreed evaluation sequences, E4–E6 supporting ablations as feasible; quantify accuracy, stability, latency/FPS, VRAM, events, recovery and false positives. Record every actual command/config/revision, failures and missing runs. |
| C8 | Generate reproducible tables/plots/qualitative evidence and per-hypothesis interpretation, limitations, and report-ready summaries. Handoff how to reproduce from clean checkout and data manifest. |

C final deliverables: GPU environment record, data manifest, experiment protocol, benchmark/evaluation code and tests, core/ablation results, comparisons and failure analysis. C owns evidence, not unilateral redesign of A/B. If evaluation resources are insufficient, use smaller model/sequence scope consistently across all variants, record limitations and keep the main four-mode comparison intact where feasible.

### 9.1 Dependency gates and parallel execution

- Gate M1 (A): baseline reference + interface scaffold + setup + shared docs available. C can plan datasets/metrics immediately after environment gate; B can investigate original reset/tests. B/C integrate against versioned interface only after M1.
- Gate M2 (A): refactored baseline parity and shared descriptors/controller/config; A implements local variants, B oracle/automatic independently using agreed contract, C validates data/metrics and initial baseline.
- Gate M3 (B/C): oracle reset verified technically; C runs oracle pilot. A/B independent module tests pass or unresolved cases documented. Do not wait for entire combined system to learn whether reset is worthwhile.
- Gate M4 (A/B/C): four principal modes execute, integrated state/telemetry tests, baseline parity rechecked, config and split freeze. Any later changes invalidate affected results; rerun and record revision.
- Gate M5 (C): controlled core experiments and feasible ablations completed, output checks and analysis. A/B review failure cases and implementation provenance.
- Gate M6 (all): final report and reproducibility material. A explains framework and Direction 1, B explains Direction 2, C provides results; agree final narrative/limitations; submit through iSpace.

Proposed calendar (adapt based on actual progress; not a guarantee): Dec 3–4 foundation/contract and C environment/data setup; Dec 5–8 parallel modules and oracle/metric tests; Dec 9–10 integration, baseline parity and feature/config freeze; Dec 10–12 final GPU experiments; Dec 12–14 interpretation and report; Dec 15 submission buffer. If time is constrained, drop optional E7/grid/motion extensions first, then explicitly limit supporting ablations before sacrificing E0–E3 and credible analysis. Preserve oracle test when possible. No pressure to manufacture positive findings. A/C must surface compute or dataset blockers early.

## 10. Git workflow and documentation protocol

### 10.1 Version control and file ownership

Use `vda-streaming-depth-ABCready` as the intended integration branch. Once the scaffold is shared, branch from its published revision listed in [STATUS.md](development/STATUS.md). Suggested member branches include `feature/A-framework`, `feature/B-hard-cut` and `feature/C-evaluation`. A first lands the contract/scaffold through agreed review, then B/C branch from that revision or coordinate a rebase. Keep commits focused by component; proposed commit prefix `A:`, `B:`, `C:` plus purpose. Review affected shared contracts before merging; C coordinates integrated experiment revision. Do not assume remote access or permissions; if repository is private, team must supply authorized access via normal Git credentials. Never store credentials/tokens in docs or logs. No force pushes, branch deletes, destructive resets, pushes or merges without human authorization. Inspect dirty worktree; never discard or overwrite uncommitted teammate changes. Prefer separate branches/worktrees to avoid conflicts. If cross-owner change is required, record request, coordinate before editing and describe in handoff. Avoid duplicated or conflicting shared-doc edits; A coordinates STATUS/DECISIONS; C owns EXPERIMENT_PROTOCOL; each member owns their own logs and handoff. Do not update upstream pinned baseline silently. Record actual code revision used for each experiment; feature freeze prior to final runs.

### 10.2 Shared documents and bootstrap responsibilities

| Document | Owner | Purpose |
|---|---|---|
| `PROJECT_CONTEXT.md` | Team (this file) | Stable research scope, hypotheses and coordination contract. Proposal and references embedded. |
| `AGENTS.md` | A | Short repository-root entry: read this file, role gate (especially C), status/contract/handoffs, session-end obligations. Not a substitute for explicit startup prompt. |
| `development/STATUS.md` | A coordinates all owners | Dated milestones, status by owner, branch/SHA, blockers/dependencies and next handoff. |
| `development/INTERFACE_CONTRACT.md` | A, B/C review | Current API/schema version and actual integration specifications, invariants, config and tests. |
| `development/DECISIONS.md` | A scaffolds; all propose dated entries | Decisions with owner, status, rationale, alternatives, affected files/roles, revision. Mark proposed/approved/implemented/verified distinctly. |
| `development/EXPERIMENT_PROTOCOL.md` | C (after environment gate), A/B review | Dataset split, controls, calibration, metrics, alignment, timing, schema, freeze/reproduction requirements. |
| `context_files/ENVIRONMENT.md` | A maintains, C adds or links the testing environment | Verified setup and actual versions/commands, separate dev/test hardware. |
| `context_files/BASELINES.md` | A maintains, C reviews, B contributes | Exact modes, invocations and parity evidence. |
| `context_files/DATASET_MANIFEST.md` | C generates | Data source/access, split, frame IDs, GT/poses, cut labels and loader. |
| `development/member_X/HANDOFF.md` | X only | Latest cumulative actionable state for subsequent agent and teammates. |
| `development/member_X/sessions/<date>_<unique-id>.md` | X only | Append-only factual session record; create new file each session. |

The repository setup supplied the shared onboarding documents, setup/baseline guides and initial member briefs. Each member owns their subsequent handoff updates and session logs. C creates the evaluation protocol and dataset manifests after the environment gate. For architecture, entry-point or layout changes, record the decision, rationale, affected owners and verification in `development/DECISIONS.md`. Update the affected context sections, interface contract, status, and onboarding instructions in the same change. Identify any action needed in the affected members' handoffs through their owners.

### 10.3 Session log template — one new file per substantive session

Use a unique name such as `2026-12-03_A_001.md` to avoid collisions; check existing names. Record factual engineering actions and reasoning summaries, not private chain-of-thought or credentials. If interrupted, log partial progress and what is not verified when possible.

```markdown
# Session <date>_<role>_<id>
- Member / assigned milestone:
- Date/time and timezone:
- Branch / starting SHA / ending SHA (or uncommitted status):
- Environment used (link to ENVIRONMENT; GPU/CPU):
- Context and dependency handoffs read:

## Objectives and acceptance criteria
## Step log (chronological; actions, affected files, concise rationale, result)
## Files created/modified/deleted (paths, purpose, ownership)
## Commands executed (safe reproduction commands, no secrets)
## Tests and actual results (pass/fail/not run, evidence/output locations)
## Decisions and deviations (link to shared decision if applicable)
## Integration effects (API/config/schema changes, impacted members)
## Blockers, limitations and unresolved issues
## Next steps / dependent owner / expected handoff
```

### 10.4 Handoff template — update cumulative document after each session

```markdown
# Member <A/B/C> HANDOFF
- Last updated (date/time/timezone):
- Branch / commit / uncommitted changes:
- Milestone status: proposed / in progress / implemented / verified / blocked
- Latest session log:

## Completed functionality and verification status
## Current architecture and files (paths/entry points; what each does)
## Public interfaces (exact signatures, inputs/outputs, shapes/dtypes/device)
## Config parameters (actual defaults, semantics, unresolved values)
## Setup and reproduction commands (including required artifacts)
## Tests run and observed results (what was NOT tested)
## Integration instructions for A/B/C (dependencies, effective cache behavior, event schema)
## Known limitations, errors, performance concerns and breaking changes
## Outstanding decisions/dependencies (owner, blocker, action needed)
## Next concrete steps (ordered; acceptance criteria)
```

Handoffs must be self-contained enough that a fresh agent can use actual implementation without reading all session logs. A's handoff includes how B accesses descriptors/history and requests reset; B's includes oracle input format, automatic trigger, reset semantics and enable flags; C's includes GPU/dataset setup, exact experiment commands, outputs and reproducibility. All must identify exact revision, distinguish code present from tests passed, and communicate dependencies to impacted owners. Do not overwrite historical session logs. If no files were changed but a substantive investigation or attempted test occurred, log that honestly.

### 10.5 Definition of done / session close

For any component: scope satisfied, relevant unit tests executed where possible, interfaces documented, baseline disabled mode unchanged, invariants and error paths checked, no leaked future/GT information, resource implications understood, actual commands/results recorded, and handoff updated. GPU-specific checks must be labelled pending if not performed. A working CLI without validated outputs is not research completion; C's successful run must produce comparable metrics and evidence. At end of session give human a concise summary of changes, verification, blockers, integration needs and next steps. Do not fabricate passing tests, data or successful commits.

## 11. Known risks and unresolved decisions — resolve during assigned sessions

These are delegated engineering/research decisions, not requests for the original document author to pre-resolve. Normal choices may be made by owners with rationale and verification. Coordinate shared interface/scientific protocol changes with affected members.

| Risk or open decision | Owner / resolution |
|---|---|
| Upstream preservation and team changes | A maintains the separate official checkout and tracked adapter per D01 and records both SHAs at run time. |
| GPU capacity, package versions, checkpoint availability | A documents setup; C obtains human environment response FIRST and verifies actual testing environment. |
| Baseline parity, numerical tolerance, cache/PE details | A: trace and test; C recheck integrated GPU. |
| DINO layer, class token handling, pooling, median convention | A: define and test; share with B/C. |
| Candidate eligibility, min age, active anchor duplication, bounded storage, persistence/margin/cooldown | A: select documented initial rule, calibrate on dev; avoid self-match and stale IDs. |
| Similarity may not correlate with depth quality; recent candidate bias | A/C: analyze score, anchor age, actual downstream error and drift. |
| Positional assumptions and inherited errors in cached states | A: inspect and preserve semantics; test replacement; record trade-offs. |
| Hard-cut thresholds/history/score drop/consensus/cooldown | B: oracle first, choose rule on dev, quantify false positives/negatives/delay. |
| Reset initialization, global vs shot indexing, old-candidate invalidation, resolution change handling | B + A: explicit state contract; tests on consecutive cuts and warm-up. |
| Reference switch and reset may break long-term scale | C: sequence-/shot-level alignment and separate discontinuity diagnostics; A/B inspect events. |
| Fixed-grid matching sensitive to camera motion; median can ignore important minority regions | A/B/C: negative scenarios and failure analysis; motion compensation deferred. |
| Dataset access/licensing, poses/GT, split and composite generation | C: verify before commitment; log fallbacks and metric limitations. |
| TAE projection implementation, inverse-depth alignment, masks and aggregate weights | C: verify against paper/code and toy data; no surrogate mislabeling. |
| Compute/storage time, inference overhead and telemetry cost | C: pilot and profile; A/B bound memory and reuse features; prioritize core tests. |
| Configuration and telemetry contract, code review/merges | A + B + C: agree early, version changes, human-authorized merge/push. |
| Novelty and prior work overlap | All: cite accessible prior work, avoid broad priority claims; StreamingVDE full text unavailable to team at bootstrap. |

## 12. References and context-file index (embedded; no standalone REFERENCES.md required)

The links below are canonical source locations or bibliographic leads, not claims that every paper has been downloaded or read in full. User supplies available academic PDFs in `context_files/`; relative paths below use the checked-out filenames and capitalization. A can update the index to match actual folder contents. If a required paper is missing, inspect supplied local files or authorized public source, and record unavailable material. Do not block work because the StreamingVDE PDF is unavailable. No need to download every cited reference; focus on evidence relevant to this project.

### 12.1 Essential local sources

| Local filename under `context_files/` | Source / relevance |
|---|---|
| `academic/Track 2 - Adaptive Memory for Training-Free Streaming Video Depth.pdf` | Professor's one-page specification, particularly paragraphs on training-free memory and trade-offs. Mandatory. |
| `academic/Final_Project_Handbook..pdf` | Computer Vision Final Project Handbook, §§1–4 and 5.2. Mandatory. |
| `Papers/Video Depth Anything Consistent Depth Estimation for Super-Long Videos 2501.12375v4.pdf` | Chen, S. et al., *Video Depth Anything: Consistent Depth Estimation for Super-Long Videos*, CVPR 2025; supplied revision arXiv v4, 14 Oct 2026. https://arxiv.org/abs/2501.12375v4 ; https://arxiv.org/pdf/2501.12375v4. Mandatory. |
| `Papers/Online Video Depth Anything Temporally-Consistent Depth Prediction with Low Memory Consumption 2510.09182v1.pdf` | Feiden, J.-F., Küchler, T., Zavadski, D., Savchynskyy, B., Rother, C., *Online Video Depth Anything: Temporally-Consistent Depth Prediction with Low Memory Consumption*, arXiv:2510.09182 (2025). https://arxiv.org/abs/2510.09182 ; https://arxiv.org/pdf/2510.09182 ; https://github.com/FriedFeid/OnlineVideoDepthAnything. High-priority related work on online adaptation/cached features; causal fine-tuning differs from our frozen training-free scope. Verify exact paper revision before making detailed comparisons. |

### 12.2 Related work — external links, optional local copies

- **StreamingVDE — LINK ONLY, NO PDF REQUIRED.** *StreamingVDE: A dual-timescale memory bank with decomposed spatio-temporal adaptation for online monocular video depth estimation*, Pattern Recognition, publisher page https://www.sciencedirect.com/science/article/pii/S0031320326021540. Relevant for recent vs historical memory and adaptation. Public publisher description discusses dual-timescale memory and low-rank adaptation; team could not obtain downloadable full text. Do not assume implementation details, claim exact novelty relative to it, or create a fake PDF/mandatory missing file. Cite only accessible verified bibliographic/abstract information and explicitly note the full-text limitation if needed.
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, https://arxiv.org/abs/2304.07193. Context for reusable encoder features; useful if A needs layer/token details. Optional local PDF.
- Yang et al., *Depth Anything V2*, https://arxiv.org/abs/2406.09414. Foundation of VDA's spatial encoder; optional local PDF.
- *Depth Any Video with Scalable Synthetic Data*, ICLR 2025, https://arxiv.org/abs/2410.10815. Alternative video depth approach and original source referenced by VDA for TAE. Consult metric details/code as needed; optional local PDF.
- *Training-Free Stability Upgrade for Video Depth Anything*, 2026 preprint, bibliographic lead https://ssrn.com/abstract=6732298 (verify title/version/access before citing). Previously discussed as a training-free offline stability/alignment approach, not established as a streaming-cache method here. Optional, no dependency.
- VDA public source: https://github.com/DepthAnything/Video-Depth-Anything ; project page https://videodepthanything.github.io/ ; current public README https://github.com/DepthAnything/Video-Depth-Anything/blob/main/README.md ; streaming engine https://github.com/DepthAnything/Video-Depth-Anything/blob/main/video_depth_anything/video_depth_stream.py. Use [the pinned official source](https://github.com/DepthAnything/Video-Depth-Anything/tree/4f5ae23172ba60fd7bc11ef671cca678842c7072) for implementation and parity work. Code is primary authority for streaming behavior; original paper describes offline inference.
- ScanNet: https://www.scan-net.org/ and https://github.com/ScanNet/ScanNet (access/terms and dataset format to be verified by C). KITTI, Bonn, NYUv2 and Sintel are alternative data precedents from VDA §4 and supplement; C selects only feasible data and records authoritative links/versions in manifest.

### 12.3 Optional course support and team provenance

`lectures/CV-L04-FeatureDetection.pdf` (descriptors/correspondence), `lectures/CV-L05-MatchingFitting.pdf` (cosine similarity, matching), `lectures/CV-L08-CNN.pdf` (feature maps/pooling context), `lectures/CV-L10-ModernCV.pdf` (ViT tokens, reusable encoder, dense prediction). These are optional explanatory sources, not requirements to force class connections. Original teammate screenshots may be stored under `proposal/`; §3 transcribes their operative methodology and baseline rationale. NeurIPS template may be placed in `academic/` for the final report if available. Do not require documents the team does not have; A maintains BASELINES and ENVIRONMENT, C creates DATASET_MANIFEST after the environment gate; proposal/reference summaries are already inline. StreamingVDE remains a URL only.

## 13. Copyable agent kickoff prompt (replace X with A/B/C)

```text
You are acting as Member X in the shared Scene-Adaptive Temporal Memory for
Training-Free Streaming Video Depth research project.
Repository: https://github.com/yuqiwang-bit/vda-streaming-depth

If X is C, before ANY work whatsoever, explicitly ask me to explain my GPU
testing environment (GPU/VRAM, OS/local or remote, software stack, resources,
data/checkpoint access and constraints). Wait for my answer before inspecting
files, running commands or writing code. This requirement overrides the normal
startup sequence.

Read AGENTS.md and PROJECT_CONTEXT.md in the team repository root. Read
shared status, interface contract, decisions, experiment protocol, your member
handoff/recent logs and relevant dependency handoffs, if available. Follow the
assigned role. C creates the protocol and dataset manifests after the environment gate.
Inspect actual repository state, source, branch and tests; do not assume
proposed interfaces already exist. Identify the next incomplete milestone,
blockers, ownership boundaries and acceptance criteria. Resolve delegated
implementation choices during this session and record them, coordinating
cross-owner changes. Record architecture changes and affected owners in
development/DECISIONS.md and update the relevant onboarding instructions in
the same change. Keep original baseline, frozen weights, streaming
causality, memory invariants and fair comparisons intact. Work incrementally,
execute relevant tests and record actual results. Do not fabricate evidence,
expand scope silently or push/merge/destructively alter Git without approval.
Before ending, create a new member-specific session log and update your
member-specific HANDOFF.md. Summarize changed files, verification, blockers,
exact integration requirements and concrete next steps for the next agent.
```

Use [STATUS.md](development/STATUS.md) for current completion and GPU verification, [DECISIONS.md](development/DECISIONS.md) for architecture changes and the member handoffs for the next assigned task.
