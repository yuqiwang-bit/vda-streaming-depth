# Reproducing the second-reference study on Colab

The [frozen plan](GOAL.md) and [study configuration](study_config.json) specify the development windows, quality thresholds, and held-out clips. The full development command first reproduces the Method B scale diagnosis. It then compares fixed 41 with the official branch and fixed 35 with B on the same GPU. The 12-interval sweep runs after both equivalence checks pass.

## Prepare the code and predictions archive

1. Download the main branch with **Code → Download ZIP** and download `B-b_002-predictions.zip` from the [reproduction release](https://github.com/yuqiwang-bit/vda-streaming-depth/releases/tag/reproduction-assets-2026-12-02).
2. Select a Colab GPU runtime and upload both ZIP files to `/content/`. Allow room for the two Bonn archives, upstream checkout, and checkpoint.
3. Run the Bash cell below. Replace `runtimes/ASSIGNED_ID` with the active runtime name to record it in the run metadata. Use a fresh output directory for each run.

~~~bash
%%bash
set -euo pipefail
cd /content
unzip -q vda-streaming-depth-main.zip
cd vda-streaming-depth-main/experiments/second-reference-gap

ASSETS=/content/vda-gap-assets
python -u assets/acquire_gap_assets.py --root "$ASSETS" --protocol common/protocol.json
mkdir -p "$ASSETS/prior"
cp /content/B-b_002-predictions.zip "$ASSETS/prior/"
sha256sum --check <<'SHA256'
ca5fcb193315a67470bec6307cc5760d42a334c2ccef6bc68d4c2b682ea5bb09  /content/vda-gap-assets/prior/B-b_002-predictions.zip
SHA256

bash run_development.sh runtimes/ASSIGNED_ID "$ASSETS" /content/vda-gap-dev-run
~~~

You can also clone the repository in the runtime. Enter `experiments/second-reference-gap` and run the commands starting with the `ASSETS` assignment.

## Verify the compact cache

After the development command finishes, run the following from the study directory with the same assets. The compact runner verifies the recorded development decision before reading the evaluation inputs.

~~~bash
python -u compact/run_compact_35.py \
  --dev-dir /content/vda-gap-dev-run/fixed \
  --runtime-name runtimes/ASSIGNED_ID \
  --asset-root /content/vda-gap-assets \
  --output /content/vda-gap-compact-run
~~~

## Interpret and extend the run

- [Completed study results](RESULTS.md) contain the final decision, benchmarks, and verification records.
- [Scale diagnosis](scale/RESULTS.md) reports the effect of one fixed scale and offset. See the [standalone procedure](scale/README.md) for a separate run.
- [Fixed-interval runner](fixed/README.md) documents the equivalence gate, sweep, per-frame verification, and timing.
- [Compact-cache verification](compact/README.md) reproduces the fixed-35 check from a completed development run. The current study followed this route.
- [Strategy locking](strategy/freeze_development_strategy.py) and the [held-out evaluator](heldout/HELDOUT.md) support development candidates that meet the quality criteria.
