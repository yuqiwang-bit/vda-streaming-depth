# Environment and official baseline reproduction

Run these commands from the **team repository root**. They reference the existing upstream checkout and asset verifier. The CPU check reads only versioned files and uses the Python standard library.

```bash
python -m unittest discover -s tests -v
```

## GPU reproduction

Use a CUDA environment with compatible PyTorch, torchvision, NumPy, SciPy and OpenCV. The archived Colab run used a Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130 and CUDA 13.0 as reported by PyTorch. The [package record](../experiments/baseline/results/colab_environment.json) and [setup record](../experiments/baseline/results/setup.json) describe that run. A records their own verified development environment here. C first asks the human about the evaluation environment, then adds or links a separate record.

On a prepared Colab GPU runtime with Git and curl, the following commands install the recorded helper packages, fetch and hash-check VDA-S and both historical Bonn archives, and run the 110-frame reference. Use a fresh output directory for each run. The asset manifest belongs to the historical study and supplies the source, weight and archive pins for this command. The baseline command selects its own frame window.

```bash
python -m pip install decord==0.6.0 easydict==1.13 einops==0.8.2
python experiments/parallel/common/prepare_assets.py --root . --protocol experiments/parallel/common/protocol.json
python experiments/baseline/run_bonn_baseline.py --upstream upstream --archive data/rgbd_bonn_kidnapping_box.zip --output runs/official-bonn-001 --start 30 --frames 110 --input-size 518
```

Preparation verifies the upstream commit and clean tracked source, checkpoint SHA-256 and archive hashes. The baseline runner also checks the revision and records the input hashes. Raw inverse depths, ground truth, per-frame records and aggregate metrics go in the chosen run directory. The optional official video example is documented in the [baseline reproduction guide](../experiments/baseline/README.md).

| Local path | Contents |
| --- | --- |
| `upstream/` | Untouched official source at `4f5ae23172ba60fd7bc11ef671cca678842c7072`, including its `video_depth_anything/` package. |
| `upstream/checkpoints/` | Relative VDA-S weights, `video_depth_anything_vits.pth`. |
| `data/` | Downloaded RGB-D archives. C will document the team split separately. |
| `runs/` | Output of historical reproductions. |
| `outputs/` | Reserved for the new team engine's uniquely named runs. |

For a new GPU record, capture OS, driver, device and VRAM, Python, torch/torchvision/CUDA, package versions, available storage, checkpoint hash, source revision and the smoke-test command/result. The new engine's parity check is pending.
