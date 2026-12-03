# Environment and official baseline reproduction

Run these commands from the **team repository root**. The saved-record check uses the standard library. The full suite also exercises the controller with CPU PyTorch, torchvision, NumPy and OpenCV. Without those packages the tensor test module reports a skip.

```bash
python -B -m unittest discover -s tests -p test_baseline_records.py -v
python -B -m unittest discover -s tests -v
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

## A's development machine · December 4, 2026

| Probe | Observed result |
| --- | --- |
| OS / Python / Git | Windows 11 build 26100 (AMD64), Python 3.12.5, Git 2.43.0.windows.1. |
| `nvidia-smi --query-gpu=count,name,memory.total,driver_version --format=csv,noheader` | One GeForce RTX 3050 6GB Laptop GPU, 6144 MiB, driver 560.81. |
| `python -c "import torch,torchvision; print(torch.__version__,torchvision.__version__,torch.version.cuda,torch.cuda.is_available(),torch.cuda.device_count())"` | `2.7.0+cpu 0.22.0+cpu None False 0`. The local tests used the CPU. |
| System resources and packages | 15.6 GiB visible RAM, 64.0 GiB free on the workspace drive at inspection. NumPy 2.2.5, OpenCV 4.11.0.86, SciPy 1.15.2. `einops`, `easydict` and `decord` were absent. |
| Checkouts and inputs | The A branch started clean at shared scaffold `932c986`. No local `upstream/`, VDA-S weights or `data/` directory. The historical asset manifest and archived run agree on the upstream SHA and weight hash. A GitHub fetch probe could not resolve the host from this shell. |

## Prepare only the E0 parity inputs

On C's CUDA machine use its compatible PyTorch/torchvision installation and the VDA helper dependencies above. The existing asset-hash helper uses Python 3.11 or later. If C already has the pinned checkout and weight, proceed directly to the [parity command](BASELINES.md). For a fresh setup the following retrieves the official source and its Small checkpoint. The runner checks the full Git revision, tracked-source cleanliness and weight SHA-256 before loading.

```bash
git clone https://github.com/DepthAnything/Video-Depth-Anything.git upstream
git -C upstream checkout --detach 4f5ae23172ba60fd7bc11ef671cca678842c7072
python -c "from pathlib import Path; Path('upstream/checkpoints').mkdir(exist_ok=True)"
curl -fL --retry 2 -o upstream/checkpoints/video_depth_anything_vits.pth https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth
python -m scripts.check_streaming_parity --upstream upstream --output outputs/e0-parity-001
```

The expected checkpoint SHA-256 is `13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609`. The synthetic input is generated locally. The runner can also replay C's own video using `--video`. C records the evaluation machine, access limits, data availability, software versions, command and observed parity result after confirming that environment with the human.
