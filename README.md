# 24 simulated AI camera streams on one RTX 5090

**YOLO11n FP16 + ByteTrack | Camera throughput vs real-time processing deadlines**

![24-camera tracking output](assets/24_camera_tracking_grid.png)

This repository documents a controlled multi-camera processing experiment conducted on a GPUHub **NVIDIA GeForce RTX 5090 (32 GB)**. It includes **reconstructed reference code**, archived measurement summaries, plots, terminal screenshots, and an archived PDF draft of the article (not the later revised edition).

> **Reconstruction disclosure:** The original GPU instance and project files were deleted. The scripts here were rewritten from experiment notes, commands, and measurements. They are **not the original benchmark scripts**, and we have **not rerun these reconstructed scripts on an RTX 5090 to confirm identical results**. The published historical figures below come from the original experiment, **not from executing this repository**. Use this as a starting point for independent reproduction, not an exact reproducibility claim.

## Why this experiment?

An object detector reporting 240 FPS isn't enough to establish that 24 separate 10-FPS video processing tasks complete their work on time. We measured both scheduled frame skipping and completion deadlines for a pipeline with batched YOLO detection and separate ByteTrack state per simulated camera.

## Historical findings (original experiment)

| Streams | Target | Achieved FPS | Skipped frames | P95 completion latency |
|---|---:|---:|---:|---:|
| 24 | 240 FPS | 240.00 | 0% | 92.98 ms |
| 26 | 260 FPS | 260.00 | 0% | 108.74 ms |
| 28 | 280 FPS | 274.87 | 1.83% | 191.09 ms |

These are **individual 60-second, warmed-up, sequential-decoding tests**. The dedicated 24-camera deadline study comprised 3 additional 60-second trials: **43,200 frames processed, 0 scheduled frame skips, and 77/1,800 late batches (4.28%)**.

### Historical decoder comparison (24 streams, 3 × 60 seconds per strategy)

| Decoder | Avg throughput | Avg skipped-frame rate | Avg late-batch rate | Avg P95 latency |
|---|---:|---:|---:|---:|
| Sequential | 240.00 FPS | 0% | 4.00% | 99.02 ms |
| 2 workers | 210.53 FPS | 12.28% | 95.28% | 213.22 ms |
| 4 workers | 240.00 FPS | 0% | 18.17% | 111.89 ms |

Four decoder workers reduced mean decoding time from 22.77 ms to 13.05 ms, yet the pipeline finished more batches late. **The root cause was not isolated.** No RTX 4080 or NVDEC comparison was performed.

![Capacity graph](assets/camera_capacity_latency.png)

![Decoder comparison](assets/decoder_comparison.png)

Further plots and screenshots are in [`assets/`](assets/). An **earlier article draft** is archived in [`docs/archived_article_draft.pdf`](docs/archived_article_draft.pdf). This is not the subsequently human-edited revision.

## Test setup

- RTX 5090 32 GB; NVIDIA driver 580.105.08 (original test)
- GPUHub container allocation: 25 CPU-core equivalents and 90 GiB RAM
- YOLO11n, FP16, inference size 640, confidence threshold 0.25
- Ultralytics 8.4.154; PyTorch 2.8.0+cu128 (original test)
- OpenCV `vtest.avi`, 768 × 576, 10 FPS
- 24 **simulated** streams read the **same local video** using separate readers; batch inference is shared; ByteTrack state is per stream
- Synchronized 100 ms ticks with frames omitted when scheduler falls far behind
- Offline annotated demo is separate from timed benchmark

### What this is *not*

This is not a 24-camera RTSP field deployment. Benchmarks exclude network ingestion, output video encoding and display rendering. We did not measure capture-to-result latency, detection accuracy, tracking ID-switch rate, long-duration production reliability, or actual cost per camera. A 24-frame batch finishing late is **not** the same as a skipped scheduler tick. GPU-host capacity cannot be inferred from simple utilization samples.

## Run the reconstructed benchmark

Use a Linux host with an NVIDIA GPU and a working CUDA-enabled PyTorch installation. A similarly configured RTX 5090 is preferable for comparison. Python 3.10+ recommended.

```bash
# Clone the repository after publishing it on GitHub.
git clone https://github.com/isalmankhaan/rtx5090-multicam-benchmark.git
cd rtx5090-multicam-benchmark

python -m venv .venv
source .venv/bin/activate

# Install an appropriate CUDA-enabled PyTorch build FIRST:
# https://pytorch.org/get-started/locally/
pip install -r requirements.txt

python scripts/download_video.py

# Short smoke test; results are newly measured, NOT the original article's figures:
python scripts/benchmark.py --cameras 2 --seconds 5 --output results/smoke.json

# Approximate original steady-state benchmark conditions:
python scripts/benchmark.py --cameras 24 26 28 --seconds 60 \
  --workers 1 --output results/new_capacity.json

# Decoder worker comparison (9 × 60-second runs, about nine minutes of test windows):
python scripts/compare_decoders.py --seconds 60

# Generate an OFFLINE 24-panel video, separately from realtime benchmark:
python scripts/make_demo.py --seconds 10
```

The YOLO11n model weights are not included; Ultralytics downloads them on first use. OpenCV example video is also downloaded separately. Run from the repository root.

### Reproducibility notes

- **Reconstructed** scripts use the same overall methodology, not recovered historical source code. Exact numerical agreement is **not expected**.
- `--workers 1`, `2`, and `4` select CPU video-reader threading; **not NVDEC**. OpenCV decoding depends on the underlying video backend.
- Reported `P95` is **scheduled-tick-to-batch-completion** latency in milliseconds, not camera exposure-to-result latency.
- Warm-up is excluded from timed measurements; cold-start performance may differ.
- Mean stage timings, CPU constraints, software versions, and video variations matter.
- The public example video and model weights belong to their respective upstream projects; see their licenses.

## Repository contents

```text
scripts/benchmark.py          Reconstructed synchronized YOLO+ByteTrack benchmark
scripts/compare_decoders.py   Reconstructed 1/2/4 worker repeated comparison
scripts/make_demo.py          Offline 24-panel annotated video generator
scripts/download_video.py     Download sample OpenCV video
results/historical_results.json  Archived summary values from original experiment
assets/                      Article graphs and experimental screenshots
docs/archived_article_draft.pdf   Earlier, pre-revision article PDF
videos/README.md              Input footage notes
models/README.md              Model weight notes
```


## Article / discussion

**Full experiment write-up:**

[I Tested 24 Simulated AI Camera Streams on One RTX 5090. Here's Why FPS Wasn't the Whole Story.](https://www.reddit.com/r/computervision/s/JkK2Vi4Y7T)

The article explains the benchmark setup, throughput and deadline measurements, decoder experiments, and practical limitations.

An earlier draft is archived in [docs/archived_article_draft.pdf](docs/archived_article_draft.pdf).


## License

The **newly reconstructed source code** in this repository is provided under MIT (`LICENSE`). Third-party video, YOLO model weights, and article artwork are not covered by that software license.
