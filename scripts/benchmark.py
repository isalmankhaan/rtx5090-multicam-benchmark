#!/usr/bin/env python3
"""Reconstructed synchronized multi-camera YOLO + ByteTrack benchmark.

This is new reference code based on the documented experiment, not recovered source.
Run on a CUDA-capable GPU with the test video downloaded locally.
"""
import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import ROOT
import yaml


def one_read(cap):
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Failed reading input video")
    return frame


def make_trackers(n):
    with (Path(ROOT) / 'cfg/trackers/bytetrack.yaml').open() as f:
        config = SimpleNamespace(**yaml.safe_load(f))
    return [BYTETracker(args=config) for _ in range(n)]


def run(args, camera_count, model, pool=None):
    caps = [cv2.VideoCapture(str(args.video)) for _ in range(camera_count)]
    if not all(c.isOpened() for c in caps):
        for c in caps:
            c.release()
        raise FileNotFoundError(f"Could not open {args.video}")
    trackers = make_trackers(camera_count) if args.tracking else None
    tick_seconds = 1 / args.fps
    sample_count = round(args.seconds * args.fps)
    completed_ms, decode_ms, detect_ms, track_ms = [], [], [], []
    processed_ticks = 0
    late_batches = 0
    try:
        def fetch():
            if pool:
                return list(pool.map(one_read, caps))
            return [one_read(c) for c in caps]

        def process(frames):
            result = model.predict(frames, device=args.device, imgsz=args.imgsz,
                                   conf=args.conf, half=args.fp16,
                                   verbose=False)
            if str(args.device).startswith(('0', 'cuda')) and torch.cuda.is_available():
                torch.cuda.synchronize()
            return result

        # Warm up actual camera readers, model AND independent trackers before timing.
        for _ in range(args.warmup):
            frames = fetch()
            results = process(frames)
            if trackers:
                for i, r in enumerate(results):
                    trackers[i].update(r.boxes.cpu().numpy(), frames[i])

        start = time.perf_counter()
        tick = 0
        while tick < sample_count:
            scheduled = start + tick * tick_seconds
            now = time.perf_counter()
            if now < scheduled:
                time.sleep(scheduled - now)
            elif now >= scheduled + tick_seconds:
                # Scheduler has fallen at least one whole interval behind. Advance
                # the local video per skipped tick; trackers never see those frames.
                while tick < sample_count and time.perf_counter() >= start + (tick + 1) * tick_seconds:
                    for c in caps:
                        if not c.grab():
                            c.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    tick += 1
                if tick >= sample_count:
                    break
                scheduled = start + tick * tick_seconds

            t0 = time.perf_counter()
            frames = fetch()
            t1 = time.perf_counter()
            results = process(frames)
            t2 = time.perf_counter()
            if trackers:
                for i, result in enumerate(results):
                    trackers[i].update(result.boxes.cpu().numpy(), frames[i])
            t3 = time.perf_counter()

            decode_ms.append((t1 - t0) * 1000)
            detect_ms.append((t2 - t1) * 1000)
            track_ms.append((t3 - t2) * 1000)
            completion = (t3 - scheduled) * 1000
            completed_ms.append(completion)
            late_batches += int(t3 > scheduled + tick_seconds)
            processed_ticks += 1
            tick += 1
    finally:
        for c in caps:
            c.release()

    skipped_ticks = sample_count - processed_ticks
    processed_frames = processed_ticks * camera_count
    wall_duration = max(args.seconds, time.perf_counter() - start)
    def avg(values):
        return float(np.mean(values)) if values else None
    def percentile(values, p):
        return float(np.percentile(values, p)) if values else None

    return {
        'cameras': camera_count, 'target_fps_per_camera': args.fps,
        'target_seconds': args.seconds, 'decoder_workers': args.workers,
        'tracking_enabled': args.tracking, 'precision': 'FP16' if args.fp16 else 'FP32',
        'expected_frames': sample_count * camera_count,
        'processed_frames': processed_frames,
        'skipped_frames': skipped_ticks * camera_count,
        'drop_percent': round(100 * skipped_ticks / sample_count, 4),
        'aggregate_fps': round(processed_frames / args.seconds, 3),
        'actual_wall_seconds': round(wall_duration, 3),
        'actual_wall_fps': round(processed_frames / wall_duration, 3),
        'late_batches': late_batches, 'processed_batches': processed_ticks,
        'late_batch_percent': round(100 * late_batches / max(processed_ticks, 1), 4),
        'p95_completion_latency_ms': percentile(completed_ms, 95),
        'p99_completion_latency_ms': percentile(completed_ms, 99),
        'mean_decode_ms': avg(decode_ms), 'mean_detection_ms': avg(detect_ms),
        'mean_tracking_ms': avg(track_ms),
        'note': 'Scheduled-tick benchmark; not capture-to-result latency; no network or output encoding.'
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path, default=Path('videos/vtest.avi'))
    p.add_argument('--model', default='yolo11n.pt', help='Ultralytics downloads weights if needed')
    p.add_argument('--cameras', nargs='+', type=int, default=[24, 26, 28])
    p.add_argument('--seconds', type=int, default=60)
    p.add_argument('--fps', type=int, default=10)
    p.add_argument('--workers', type=int, choices=[1, 2, 4], default=1)
    p.add_argument('--warmup', type=int, default=4)
    p.add_argument('--device', default='0')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--conf', type=float, default=.25)
    p.add_argument('--fp32', dest='fp16', action='store_false')
    p.add_argument('--no-tracking', dest='tracking', action='store_false')
    p.add_argument('--output', type=Path, default=Path('results/latest.json'))
    p.set_defaults(fp16=True, tracking=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.video.exists():
        p.error(f'Missing video: {args.video}. Run python scripts/download_video.py first.')
    if args.workers > 1:
        print('ThreadPoolExecutor decoding enabled; not NVDEC hardware decoding.')
    model = YOLO(args.model)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) if args.workers > 1 else _NullPool() as pool:
        for n in args.cameras:
            row = run(args, n, model, pool if args.workers > 1 else None)
            rows.append(row)
            args.output.write_text(json.dumps(rows, indent=2) + '\n')
            print(json.dumps(row, indent=2), flush=True)
    print('Saved:', args.output)


class _NullPool:
    def __enter__(self): return None
    def __exit__(self, *exc): return False


if __name__ == '__main__':
    main()
