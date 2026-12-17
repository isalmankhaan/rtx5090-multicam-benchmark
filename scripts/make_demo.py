#!/usr/bin/env python3
"""Offline annotated 6x4 grid video. NOT part of the real-time benchmark."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from benchmark import make_trackers, one_read


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--video', default='videos/vtest.avi')
    p.add_argument('--seconds', type=int, default=10)
    p.add_argument('--fps', type=int, default=10)
    p.add_argument('--output', default='results/24_camera_demo.mp4')
    args = p.parse_args()
    n = 24
    caps = [cv2.VideoCapture(args.video) for _ in range(n)]
    if not all(c.isOpened() for c in caps):
        raise RuntimeError('Input video unavailable')
    for i, cap in enumerate(caps):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * 20)
    trackers = make_trackers(n)
    model = YOLO('yolo11n.pt')
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'),
                             args.fps, (1536, 768))
    if not writer.isOpened():
        raise RuntimeError('Could not create MP4')
    try:
        for frame_idx in range(args.seconds * args.fps):
            frames = [one_read(c) for c in caps]
            result = model.predict(frames, device=0, imgsz=640, conf=.25,
                                   half=True, verbose=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            canvas = np.zeros((768, 1536, 3), dtype=np.uint8)
            for i, (frame, pred, tracker) in enumerate(zip(frames, result, trackers)):
                tracks = tracker.update(pred.boxes.cpu().numpy(), frame)
                view = frame.copy()
                for track in tracks:
                    x1, y1, x2, y2 = map(int, track[:4])
                    track_id = int(track[4])
                    cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 140), 2)
                    cv2.putText(view, f'ID {track_id}', (x1, max(20, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 140), 2)
                view = cv2.resize(view, (256, 192))
                cv2.rectangle(view, (0, 0), (95, 23), (22, 24, 32), -1)
                cv2.putText(view, f'CAM {i+1:02}', (5, 16),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                y, x = (i // 6) * 192, (i % 6) * 256
                canvas[y:y+192, x:x+256] = view
            writer.write(canvas)
            if (frame_idx + 1) % 20 == 0:
                print(f'Rendered {frame_idx+1} frames', flush=True)
    finally:
        writer.release()
        for c in caps: c.release()
    print('Offline demo saved to', out)

if __name__ == '__main__':
    main()
