#!/usr/bin/env python3
"""Repeat 24-camera benchmark 3x per strategy, in alternating order."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

ORDER = [(1, 1), (2, 1), (4, 1), (4, 2), (2, 2), (1, 2), (1, 3), (4, 3), (2, 3)]
METRICS = ('aggregate_fps', 'drop_percent', 'late_batch_percent',
           'p95_completion_latency_ms', 'mean_decode_ms',
           'mean_detection_ms', 'mean_tracking_ms')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--video', default='videos/vtest.avi')
    p.add_argument('--seconds', default=60, type=int)
    p.add_argument('--output', default='results/decoder_trials.json')
    args = p.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for workers, trial in ORDER:
        single = out.parent / f'decoder_{workers}_trial_{trial}.json'
        cmd = [sys.executable, 'scripts/benchmark.py', '--video', args.video,
               '--workers', str(workers), '--cameras', '24',
               '--seconds', str(args.seconds), '--output', str(single)]
        print(f'Running {workers} worker(s), trial {trial}', flush=True)
        subprocess.run(cmd, check=True)
        record = json.loads(single.read_text())[0]
        record.update(trial=trial)
        records.append(record)
        out.write_text(json.dumps(records, indent=2) + '\n')
    for w in (1, 2, 4):
        rows = [r for r in records if r['decoder_workers'] == w]
        print(f'\n{w} worker(s)')
        for key in METRICS:
            print(f'  {key}: {statistics.mean(r[key] for r in rows):.2f}')
    print('Saved:', out)

if __name__ == '__main__':
    main()
