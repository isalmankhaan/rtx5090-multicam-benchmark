#!/usr/bin/env python3
"""Fetch the public OpenCV vtest.avi example video, not redistributed here."""
from pathlib import Path
from urllib.request import urlretrieve

URL = 'https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi'
target = Path('videos/vtest.avi')
target.parent.mkdir(parents=True, exist_ok=True)
if not target.exists():
    print('Downloading:', URL)
    urlretrieve(URL, target)
print(f'{target}: {target.stat().st_size:,} bytes')
