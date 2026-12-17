
#!/usr/bin/env python3
"""Download the OpenCV sample video used for benchmark testing."""

from pathlib import Path
from urllib.request import urlretrieve
import cv2

URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi"
TARGET = Path("videos/vtest.avi")


def valid_video(path):
    if not path.exists() or path.stat().st_size == 0:
        return False

    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        return bool(ok and frame is not None)
    finally:
        cap.release()


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)

    if valid_video(TARGET):
        print(f"Video already available: {TARGET}")
        return

    temp = TARGET.with_name(TARGET.name + ".part")

    try:
        print("Downloading OpenCV sample video...")
        urlretrieve(URL, temp)

        if not valid_video(temp):
            raise RuntimeError("Downloaded video is not readable.")

        temp.replace(TARGET)

    finally:
        if temp.exists():
            temp.unlink()

    print(f"Video ready: {TARGET}")
    print(f"File size: {TARGET.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
