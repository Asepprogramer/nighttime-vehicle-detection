"""
Modul 2 - Latar referensi untuk background subtraction.

    python background.py --kamera semua

Paper referensi memakai satu frame parkiran kosong sebagai latar. Jalan raya di malam
hari hampir tidak pernah kosong, jadi latar disusun dari median temporal
len(REF_OFFSETS) x N_FRAMES frame yang tersebar di sepanjang video. Kendaraan yang lewat
tidak bertahan di posisi yang sama, sehingga hilang oleh median.

Frame latar diambil di posisi REF_OFFSETS di setiap selang antar-frame evaluasi, jadi
tidak pernah sama dengan frame evaluasi. Hasil: ref/<kamera>.png dan ref/<kamera>.json.
"""
import argparse
import json

import cv2
import numpy as np

import config
from frames import read_at, ref_times, video_info


def median_stack(frames: list[np.ndarray], strip: int = 64) -> np.ndarray:
    """Median per piksel, dihitung per pita baris supaya hemat memori."""
    h = frames[0].shape[0]
    out = np.empty_like(frames[0])
    for r0 in range(0, h, strip):
        block = np.stack([f[r0:r0 + strip] for f in frames])
        out[r0:r0 + strip] = np.median(block, axis=0).round().astype(np.uint8)
    return out


def build(cam: str) -> None:
    video = config.CAMERAS[cam]["video"]
    info = video_info(video)
    cap = cv2.VideoCapture(str(video))
    frames, used = [], []
    for t in ref_times(info["duration"]):
        ok, frame, idx = read_at(cap, t, info["fps"])
        if ok:
            frames.append(frame)
            used.append(round(idx / info["fps"], 2))
    cap.release()
    ref = median_stack(frames)
    config.REF_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(config.REF_DIR / f"{cam}.png"), ref)
    with open(config.REF_DIR / f"{cam}.json", "w", encoding="utf-8") as f:
        json.dump(dict(video=str(video), metode="median temporal", n_frame=len(frames), waktu_s=used), f, indent=1)
    print(f"{cam}: latar dari median {len(frames)} frame -> {config.REF_DIR / (cam + '.png')}")


def load(cam: str) -> np.ndarray:
    p = config.REF_DIR / f"{cam}.png"
    img = cv2.imread(str(p))
    if img is None:
        raise SystemExit(f"Latar {p} belum ada. Jalankan `python background.py --kamera {cam}` dulu.")
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    config.add_camera_arg(ap)
    args = ap.parse_args()
    for cam in config.cameras(args.kamera):
        build(cam)


if __name__ == "__main__":
    main()
