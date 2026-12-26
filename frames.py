"""
Modul 1 - Ambil frame evaluasi.

    python frames.py --kamera semua

Dari setiap video diambil N_FRAMES frame (config.py) secara merata: durasi video
(tanpa 30 s awal/akhir) dibagi N_FRAMES selang, lalu diambil frame di tengah setiap
selang. Semua frame adalah frame evaluasi (tidak ada tuning). Setiap frame diberi nomor
segmen waktu (1 = awal, 2 = tengah, 3 = akhir video).
Frame disimpan sebagai PNG (lossless) di frames/<kamera>/, daftar frame di index.csv.

Fungsi waktu di sini juga dipakai background.py, sehingga frame untuk latar referensi
selalu berjarak dari frame evaluasi.
"""
import argparse
import csv
import json

import cv2

import config


def video_info(path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Video tidak bisa dibuka: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = dict(fps=fps, frames=n, duration=n / fps,
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def _bins(duration: float) -> tuple[float, float]:
    t0 = config.SKIP_EDGE_S
    step = (duration - 2 * config.SKIP_EDGE_S) / config.N_FRAMES
    return t0, step


def eval_times(duration: float) -> list[float]:
    """Waktu frame evaluasi: tengah setiap selang."""
    t0, step = _bins(duration)
    return [t0 + (k + 0.5) * step for k in range(config.N_FRAMES)]


def ref_times(duration: float) -> list[float]:
    """Waktu frame untuk latar referensi: posisi REF_OFFSETS di setiap selang."""
    t0, step = _bins(duration)
    return [t0 + (k + o) * step for k in range(config.N_FRAMES) for o in config.REF_OFFSETS]


def read_at(cap, t: float, fps: float):
    """Baca frame terdekat dengan waktu t (detik). Mengembalikan (ok, frame, nomor_frame)."""
    idx = int(round(t * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    return ok, frame, idx


def load_index(cam: str) -> list[dict]:
    """Baris index.csv kamera itu (no, file, frame, t_s, waktu, segmen)."""
    p = config.FRAMES_DIR / cam / "index.csv"
    if not p.exists():
        raise SystemExit(f"{p} belum ada. Jalankan `python frames.py --kamera {cam}` dulu.")
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(config.FRAMES_DIR / cam / "video.json", encoding="utf-8") as f:
        duration = json.load(f)["duration"]
    for r in rows:
        r["no"] = int(r["no"])
        r["frame"] = int(r["frame"])
        r["t_s"] = float(r["t_s"])
        r["segmen"] = config.segment_of(r["t_s"], duration)
        r["path"] = config.FRAMES_DIR / cam / r["file"]
    return rows


def extract(cam: str) -> None:
    video = config.CAMERAS[cam]["video"]
    info = video_info(video)
    out = config.FRAMES_DIR / cam
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    rows = []
    for k, t in enumerate(eval_times(info["duration"])):
        ok, frame, idx = read_at(cap, t, info["fps"])
        if not ok:
            raise SystemExit(f"Gagal membaca frame {idx} (t={t:.1f} s) dari {video}")
        name = f"{cam}_{k + 1:02d}.png"
        cv2.imwrite(str(out / name), frame)
        t_act = idx / info["fps"]
        rows.append(dict(no=k + 1, file=name, frame=idx, t_s=f"{t_act:.2f}",
                         waktu=config.fmt_time(t_act), segmen=config.segment_of(t_act, info["duration"])))
    cap.release()
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "video.json", "w", encoding="utf-8") as f:
        json.dump(dict(video=str(video), **info), f, indent=2)
    per_seg = [sum(r["segmen"] == s for r in rows) for s in range(1, len(config.SEGMENT_NAMES) + 1)]
    print(f"{cam}: {len(rows)} frame (per segmen {per_seg}), "
          f"{info['width']}x{info['height']} @ {info['fps']:.2f} fps, durasi {config.fmt_time(info['duration'])}, "
          f"selang {(_bins(info['duration'])[1]):.1f} s -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    config.add_camera_arg(ap)
    args = ap.parse_args()
    for cam in config.cameras(args.kamera):
        extract(cam)


if __name__ == "__main__":
    main()
