"""
Modul 3 - Zona evaluasi (ROI) per kamera.

    python roi.py cek --kamera semua

roi/<kamera>.json berisi:
  zona    : polygon badan jalan yang dievaluasi (koordinat piksel frame asli).
            Objek dihitung bila titik tengah-bawah kotaknya (titik kontak dengan jalan)
            berada di dalam zona. Ruas yang terlalu jauh (kendaraan sangat kecil dan
            saling menutupi) sengaja tidak dimasukkan.
  margin  : lebar (px) pita di sekitar zona yang ikut diproses dan dianotasi, supaya
            objek di tepi zona tetap utuh kotaknya.
  kecuali : polygon yang tidak diproses sama sekali (teks OSD kamera).

`cek` menggambar zona di atas latar referensi dan beberapa frame -> fig/roi_<kamera>.png.
Koordinat bisa diubah langsung di file JSON; jalankan `cek` lagi untuk memeriksa.
"""
import argparse
import json

import cv2
import numpy as np

import config

ZONE_COLOR = (255, 255, 0)
PROC_COLOR = (0, 200, 255)
EXCL_COLOR = (0, 0, 255)


def load(cam: str) -> dict:
    p = config.ROI_DIR / f"{cam}.json"
    if not p.exists():
        raise SystemExit(f"ROI {p} belum ada.")
    with open(p, encoding="utf-8") as f:
        roi = json.load(f)
    roi["zona"] = [np.array(z["polygon"], np.int32) for z in roi["zona"]]
    roi["kecuali"] = [np.array(z["polygon"], np.int32) for z in roi.get("kecuali", [])]
    return roi


class Zone:
    """Mask zona evaluasi dan mask area proses untuk ukuran frame tertentu."""

    def __init__(self, cam: str, shape):
        self.cam = cam
        self.roi = load(cam)
        h, w = shape[:2]
        self.eval_mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(self.eval_mask, self.roi["zona"], 255)
        m = int(self.roi.get("margin", 0))
        if m > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1))
            self.proc_mask = cv2.dilate(self.eval_mask, k)
        else:
            self.proc_mask = self.eval_mask.copy()
        if self.roi["kecuali"]:
            cv2.fillPoly(self.proc_mask, self.roi["kecuali"], 0)
        ys, xs = np.nonzero(self.proc_mask)
        # persegi pembungkus area proses (untuk crop di metode usulan)
        self.bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    def contains(self, box) -> bool:
        """Titik tengah-bawah kotak (x1, y1, x2, y2) ada di zona evaluasi?"""
        x1, y1, x2, y2 = box[:4]
        h, w = self.eval_mask.shape
        cx = int(min(max((x1 + x2) / 2, 0), w - 1))
        cy = int(min(max(y2 - 1, 0), h - 1))
        return self.eval_mask[cy, cx] > 0

    def in_proc(self, box) -> bool:
        x1, y1, x2, y2 = box[:4]
        h, w = self.proc_mask.shape
        cx = int(min(max((x1 + x2) / 2, 0), w - 1))
        cy = int(min(max(y2 - 1, 0), h - 1))
        return self.proc_mask[cy, cx] > 0

    def draw(self, img, thickness: int = 2, proc: bool = True):
        """Gambar garis zona evaluasi (dan area proses) di atas img (in-place)."""
        if proc:
            cs, _ = cv2.findContours(self.proc_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, PROC_COLOR, 1, cv2.LINE_AA)
        cv2.polylines(img, self.roi["zona"], True, ZONE_COLOR, thickness, cv2.LINE_AA)
        return img


def check(cam: str) -> None:
    from background import load as load_ref
    from frames import load_index
    ref = load_ref(cam)
    zone = Zone(cam, ref.shape)
    rows = load_index(cam)
    picks = [rows[i] for i in (5, 20, 35) if i < len(rows)]
    tiles = []
    for img, label in [(ref, "latar")] + [(cv2.imread(str(r["path"])), r["file"]) for r in picks]:
        v = img.copy()
        shade = v.copy()
        shade[zone.eval_mask > 0] = (0.6 * shade[zone.eval_mask > 0] + 0.4 * np.array(ZONE_COLOR)).astype(np.uint8)
        v = cv2.addWeighted(v, 0.5, shade, 0.5, 0)
        for poly in zone.roi["kecuali"]:
            cv2.polylines(v, [poly], True, EXCL_COLOR, 2)
        zone.draw(v)
        cv2.putText(v, label, (20, v.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        tiles.append(v)
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])]) if len(tiles) == 4 else np.hstack(tiles)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = config.FIG_DIR / f"roi_{cam}.png"
    cv2.imwrite(str(out), cv2.resize(grid, (1920, int(1920 * grid.shape[0] / grid.shape[1]))))
    area = int((zone.eval_mask > 0).sum())
    print(f"{cam}: zona {area} px ({100 * area / zone.eval_mask.size:.1f}% frame), "
          f"area proses bbox {zone.bbox} -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cek", help="gambar zona di atas latar dan frame")
    config.add_camera_arg(c)
    args = ap.parse_args()
    for cam in config.cameras(args.kamera):
        check(cam)


if __name__ == "__main__":
    main()
