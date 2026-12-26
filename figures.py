"""
Modul 7 - Gambar untuk paper.

    python figures.py tahap      --kamera semua    # tahapan tiap metode (seperti Gambar 4 dan 7 paper IJCS)
    python figures.py deteksi    --kamera semua    # hasil deteksi ketiga metode berdampingan
    python figures.py segmen                       # Accuracy dan F1 per segmen waktu
    python figures.py kecepatan                    # F1 vs FPS (akurasi vs kecepatan)
    python figures.py semua

Bila frame sudah diverifikasi (verify.py), kotak diwarnai sesuai penilaian: hijau = benar,
merah = salah, lingkaran kuning = kendaraan terlewat. Bila belum, semua kotak hijau.
Opsi --frame NAMA memilih frame contoh (bawaan: frame terverifikasi dengan objek terbanyak).
Semua gambar disimpan di fig/ sebagai PNG (300 dpi) dan PDF.
"""
import argparse
import csv
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
import methods  # noqa: E402
from background import load as load_ref  # noqa: E402
from frames import load_index  # noqa: E402
from roi import Zone  # noqa: E402

METHODS = methods.METHODS
# Warna seri metode (palet kategorikal tervalidasi, urutan tetap) dan penanda bentuk
# sebagai pengenal kedua (cetak hitam-putih / buta warna).
SERIES = {"TIP": ("#2a78d6", "o"), "BS": ("#eb6834", "s"), "Usulan": ("#1baf7a", "^")}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
# Warna kotak di gambar (BGR): benar hijau, salah merah, terlewat kuning
BOX_OK, BOX_BAD, BOX_MISS = (0, 200, 0), (40, 40, 230), (0, 220, 255)
LUT_GAMMA = np.array([255 * (i / 255) ** 0.7 for i in range(256)], np.uint8)


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "savefig.dpi": 300,
    })


def save(fig, name: str):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(config.FIG_DIR / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  -> fig/{name}.png/.pdf")


class Scene:
    """Frame, latar, zona, metode, dan hasil verifikasi satu kamera."""

    def __init__(self, cam: str):
        self.cam = cam
        self.rows = {r["file"]: r for r in load_index(cam)}
        self.ref = load_ref(cam)
        self.zone = Zone(cam, self.ref.shape)
        self.objs = {m: methods.build(m, self.ref, self.zone.proc_mask) for m in METHODS}
        p = config.VERIFY_DIR / f"{cam}.json"
        self.ver = json.load(open(p, encoding="utf-8"))["frames"] if p.exists() else {}

    def verified(self, f: str) -> bool:
        h = self.ver.get(f, {}).get("hasil", {})
        return all(h.get(m, {}).get("status") == "selesai" for m in METHODS)

    def pick(self, name: str | None) -> str:
        if name:
            if name not in self.rows:
                raise SystemExit(f"Frame {name} tidak ada.")
            return name
        done = [f for f in self.rows if self.verified(f)]
        pool = done or list(self.rows)
        return max(pool, key=lambda f: len(self.ver.get(f, {}).get("hasil", {}).get("Usulan", {}).get("kotak", [])))

    def crop(self, img):
        x0, y0, x1, y1 = self.zone.bbox
        return img[y0:y1, x0:x1]

    def draw(self, img, f: str, m: str):
        """Kotak deteksi akhir metode m, diwarnai sesuai verifikasi bila ada. -> (gambar, (tp, fp, fn) atau None)"""
        v = cv2.LUT(img, LUT_GAMMA)
        boxes = methods.detect_final(self.objs[m], img, self.zone.eval_mask)
        rec = self.ver.get(f, {}).get("hasil", {}).get(m)
        ok = rec is not None and rec.get("status") == "selesai" and \
            rec["kotak"] == [[round(float(x), 1) for x in b] for b in boxes]
        bad = set(rec["salah"]) if ok else set()
        for k, (x1, y1, x2, y2) in enumerate(boxes.astype(int)):
            cv2.rectangle(v, (x1, y1), (x2, y2), BOX_BAD if k in bad else BOX_OK, 3)
        if ok:
            for x, y in rec["terlewat"]:
                cv2.circle(v, (int(x), int(y)), 14, BOX_MISS, 3)
        cv2.polylines(v, self.zone.roi["zona"], True, (255, 255, 0), 2, cv2.LINE_AA)
        counts = (len(boxes) - len(bad), len(bad), len(rec["terlewat"])) if ok else None
        return v, counts


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB if img.ndim == 2 else cv2.COLOR_BGR2RGB)


def full_size(img, method, shape):
    """Kembalikan citra tahap metode usulan (resolusi kecil, ter-crop) ke koordinat frame asli."""
    if getattr(method, "scale", 1.0) == 1.0 and getattr(method, "offset", (0, 0)) == (0, 0):
        return img
    x1, y1, x2, y2 = method.rect
    canvas = np.zeros(shape[:2] + img.shape[2:], img.dtype)
    canvas[y1:y2, x1:x2] = cv2.resize(img, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return canvas


# --------------------------------------------------------------------------- #
def fig_stages(cam_name: str, frame_name: str | None):
    sc = Scene(cam_name)
    f = sc.pick(frame_name)
    img = cv2.imread(str(sc.rows[f]["path"]))
    out_dir = config.FIG_DIR / "tahap" / cam_name
    a_min = int(round(methods.a_min_for(img.shape)))
    for mname in METHODS:
        m = sc.objs[mname]
        st = m.stages(img)
        boxed, _ = sc.draw(img, f, mname)
        if mname == "TIP":
            seq = [("Frame asli", img), ("Grayscale", st["gray"]), ("Gaussian blur", st["blur"]),
                   ("Adaptive threshold", st["threshold"]), ("Median blur", st["median"]),
                   ("Dilasi", st["dilasi"]), ("Mask ROI", st["mask"])]
        elif mname == "BS":
            seq = [("Frame asli", img), ("Latar referensi", sc.ref), ("|frame - latar|", st["selisih"]),
                   ("Grayscale", st["gray"]), ("Threshold 50", st["threshold"]), ("Mask ROI", st["mask"])]
        else:
            seq = [("Frame asli", img), ("Gray + pyrDown + log", st["log"]),
                   ("|selisih Weber|", cv2.convertScaleAbs(st["selisih"], alpha=3)),
                   ("Ambang selisih", st["ambang"]), ("Gradien selisih", cv2.convertScaleAbs(st["struktur"], alpha=4)),
                   ("Tergerbang struktur", st["tergerbang"]), ("Closing", st["mask"])]
            seq = [(t, full_size(x, m, img.shape) if k else x) for k, (t, x) in enumerate(seq)]
        seq.append((f"Kotak (A_min={a_min} px)", boxed))
        out = out_dir / mname
        out.mkdir(parents=True, exist_ok=True)
        tiles = []
        for k, (title, x) in enumerate(seq):
            c = sc.crop(x)
            cv2.imwrite(str(out / f"{k + 1:02d}.png"), c)
            tiles.append((title, c))
        cols = 4
        rows = -(-len(tiles) // cols)
        h, w = tiles[0][1].shape[:2]
        cell_h = 7.2 / cols * h / w
        fig, axes = plt.subplots(rows, cols, figsize=(7.2, rows * (cell_h + 0.28)))
        for ax, (k, (title, x)) in zip(axes.flat, enumerate(tiles)):
            ax.imshow(to_rgb(x))
            ax.set_title(f"({chr(97 + k)}) {title}", color=INK, pad=3, fontsize=8)
            ax.axis("off")
        for ax in list(axes.flat)[len(tiles):]:
            ax.axis("off")
        fig.subplots_adjust(left=0.005, right=0.995, top=1 - 0.26 / (rows * (cell_h + 0.28)), bottom=0.005,
                            wspace=0.03, hspace=0.28 / cell_h)
        save(fig, f"tahap_{cam_name}_{mname}")
    print(f"{cam_name}: frame {f}")


def fig_detections(cam_name: str, frame_name: str | None):
    sc = Scene(cam_name)
    f = sc.pick(frame_name)
    img = cv2.imread(str(sc.rows[f]["path"]))
    panels = []
    for mname in METHODS:
        v, counts = sc.draw(img, f, mname)
        panels.append((mname, sc.crop(v), counts))
    h, w = panels[0][1].shape[:2]
    cell_h = 7.2 / 3 * h / w
    fig, axes = plt.subplots(1, 3, figsize=(7.2, cell_h + 0.6))
    for ax, (k, (mname, v, c)) in zip(axes, enumerate(panels)):
        ax.imshow(to_rgb(v))
        title = f"({chr(97 + k)}) {mname}" + (f": benar {c[0]}, salah {c[1]}, terlewat {c[2]}" if c else "")
        ax.set_title(title, color=INK, pad=3, fontsize=8)
        ax.axis("off")
    handles = [plt.Line2D([], [], color=np.array(BOX_OK[::-1]) / 255, lw=2, label="deteksi benar (TP)"),
               plt.Line2D([], [], color=np.array(BOX_BAD[::-1]) / 255, lw=2, label="deteksi salah (FP)"),
               plt.Line2D([], [], color=np.array(BOX_MISS[::-1]) / 255, lw=0, marker="o", mfc="none", mew=2,
                          ms=8, label="kendaraan terlewat (FN)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), labelcolor=INK2, fontsize=8)
    fig.subplots_adjust(left=0.005, right=0.995, top=1 - 0.25 / (cell_h + 0.6), bottom=0.3 / (cell_h + 0.6), wspace=0.03)
    save(fig, f"deteksi_{cam_name}")
    for mname, v, _ in panels:
        cv2.imwrite(str(config.FIG_DIR / f"deteksi_{cam_name}_{mname}.png"), v)
    print(f"{cam_name}: frame {f}")


def read_csv(name: str) -> list[dict]:
    p = config.OUT_DIR / name
    if not p.exists():
        raise SystemExit(f"hasil/{name} belum ada. Jalankan `python evaluate.py` dulu.")
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig_segments():
    """Accuracy dan F1 per segmen waktu (awal/tengah/akhir) untuk TIP, BS, usulan."""
    rows = read_csv("segmen.csv")
    cams = [c for c in config.CAMERAS if any(r["kamera"] == c for r in rows)]
    metrics = (("Accuracy", "Accuracy (%)"), ("F1", "F1-score (%)"))
    fig, axes = plt.subplots(len(metrics), len(cams), figsize=(7.2, 4.6), sharey=True, squeeze=False)
    width, step = 0.24, 0.27
    for i, (key, label) in enumerate(metrics):
        for j, cam in enumerate(cams):
            ax = axes[i][j]
            for k, m in enumerate(METHODS):
                pts = [(int(r["segmen"]) - 1 + (k - 1) * step, 100 * float(r[key]))
                       for r in rows if r["kamera"] == cam and r["metode"] == m]
                if pts:
                    xs, ys = zip(*pts)
                    ax.bar(xs, ys, width=width, color=SERIES[m][0], label=m, zorder=2)
            ax.set_xticks(range(len(config.SEGMENT_NAMES)))
            ax.set_xticklabels([f"{k + 1} ({n})" for k, n in enumerate(config.SEGMENT_NAMES)])
            ax.set_ylim(0, 100)
            ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(f"{cam} ({config.CAMERAS[cam]['nama']})", color=INK)
            if j == 0:
                ax.set_ylabel(label)
            if i == len(metrics) - 1:
                ax.set_xlabel("segmen video")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04), labelcolor=INK2)
    fig.tight_layout(pad=0.5)
    save(fig, "segmen")


def fig_speed():
    p = config.OUT_DIR / "benchmark.csv"
    if not p.exists():
        raise SystemExit("hasil/benchmark.csv belum ada. Jalankan `python benchmark.py` dulu.")
    with open(p, newline="", encoding="utf-8") as f:
        bench = [r for r in csv.DictReader(f) if r["cakupan"] == "penuh" and r.get("segmen", "semua") == "semua"]
    res = {(r["kamera"], r["metode"]): float(r["F1"]) for r in read_csv("hasil.csv")}
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    markers_cam = {"d57": "o", "d83": "D"}
    for r in bench:
        cam, m = r["kamera"], r["metode"]
        if (cam, m) not in res:
            continue
        fps, f1 = float(r["FPS"]), 100 * res[(cam, m)]
        ax.scatter(fps, f1, s=60, color=SERIES[m][0], marker=markers_cam.get(cam, "o"),
                   edgecolor="white", linewidth=1.5, zorder=3)
        # label BS di kiri-bawah titik supaya tidak menimpa titik usulan yang berdekatan
        dx, dy, ha = {"TIP": (5, 5, "left"), "BS": (-6, -12, "right"), "Usulan": (5, -11, "left")}[m]
        ax.annotate(f"{m} ({cam})", (fps, f1), textcoords="offset points", xytext=(dx, dy), ha=ha,
                    fontsize=7, color=INK2)
    ax.set_xscale("log")
    ax.margins(x=0.15, y=0.12)
    ticks = [10, 20, 30, 50, 100, 200, 300, 500, 1000]
    lo, hi = ax.get_xlim()
    ax.set_xticks([t for t in ticks if lo <= t <= hi])
    ax.set_xticklabels([str(t) for t in ticks if lo <= t <= hi])
    ax.minorticks_off()
    ax.set_xlabel("FPS proses (skala log)")
    ax.set_ylabel("F1-score (%)")
    handles = [plt.Line2D([], [], color=SERIES[m][0], marker="o", lw=0, ms=7, label=m) for m in METHODS]
    handles += [plt.Line2D([], [], color=MUTED, marker=mk, lw=0, ms=6, label=c) for c, mk in markers_cam.items()]
    ax.legend(handles=handles, fontsize=7, loc="best", labelcolor=INK2)
    fig.tight_layout(pad=0.4)
    save(fig, "kecepatan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tahap", "deteksi", "segmen", "kecepatan", "semua"])
    config.add_camera_arg(ap)
    ap.add_argument("--frame", default=None, help="nama file frame contoh (mis. d83_36.png)")
    args = ap.parse_args()
    style()
    cams = config.cameras(args.kamera)
    if args.cmd in ("tahap", "semua"):
        for c in cams:
            fig_stages(c, args.frame)
    if args.cmd in ("deteksi", "semua"):
        for c in cams:
            fig_detections(c, args.frame)
    if args.cmd in ("segmen", "semua"):
        fig_segments()
    if args.cmd in ("kecepatan", "semua"):
        fig_speed()


if __name__ == "__main__":
    main()
