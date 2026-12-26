"""
Modul 7 - Uji video per segmen: waktu proses (Tabel III paper) dan video hasil berkotak.

    python benchmark.py --kamera semua                # waktu proses: 3 klip x 3 menit per kamera, semua frame
    python benchmark.py --kamera semua --video        # video mosaik TIP | BS | Usulan berkotak (tanpa laporan waktu)
    python benchmark.py --kamera d57 --segmen 2       # hanya klip segmen 2
    python benchmark.py --kamera semua --thread 1     # satu inti (mirip perangkat tertanam)
    python benchmark.py --kamera semua --ulang 3      # ulangi pengukuran, laporkan rata-rata +/- SD

Setiap video dibagi 3 segmen (config.SEGMENT_NAMES). Di tengah setiap segmen diambil satu
klip kontinu sepanjang config.CLIP_S detik, lalu ketiga metode memproses SETIAP frame klip.
Frame dibaca dulu (waktu decode TIDAK dihitung), lalu ketiga metode memproses frame yang
sama secara bergiliran (urutan diputar tiap frame supaya adil). Yang diukur per metode:
  pra   : pra-pemrosesan saja (frame -> citra biner)
  penuh : pra-pemrosesan + ekstraksi kotak (frame -> daftar kotak), yaitu waktu deteksi
Metrik (Eq. 9-11 paper): T_total, T_avg, FPS = 1/T_avg, T_min, T_max, per segmen dan
gabungan ketiga klip. 10 frame pertama setiap klip (pemanasan) tidak dihitung.

Mode --video hanya menulis video (H.264 lewat ffmpeg, folder hasil/video/); waktunya tidak
dilaporkan karena encoder video ikut memakai CPU. Jalankan pengukuran waktu terpisah tanpa --video.

Klip hanya dipakai untuk waktu proses dan video hasil; akurasi dinilai dari verifikasi manual
frame evaluasi (verify.py, evaluate.py). Kotak di video sama dengan yang dinilai: luas >= A_min
tetap (methods.a_min_for) dan titik tengah-bawahnya di zona evaluasi.

Tutup aplikasi lain dan colokkan charger selama pengukuran.
"""
import argparse
import csv
import json
import os
import platform
import time

import cv2
import numpy as np

import config
import methods
from background import load as load_ref
from frames import video_info
from roi import Zone

METHODS = methods.METHODS
COLORS = {"TIP": (214, 120, 42), "BS": (52, 104, 235), "Usulan": (122, 175, 27)}   # BGR, sama dengan grafik
WARMUP = 10
PANEL_W = 640


def cpu_name() -> str:
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        return platform.processor() or "?"


def ram_gb() -> float:
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullTotalPhys / 2 ** 30
    except Exception:
        return float("nan")


class MosaicWriter:
    """Video mosaik TIP | BS | Usulan dengan kotak deteksi dan waktu proses per frame."""

    def __init__(self, path, frame_shape, fps, zone: Zone, title: str, names=METHODS, panel_w: int = PANEL_W):
        h, w = frame_shape[:2]
        self.names = list(names)
        self.pw = panel_w
        self.s = panel_w / w
        self.ph = int(round(h * self.s)) // 2 * 2          # genap, syarat yuv420p
        self.header = 30
        self.size = (panel_w * len(self.names) + 2 * (len(self.names) - 1), self.ph + self.header)
        self.title = title
        cs, _ = cv2.findContours(zone.eval_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self.zone = [np.round(c * self.s).astype(np.int32) for c in cs]
        self.proc = self.vw = None
        if path is None:
            return
        try:
            # H.264 lewat ffmpeg (imageio-ffmpeg): file kecil (CRF 28), bisa diputar di mana saja
            import subprocess
            import imageio_ffmpeg
            w, h = self.size
            self.proc = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "28", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                stdin=subprocess.PIPE)
        except ImportError:
            print("  (imageio-ffmpeg tidak ada: video ditulis dengan mp4v, ukurannya besar)")
            self.vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, self.size)
            if not self.vw.isOpened():
                raise SystemExit(f"Tidak bisa menulis video {path}")

    def compose(self, frame, boxes: dict, ms: dict, t_video: float, info: str = "") -> np.ndarray:
        small = cv2.resize(frame, (self.pw, self.ph), interpolation=cv2.INTER_AREA)
        canvas = np.full((self.size[1], self.size[0], 3), 255, np.uint8)
        canvas[:self.header] = (30, 30, 30)
        cv2.putText(canvas, f"{self.title}  t={config.fmt_time(t_video)}  {info}", (8, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        for k, m in enumerate(self.names):
            p = small.copy()
            cv2.polylines(p, self.zone, True, (255, 255, 0), 1, cv2.LINE_AA)
            for x1, y1, x2, y2 in boxes[m]:
                cv2.rectangle(p, (int(x1 * self.s), int(y1 * self.s)), (int(x2 * self.s), int(y2 * self.s)),
                              COLORS[m], 2, cv2.LINE_AA)
            label = f"{m}  {ms[m]:.1f} ms"
            cv2.rectangle(p, (0, 0), (12 + 11 * len(label), 26), (0, 0, 0), -1)
            cv2.putText(p, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[m], 2, cv2.LINE_AA)
            x0 = k * (self.pw + 2)
            canvas[self.header:, x0:x0 + self.pw] = p
        return canvas

    def put(self, canvas: np.ndarray):
        if self.proc is not None:
            self.proc.stdin.write(canvas.tobytes())
        elif self.vw is not None:
            self.vw.write(canvas)

    def write(self, frame, boxes: dict, ms: dict, t_video: float):
        self.put(self.compose(frame, boxes, ms, t_video))

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
        elif self.vw is not None:
            self.vw.release()


def run_clip(cam: str, seg: int, video_path=None) -> dict:
    """Proses setiap frame klip segmen `seg`. Mengembalikan {metode: {'pra': [s], 'penuh': [s]}}."""
    info = video_info(config.CAMERAS[cam]["video"])
    t0_clip, t1_clip = config.clip_window(info["duration"], seg)
    first = int(round(t0_clip * info["fps"]))
    n = int(round((t1_clip - t0_clip) * info["fps"]))
    ref = load_ref(cam)
    zone = Zone(cam, ref.shape)
    objs = {m: methods.build(m, ref, zone.proc_mask) for m in METHODS}
    times = {m: {"pra": [], "penuh": []} for m in METHODS}
    cap = cv2.VideoCapture(str(config.CAMERAS[cam]["video"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    writer = None
    if video_path is not None:
        title = (f"{cam} segmen {seg} ({config.SEGMENT_NAMES[seg - 1]})  "
                 f"A_min {methods.a_min_for(ref.shape):.0f} px")
        writer = MosaicWriter(video_path, ref.shape, info["fps"], zone, title)
    a_min = methods.a_min_for(ref.shape)
    order = list(METHODS)
    for k in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        boxes, ms = {}, {}
        for m in order:
            ta = time.perf_counter()
            objs[m].mask(frame)
            tb = time.perf_counter()
            boxes[m] = objs[m].detect(frame)
            tc = time.perf_counter()
            ms[m] = 1000 * (tc - tb)
            if k >= WARMUP:
                times[m]["pra"].append(tb - ta)
                times[m]["penuh"].append(tc - tb)
        order = order[1:] + order[:1]
        if writer is not None:
            # kotak akhir yang sama dengan yang dinilai: luas >= A_min dan di zona evaluasi
            fin = {m: b[(b[:, 4] >= a_min) & methods.bottom_in_zone(b, zone.eval_mask), :4] for m, b in boxes.items()}
            writer.write(frame, fin, ms, (first + k) / info["fps"])
    cap.release()
    if writer is not None:
        writer.close()
    return times


def summarize(ts) -> dict:
    a = np.asarray(ts)
    return dict(T_total=a.sum(), T_avg=a.mean(), FPS=1 / a.mean(), T_min=a.min(), T_max=a.max(), N=len(a))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    config.add_camera_arg(ap)
    ap.add_argument("--segmen", type=int, choices=range(1, len(config.SEGMENT_NAMES) + 1),
                    help="hanya klip segmen ini (bawaan: semua segmen)")
    ap.add_argument("--video", action="store_true", help="tulis video mosaik berkotak ke hasil/video/")
    ap.add_argument("--ulang", type=int, default=1, help="jumlah ulangan pengukuran")
    ap.add_argument("--thread", type=int, default=0, help="jumlah thread OpenCV (0 = bawaan)")
    args = ap.parse_args()
    if args.thread > 0:
        cv2.setNumThreads(args.thread)
    spec = dict(CPU=cpu_name(), RAM_GB=round(ram_gb(), 1), OS=platform.platform(),
                Python=platform.python_version(), OpenCV=cv2.__version__, NumPy=np.__version__,
                thread_OpenCV=cv2.getNumThreads(), core_logis=os.cpu_count())
    segs = [args.segmen] if args.segmen else list(range(1, len(config.SEGMENT_NAMES) + 1))
    rows = []
    for cam in config.cameras(args.kamera):
        info = video_info(config.CAMERAS[cam]["video"])
        reps = {(seg, m, part): [] for seg in segs + ["semua"] for m in METHODS for part in ("pra", "penuh")}
        for r in range(args.ulang):
            pooled = {(m, part): [] for m in METHODS for part in ("pra", "penuh")}
            for seg in segs:
                vpath = None
                if args.video and r == 0:
                    config.VIDEO_OUT.mkdir(parents=True, exist_ok=True)
                    vpath = config.VIDEO_OUT / f"{cam}_segmen{seg}_{config.SEGMENT_NAMES[seg - 1]}.mp4"
                t0 = time.perf_counter()
                t = run_clip(cam, seg, vpath)
                for m in METHODS:
                    for part in ("pra", "penuh"):
                        reps[(seg, m, part)].append(summarize(t[m][part]))
                        pooled[(m, part)] += t[m][part]
                c0, c1 = config.clip_window(info["duration"], seg)
                print(f"{cam} segmen {seg} [{config.fmt_time(c0)}-{config.fmt_time(c1)}] ulangan {r + 1}: " +
                      "  ".join(f"{m} {1000 * reps[(seg, m, 'penuh')][-1]['T_avg']:.2f} ms" for m in METHODS) +
                      f"  ({time.perf_counter() - t0:.0f} s{', video -> ' + str(vpath) if vpath else ''})")
            for (m, part), ts in pooled.items():
                reps[("semua", m, part)].append(summarize(ts))
        for (seg, m, part), xs in reps.items():
            if not xs:
                continue
            row = dict(kamera=cam, resolusi=f"{info['width']}x{info['height']}", segmen=seg, metode=m,
                       cakupan=part, N=xs[0]["N"], ulangan=len(xs))
            for key in ("T_avg", "FPS", "T_min", "T_max", "T_total"):
                vals = np.array([x[key] for x in xs])
                row[key] = vals.mean()
                row[key + "_sd"] = vals.std(ddof=1) if len(vals) > 1 else 0.0
            rows.append(row)
    if args.video:
        # encoder video berjalan bersamaan dan ikut memakai CPU, jadi waktunya tidak dilaporkan
        print(f"Video tersimpan di {config.VIDEO_OUT}. Waktu proses TIDAK disimpan pada mode --video; "
              "jalankan tanpa --video untuk angka paper.")
    else:
        write_report(rows, spec, args, segs)


def write_report(rows, spec, args, segs) -> None:
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_t{args.thread}" if args.thread else ""
    with open(config.OUT_DIR / f"benchmark{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    def get(cam, seg, m, part):
        return next(r for r in rows if r["kamera"] == cam and r["segmen"] == seg and r["metode"] == m
                    and r["cakupan"] == part)

    sd = args.ulang > 1
    L = ["# Uji video per segmen: waktu proses", "", "## Spesifikasi", "", "| Komponen | Nilai |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in spec.items()]
    L += ["", f"Setiap segmen diuji dengan satu klip kontinu {config.CLIP_S:.0f} detik di tengah segmen; semua "
          f"frame klip diproses ({args.ulang} ulangan). Waktu decode video tidak dihitung; {WARMUP} frame pertama "
          "setiap klip tidak dihitung. *pra* = pra-pemrosesan saja; *penuh* = sampai daftar kotak.", ""]
    for cam in dict.fromkeys(r["kamera"] for r in rows):
        res = next(r["resolusi"] for r in rows if r["kamera"] == cam)
        L += [f"## {cam} ({res}), gabungan {len(segs)} klip (seperti Tabel III paper)", "",
              "| Metrik | " + " | ".join(f"{m} ({c})" for m in METHODS for c in ("pra", "penuh")) + " |",
              "|---|" + "---|" * (2 * len(METHODS))]
        for key, label, mul, nd in (("T_avg", "Waktu rata-rata per frame (ms)", 1000, 2), ("FPS", "FPS proses", 1, 1),
                                    ("T_min", "Waktu minimum per frame (ms)", 1000, 2),
                                    ("T_max", "Waktu maksimum per frame (ms)", 1000, 2),
                                    ("T_total", "Waktu total (s)", 1, 2)):
            cells = []
            for m in METHODS:
                for c in ("pra", "penuh"):
                    r = get(cam, "semua", m, c)
                    v = f"{r[key] * mul:.{nd}f}"
                    cells.append(v + (f" ± {r[key + '_sd'] * mul:.{nd}f}" if sd else ""))
            L.append(f"| {label} | " + " | ".join(cells) + " |")
        L += ["", f"### {cam} per segmen (penuh)", "",
              "| Segmen | Frame | " + " | ".join(f"{m} T_avg (ms) | {m} FPS" for m in METHODS) + " |",
              "|---|---|" + "---|" * (2 * len(METHODS))]
        for seg in segs:
            cells = []
            for m in METHODS:
                r = get(cam, seg, m, "penuh")
                cells += [f"{1000 * r['T_avg']:.2f}", f"{r['FPS']:.1f}"]
            L.append(f"| {seg} ({config.SEGMENT_NAMES[seg - 1]}) | {get(cam, seg, METHODS[0], 'penuh')['N']} | " +
                     " | ".join(cells) + " |")
        L.append("")
    with open(config.OUT_DIR / f"benchmark{suffix}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    with open(config.OUT_DIR / f"benchmark{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(dict(spesifikasi=spec, baris=rows), f, indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
