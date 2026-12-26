"""
Modul 4 - Verifikasi manual hasil deteksi (cara penilaian paper EMITTER 1141).

    python verify.py --kamera d57
    python verify.py --kamera d83 --mulai 12          # mulai dari frame ke-12

Tidak ada kotak ground truth yang digambar. Untuk setiap frame evaluasi, hasil deteksi
ketiga metode ditampilkan satu per satu TANPA nama metode ("Hasil 1/2/3", urutan diacak
per frame) supaya penilaian adil. Penilai cukup memeriksa:
  - setiap kotak: benar (hijau, bawaan) atau salah (klik -> merah);
  - kendaraan di zona yang tidak mendapat kotak benar: klik di kendaraan itu (penanda kuning).
TP = kotak benar, FP = kotak salah, FN = penanda terlewat. Hasil di verifikasi/<kamera>.json.

ATURAN PENILAIAN (lengkapnya di README)
  Kotak BENAR : kotak mengenai SATU pengguna jalan dan menutupi sebagian besar badannya
                (motor termasuk pengendaranya).
  Kotak SALAH : kotak tanpa kendaraan (silau, sorot/pantulan lampu, bayangan, marka);
                kotak potongan kecil kendaraan yang sudah punya kotak benar lain;
                kotak yang menggabungkan >= 2 kendaraan; kotak yang ikut memuat
                bayangan/silau sampai kendaraannya mengisi < separuh kotak.
                (Sedikit bayangan, kendaraan masih > separuh kotak = tetap BENAR.)
                Kotak kecil yang menutupi < separuh kendaraan (mis. hanya lampu) = SALAH;
                bila kendaraan itu tidak punya kotak benar lain, tambah penanda TERLEWAT.
  TERLEWAT    : setiap kendaraan di zona (garis biru muda) yang tidak punya kotak benar.
                Kotak gabungan 2 motor = 1 kotak salah + 2 penanda terlewat.

MOUSE
  kiri, klik di kotak          : ubah kotak benar <-> salah
  kiri, klik di luar kotak     : tambah penanda kendaraan terlewat
  Shift + kiri                 : tambah penanda terlewat walau di dalam kotak
  kanan, klik di penanda       : hapus penanda terlewat
  kanan/tengah, seret          : geser tampilan
  roda mouse                   : perbesar / perkecil

KEYBOARD
  Enter      : tandai layar ini SELESAI, lalu ke layar berikutnya
  n / spasi  : layar berikutnya        p : layar sebelumnya
  u          : batalkan perubahan terakhir (undo)
  g          : terang/normal (gamma)   b : sembunyikan kotak   r : tampilkan/sembunyikan zona
  f          : tampilan penuh (reset zoom)
  j          : lompat ke layar pertama yang belum selesai
  h          : tampilkan/sembunyikan bantuan
  s          : simpan                  q / Esc : simpan dan keluar
"""
import argparse
import copy
import ctypes
import json
import os
import random
import time

import cv2
import numpy as np

import config
import methods
from background import load as load_ref
from frames import load_index
from roi import Zone

WIN = "Verifikasi"
BAR = 30
MARK_R = 9                     # jari-jari penanda terlewat (px layar)
COL_OK = (60, 210, 60)
COL_BAD = (40, 40, 235)
COL_MISS = (0, 220, 255)
COL_HOVER = (255, 255, 255)


def screen_size() -> tuple[int, int]:
    try:
        u = ctypes.windll.user32
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            u.SetProcessDPIAware()
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:
        return 1600, 900


def ver_path(cam: str):
    return config.VERIFY_DIR / f"{cam}.json"


def method_order(frame_name: str) -> list[str]:
    """Urutan tampil metode untuk frame ini: acak tapi tetap (bergantung nama frame)."""
    order = list(methods.METHODS)
    random.Random(frame_name).shuffle(order)
    return order


def compute_boxes(cam: str, rows: list[dict]) -> dict:
    """{frame: {metode: kotak Nx4}} hasil deteksi akhir ketiga metode."""
    ref = load_ref(cam)
    zone = Zone(cam, ref.shape)
    objs = {m: methods.build(m, ref, zone.proc_mask) for m in methods.METHODS}
    out = {}
    for r in rows:
        img = cv2.imread(str(r["path"]))
        out[r["file"]] = {m: [[round(float(v), 1) for v in b]
                              for b in methods.detect_final(objs[m], img, zone.eval_mask)]
                          for m in methods.METHODS}
    return out


def load_ver(cam: str, rows: list[dict], boxes: dict) -> tuple[dict, list[str]]:
    """Data verifikasi; layar yang kotaknya berubah (metode diubah) dikembalikan ke 'belum'."""
    p = ver_path(cam)
    ver = json.load(open(p, encoding="utf-8")) if p.exists() else dict(kamera=cam, frames={})
    changed = []
    for r in rows:
        f = r["file"]
        fr = ver["frames"].setdefault(f, dict(urutan=method_order(f), hasil={}))
        for m in methods.METHODS:
            h = fr["hasil"].setdefault(m, dict(status="belum", kotak=boxes[f][m], salah=[], terlewat=[]))
            if h["kotak"] != boxes[f][m]:
                if h["status"] == "selesai":
                    changed.append(f"{f} ({m})")
                h.update(status="belum", kotak=boxes[f][m], salah=[])
    ver["a_min"] = methods.a_min_for(cv2.imread(str(rows[0]["path"])).shape)
    ver["parameter_usulan"] = methods.PARAMS
    return ver, changed


def save_ver(cam: str, ver: dict) -> None:
    config.VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    ver["diperbarui"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    p = ver_path(cam)
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(ver, f, indent=1)
    os.replace(tmp, p)


class Verifier:
    def __init__(self, cam: str, rows: list[dict], ver: dict, view_size=(1600, 900), start: int = 0):
        self.cam, self.rows, self.ver = cam, rows, ver
        # satu layar = (frame, metode), metode urut sesuai 'urutan' acak frame itu
        self.screens = [(r, m) for r in rows for m in ver["frames"][r["file"]]["urutan"]]
        self.i = start * len(methods.METHODS)
        self.vw, self.vh = view_size
        self.bright = True
        self.show_boxes = True
        self.show_zone = True
        self.show_help = False
        self.hover = None
        self.drag = None
        self.undo = []
        self.dirty = False
        self.msg = ""
        self.lut = np.array([255 * (v / 255) ** 0.6 for v in range(256)], np.uint8)
        self.zone = None
        self._img_file = None
        self.load_screen()

    # ------------------------------------------------------------------ data
    @property
    def row(self):
        return self.screens[self.i][0]

    @property
    def method(self):
        return self.screens[self.i][1]

    @property
    def rec(self) -> dict:
        return self.ver["frames"][self.row["file"]]["hasil"][self.method]

    def label(self) -> str:
        k = self.ver["frames"][self.row["file"]]["urutan"].index(self.method)
        return f"Hasil {k + 1} dari {len(methods.METHODS)}"

    def load_screen(self):
        if self._img_file != self.row["file"]:
            self.img = cv2.imread(str(self.row["path"]))
            self._img_file = self.row["file"]
            if self.zone is None:
                self.zone = Zone(self.cam, self.img.shape)
            self.fit()
        self.hover = self.drag = None
        self.undo = []

    def go(self, j: int):
        j = max(0, min(len(self.screens) - 1, j))
        if j != self.i:
            self.i = j
            self.load_screen()

    # ------------------------------------------------------------------ tampilan
    def fit(self):
        h, w = self.img.shape[:2]
        self.scale = min(self.vw / w, (self.vh - BAR) / h)
        self.ox = (w - self.vw / self.scale) / 2
        self.oy = (h - (self.vh - BAR) / self.scale) / 2

    def to_img(self, sx, sy):
        return sx / self.scale + self.ox, (sy - BAR) / self.scale + self.oy

    def to_scr(self, x, y):
        return (x - self.ox) * self.scale, (y - self.oy) * self.scale + BAR

    def zoom(self, sx, sy, factor):
        x, y = self.to_img(sx, sy)
        h, w = self.img.shape[:2]
        fit = min(self.vw / w, (self.vh - BAR) / h)
        self.scale = float(np.clip(self.scale * factor, fit, 12.0))
        self.ox = x - sx / self.scale
        self.oy = y - (sy - BAR) / self.scale

    def counts(self, rec=None) -> tuple[int, int, int]:
        rec = rec or self.rec
        fp = len(rec["salah"])
        return len(rec["kotak"]) - fp, fp, len(rec["terlewat"])

    def render(self) -> np.ndarray:
        src = cv2.LUT(self.img, self.lut) if self.bright else self.img
        M = np.float32([[self.scale, 0, -self.ox * self.scale], [0, self.scale, -self.oy * self.scale + BAR]])
        interp = cv2.INTER_NEAREST if self.scale > 3 else cv2.INTER_LINEAR
        canvas = cv2.warpAffine(src, M, (self.vw, self.vh), flags=interp, borderValue=(40, 40, 40))
        if self.show_zone:
            for poly in self.zone.roi["zona"]:
                pts = np.array([self.to_scr(x, y) for x, y in poly], np.int32)
                cv2.polylines(canvas, [pts], True, (255, 255, 0), 1, cv2.LINE_AA)
        rec = self.rec
        if self.show_boxes:
            for k, b in enumerate(rec["kotak"]):
                x1, y1 = self.to_scr(b[0], b[1])
                x2, y2 = self.to_scr(b[2], b[3])
                p1, p2 = (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))
                bad = k in rec["salah"]
                col = COL_BAD if bad else COL_OK
                cv2.rectangle(canvas, p1, p2, col, 2, cv2.LINE_AA)
                if bad:
                    cv2.line(canvas, p1, p2, col, 1, cv2.LINE_AA)
                    cv2.line(canvas, (p1[0], p2[1]), (p2[0], p1[1]), col, 1, cv2.LINE_AA)
                if k == self.hover:
                    cv2.rectangle(canvas, (p1[0] - 2, p1[1] - 2), (p2[0] + 2, p2[1] + 2), COL_HOVER, 1)
        for x, y in rec["terlewat"]:
            sx, sy = self.to_scr(x, y)
            c = (int(sx), int(sy))
            cv2.circle(canvas, c, MARK_R, COL_MISS, 2, cv2.LINE_AA)
            cv2.line(canvas, (c[0] - MARK_R, c[1]), (c[0] + MARK_R, c[1]), COL_MISS, 1)
            cv2.line(canvas, (c[0], c[1] - MARK_R), (c[0], c[1] + MARK_R), COL_MISS, 1)
        # bilah info
        cv2.rectangle(canvas, (0, 0), (self.vw, BAR), (30, 30, 30), -1)
        tp, fp, fn = self.counts()
        n_done = sum(self.ver["frames"][r["file"]]["hasil"][m]["status"] == "selesai" for r, m in self.screens)
        done = rec["status"] == "selesai"
        txt = (f"{self.cam}  frame {self.row['no']}/{len(self.rows)} (segmen {self.row['segmen']})  {self.label()}  "
               f"| benar {tp}  salah {fp}  terlewat {fn}  | [{'SELESAI' if done else 'belum'}]  "
               f"layar selesai {n_done}/{len(self.screens)}  zoom {self.scale:.2f}x  h=bantuan")
        cv2.putText(canvas, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (80, 255, 80) if done else (255, 255, 255), 1, cv2.LINE_AA)
        if self.msg:
            cv2.putText(canvas, self.msg, (8, self.vh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        if self.show_help:
            self._draw_help(canvas)
        return canvas

    def _draw_help(self, canvas):
        doc = __doc__
        lines = [l for l in doc[doc.index("ATURAN"):].splitlines() if l.strip()]
        h = 18 * len(lines) + 20
        overlay = canvas.copy()
        cv2.rectangle(overlay, (20, BAR + 10), (min(self.vw - 20, 980), BAR + 10 + h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.8, canvas, 0.2, 0, canvas)
        for k, l in enumerate(lines):
            cv2.putText(canvas, l.rstrip(), (30, BAR + 28 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------ edit
    def box_at(self, x, y):
        boxes = self.rec["kotak"]
        hits = [((b[2] - b[0]) * (b[3] - b[1]), k) for k, b in enumerate(boxes)
                if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        return min(hits)[1] if hits else None

    def mark_at(self, sx, sy):
        for k, (x, y) in enumerate(self.rec["terlewat"]):
            mx, my = self.to_scr(x, y)
            if abs(mx - sx) <= MARK_R + 3 and abs(my - sy) <= MARK_R + 3:
                return k
        return None

    def push_undo(self):
        self.undo.append(copy.deepcopy(self.rec))
        self.undo = self.undo[-50:]
        self.dirty = True

    def on_mouse(self, event, sx, sy, flags, _=None):
        x, y = self.to_img(sx, sy)
        if event == cv2.EVENT_MOUSEWHEEL:
            # delta roda ada di 16 bit atas flags (bertanda): positif = roda ke atas
            self.zoom(sx, sy, 1.25 if flags > 0 else 0.8)
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.msg = ""
            k = None if flags & cv2.EVENT_FLAG_SHIFTKEY else self.box_at(x, y)
            self.push_undo()
            if k is not None:
                s = self.rec["salah"]
                if k in s:
                    s.remove(k)
                else:
                    s.append(k)
                    s.sort()
            else:
                h, w = self.img.shape[:2]
                if 0 <= x < w and 0 <= y < h:
                    self.rec["terlewat"].append([round(x, 1), round(y, 1)])
                else:
                    self.undo.pop()
        elif event in (cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN):
            self.drag = dict(start=(sx, sy), last=(sx, sy))
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drag:
                lx, ly = self.drag["last"]
                self.ox -= (sx - lx) / self.scale
                self.oy -= (sy - ly) / self.scale
                self.drag["last"] = (sx, sy)
            else:
                self.hover = self.box_at(x, y)
        elif event in (cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP) and self.drag:
            d, self.drag = self.drag, None
            moved = abs(sx - d["start"][0]) + abs(sy - d["start"][1])
            if event == cv2.EVENT_RBUTTONUP and moved < 5:
                k = self.mark_at(sx, sy)
                if k is not None:
                    self.push_undo()
                    self.rec["terlewat"].pop(k)

    def on_key(self, key) -> bool:
        if key < 0:
            return True
        ch = key & 0xFF
        if key == 2555904:
            ch = ord("n")
        elif key == 2424832:
            ch = ord("p")
        if ch in (ord("q"), 27):
            return False
        if ch in (13, 10):
            self.rec["status"] = "selesai"
            self.dirty = True
            self.save()
            self.msg = f"frame {self.row['no']}, {self.label()} ditandai selesai"
            self.go(self.i + 1)
        elif ch in (ord("n"), 32):
            self.save()
            self.go(self.i + 1)
        elif ch == ord("p"):
            self.save()
            self.go(self.i - 1)
        elif ch == ord("u"):
            if self.undo:
                self.ver["frames"][self.row["file"]]["hasil"][self.method] = self.undo.pop()
                self.dirty = True
                self.msg = "undo"
        elif ch == ord("g"):
            self.bright = not self.bright
        elif ch == ord("b"):
            self.show_boxes = not self.show_boxes
        elif ch == ord("r"):
            self.show_zone = not self.show_zone
        elif ch == ord("f"):
            self.fit()
        elif ch == ord("h"):
            self.show_help = not self.show_help
        elif ch == ord("j"):
            for j, (r, m) in enumerate(self.screens):
                if self.ver["frames"][r["file"]]["hasil"][m]["status"] != "selesai":
                    self.save()
                    self.go(j)
                    break
            else:
                self.msg = "semua layar sudah selesai"
        elif ch == ord("s"):
            self.save()
            self.msg = "tersimpan"
        return True

    def save(self):
        if self.dirty:
            save_ver(self.cam, self.ver)
            self.dirty = False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    config.add_camera_arg(ap, allow_all=False, default="d57")
    ap.add_argument("--mulai", type=int, default=1, help="nomor frame awal (mulai 1)")
    args = ap.parse_args()

    rows = load_index(args.kamera)
    print(f"Menjalankan TIP, BS, dan usulan pada {len(rows)} frame {args.kamera} ...")
    boxes = compute_boxes(args.kamera, rows)
    ver, changed = load_ver(args.kamera, rows, boxes)
    if changed:
        print(f"PERHATIAN: hasil deteksi berubah sejak diverifikasi, layar ini perlu dicek ulang: {changed}")
    save_ver(args.kamera, ver)
    sw, sh = screen_size()
    vf = Verifier(args.kamera, rows, ver, (int(sw * 0.92), int(sh * 0.85)), start=max(0, args.mulai - 1))

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, vf.on_mouse)
    print(f"Verifikasi {args.kamera}: {len(vf.screens)} layar ({len(rows)} frame x {len(methods.METHODS)} hasil). "
          "Tekan h di jendela untuk bantuan, q untuk simpan & keluar.")
    while True:
        cv2.imshow(WIN, vf.render())
        if not vf.on_key(cv2.waitKeyEx(15)):
            break
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
    vf.dirty = True
    vf.save()
    cv2.destroyAllWindows()
    n_done = sum(ver["frames"][r["file"]]["hasil"][m]["status"] == "selesai" for r, m in vf.screens)
    print(f"Tersimpan: {ver_path(args.kamera)} ({n_done}/{len(vf.screens)} layar selesai)")


if __name__ == "__main__":
    main()
