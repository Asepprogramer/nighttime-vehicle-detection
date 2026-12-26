"""
Modul 5 - Metode deteksi: TIP (paper), BS (paper), dan metode usulan.

Ketiga metode hanya berbeda di tahap pra-pemrosesan (menghasilkan citra biner). Tahap
sesudahnya sama untuk semua metode, seperti paper referensi yang memakai tahap
"mask application + countNonZero + threshold" yang sama untuk kedua metodenya:

    citra biner AND area proses (ROI)
    -> connected components (8-tetangga)
    -> kotak setiap komponen yang jumlah piksel non-zero-nya >= A_min   (Eq. 1 paper)

A_min (luas minimum) TETAP: 200 px pada resolusi 720p, diskalakan dengan luas frame
(200 px untuk d83 1280x720, 450 px untuk d57 1920x1080). Nilai ini setara kendaraan terkecil
yang relevan, yaitu motor di ujung jauh zona (sekitar 15x25 px pada 720p, minimal separuh
kotaknya terisi foreground). Hanya kotak yang titik tengah-bawahnya di zona evaluasi yang
dilaporkan sebagai deteksi (detect_final).

Semua metode memakai parameter TETAP. Tidak ada training maupun tuning: frame langsung
diproses, seperti paper referensi.

Metode usulan (NWBS: Night-robust Weber-gradient Background Subtraction):
  1. crop ke persegi area proses, grayscale dulu, lalu pyrDown
     (blur Gaussian 5x5 + perkecil 1/2 dalam satu operasi)            -> lebih cepat
  2. kontras Weber: selisih citra log (LUT) frame dan latar            -> kendaraan gelap
  3. gerbang struktur: gradien Sobel dari selisih log; perubahan        -> silau, pantulan,
     yang halus (sorot lampu, pantulan, bayangan) ditolak                  bayangan ditolak
     (hibrida: tepi/struktur ala TIP pada selisih ala BS)
  4. closing kecil untuk menyatukan pecahan satu kendaraan
Setiap tahap bisa ditampilkan untuk gambar tahapan (figures.py tahap).
"""
import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Tahap bersama: citra biner -> kotak
# --------------------------------------------------------------------------- #
def component_boxes(mask: np.ndarray, scale: float = 1.0, offset=(0, 0)) -> np.ndarray:
    """Kotak semua komponen terhubung: array Nx5 (x1, y1, x2, y2, luas) di koordinat frame asli.

    mask    : citra biner (uint8, 0/255), bisa hasil resolusi diperkecil dan/atau crop
    scale   : faktor resolusi mask terhadap frame asli (0.5 = setengah)
    offset  : posisi (x, y) pojok kiri atas mask di frame asli (bila di-crop)
    Luas = jumlah piksel non-zero komponen (Eq. 1 paper), dikonversi ke piksel frame asli.
    Ambang A_min diterapkan sesudahnya (detect_final).
    """
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros((0, 5))
    st = st[1:].astype(np.float64)
    inv = 1.0 / scale
    ox, oy = offset
    x, y, w, h, a = st[:, 0], st[:, 1], st[:, 2], st[:, 3], st[:, 4]
    return np.stack([x * inv + ox, y * inv + oy, (x + w) * inv + ox, (y + h) * inv + oy, a * inv * inv], axis=1)


A_MIN_720 = 200          # px pada resolusi 720p


def a_min_for(frame_shape) -> float:
    """A_min tetap untuk resolusi frame ini (diskalakan dengan luas frame terhadap 720p)."""
    return A_MIN_720 * (frame_shape[0] / 720) ** 2


def bottom_in_zone(boxes: np.ndarray, eval_mask: np.ndarray) -> np.ndarray:
    """Titik tengah-bawah kotak (titik kontak dengan jalan) ada di zona evaluasi?"""
    if len(boxes) == 0:
        return np.zeros(0, bool)
    h, w = eval_mask.shape
    cx = np.clip(((boxes[:, 0] + boxes[:, 2]) / 2).astype(int), 0, w - 1)
    cy = np.clip((boxes[:, 3] - 1).astype(int), 0, h - 1)
    return eval_mask[cy, cx] > 0


def detect_final(method, frame, eval_mask) -> np.ndarray:
    """Kotak deteksi akhir (Nx4, x1 y1 x2 y2): luas >= A_min dan berada di zona evaluasi."""
    b = method.detect(frame)
    b = b[b[:, 4] >= a_min_for(frame.shape)]
    return b[bottom_in_zone(b, eval_mask), :4]


class Method:
    name = "?"

    def mask(self, frame):
        """(citra biner, skala, offset)."""
        raise NotImplementedError

    def detect(self, frame) -> np.ndarray:
        """Semua kotak kandidat (Nx5), sebelum ambang A_min."""
        m, s, off = self.mask(frame)
        return component_boxes(m, s, off)


# --------------------------------------------------------------------------- #
# Metode 1: Traditional Image Processing (paper referensi, Gambar 4)
# --------------------------------------------------------------------------- #
class TIP(Method):
    """grayscale -> Gaussian blur 3x3 (sigma 1) -> adaptive threshold -> median blur 5
    -> dilasi 3x3. Parameter sama dengan paper referensi."""
    name = "TIP"

    def __init__(self, proc_mask: np.ndarray, block: int = 25, c: int = 16):
        self.proc = proc_mask
        self.block, self.c = block, c
        self.kernel = np.ones((3, 3), np.uint8)

    def stages(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)                                   # Eq. (2)
        blur = cv2.GaussianBlur(gray, (3, 3), 1)
        thr = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, self.block, self.c)           # Eq. (3)
        med = cv2.medianBlur(thr, 5)
        dil = cv2.dilate(med, self.kernel, iterations=1)                                 # Eq. (4)
        masked = cv2.bitwise_and(dil, self.proc)
        return dict(gray=gray, blur=blur, threshold=thr, median=med, dilasi=dil, mask=masked)

    def mask(self, frame):
        return self.stages(frame)["mask"], 1.0, (0, 0)


# --------------------------------------------------------------------------- #
# Metode 2: Background Subtraction (paper referensi, Algoritma 1)
# --------------------------------------------------------------------------- #
class BS(Method):
    """|frame - latar| (BGR) -> grayscale -> threshold 50. Parameter sama dengan paper."""
    name = "BS"

    def __init__(self, ref: np.ndarray, proc_mask: np.ndarray, thr: int = 50):
        self.ref = ref
        self.proc = proc_mask
        self.thr = thr

    def stages(self, frame):
        diff = cv2.absdiff(frame, self.ref)                                              # Eq. (5)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)                                    # Eq. (2)
        thr = cv2.threshold(gray, self.thr, 255, cv2.THRESH_BINARY)[1]                   # Eq. (3)
        masked = cv2.bitwise_and(thr, self.proc)
        return dict(selisih=diff, gray=gray, threshold=thr, mask=masked)

    def mask(self, frame):
        return self.stages(frame)["mask"], 1.0, (0, 0)


# --------------------------------------------------------------------------- #
# Metode 3: usulan
# --------------------------------------------------------------------------- #
# Parameter TETAP, ditetapkan sekali tanpa tuning/training, mengikuti skala paper referensi:
# kernel 3 dan 5 seperti dilasi 3x3 dan median 5 pada TIP, dan ambang selisih yang setara
# ambang 50 BS paper pada intensitas jalan malam (lihat README, bagian Metode).
PARAMS = dict(
    levels=1,        # jumlah pyrDown (1 = setengah resolusi, 0 = resolusi asli)
    crop=True,       # proses hanya persegi pembungkus area proses
    weber=True,      # selisih di domain log (kontras Weber); False = selisih linear
    c=8.0,           # konstanta log(v + c): membatasi penguatan derau di piksel sangat gelap
    t_d=40,          # ambang |selisih| (skala 0-255 domain log)
    gate=True,       # gerbang struktur (gradien selisih)
    t_s=24,          # ambang (|Sx| + |Sy|)/2 dari selisih (Sobel 3x3)
    k_gate=3,        # ukuran dilasi gerbang (px pada resolusi 1/2)
    k_close=5,       # ukuran closing akhir (px pada resolusi 1/2), 0 = tanpa closing
)


def _odd(k: float) -> int:
    k = max(1, int(round(k)))
    return k + 1 - k % 2


class Proposed(Method):
    name = "Usulan"

    def __init__(self, ref: np.ndarray, proc_mask: np.ndarray, **params):
        p = dict(PARAMS)
        p.update(params)
        self.p = p
        h, w = proc_mask.shape
        x1, y1, x2, y2 = self._crop_rect(proc_mask) if p["crop"] else (0, 0, w, h)
        self.offset = (x1, y1)
        self.rect = (x1, y1, x2, y2)
        self.scale = 0.5 ** p["levels"]
        # LUT log: l(v) = 255 * log(1 + v/c) / log(1 + 255/c)
        v = np.arange(256, dtype=np.float64)
        if p["weber"]:
            self.lut = np.round(255 * np.log1p(v / p["c"]) / np.log1p(255 / p["c"])).astype(np.uint8)
        else:
            self.lut = v.astype(np.uint8)
        # semua besaran latar dihitung sekali saja
        self.ref_l = self._prep(ref)
        self.proc = self._down(proc_mask[y1:y2, x1:x2], nearest=True)
        self.k_gate = self._kernel(p["k_gate"])
        self.k_close = self._kernel(p["k_close"])

    # ---------------------------------------------------------------- persiapan
    @staticmethod
    def _crop_rect(proc_mask):
        ys, xs = np.nonzero(proc_mask)
        # sisi persegi dibulatkan ke kelipatan 4 supaya pyrDown tidak menggeser koordinat
        x1, y1 = (int(xs.min()) // 4) * 4, (int(ys.min()) // 4) * 4
        x2 = min(proc_mask.shape[1], -(-(int(xs.max()) + 1) // 4) * 4)
        y2 = min(proc_mask.shape[0], -(-(int(ys.max()) + 1) // 4) * 4)
        return x1, y1, x2, y2

    def _kernel(self, k):
        """Kernel elips; ukuran k didefinisikan pada resolusi 1/2 lalu disesuaikan dengan
        resolusi proses supaya ukuran fisiknya tetap sama."""
        if k <= 1:
            return None
        k = _odd(k * 2 * self.scale)
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)) if k > 1 else None

    def _down(self, img, nearest=False):
        for _ in range(self.p["levels"]):
            img = img[::2, ::2] if nearest else cv2.pyrDown(img)
        return np.ascontiguousarray(img)

    def _prep(self, frame):
        """crop -> grayscale -> pyrDown -> LUT log."""
        x1, y1, x2, y2 = self.rect
        gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        return cv2.LUT(self._down(gray), self.lut)

    # ---------------------------------------------------------------- proses
    def stages(self, frame):
        p = self.p
        cur = self._prep(frame)
        d = cv2.subtract(cur, self.ref_l, dtype=cv2.CV_16S)                    # selisih bertanda
        mag = cv2.convertScaleAbs(d)                                             # |selisih|
        a = cv2.threshold(mag, p["t_d"], 255, cv2.THRESH_BINARY)[1]
        out = dict(log=cur, selisih=mag, ambang=a)
        if p["gate"]:
            gx = cv2.Sobel(d, cv2.CV_16S, 1, 0, ksize=3)
            gy = cv2.Sobel(d, cv2.CV_16S, 0, 1, ksize=3)
            s = cv2.addWeighted(cv2.convertScaleAbs(gx), 0.5, cv2.convertScaleAbs(gy), 0.5, 0)  # (|Sx|+|Sy|)/2
            st = cv2.threshold(s, p["t_s"], 255, cv2.THRESH_BINARY)[1]
            g = cv2.dilate(st, self.k_gate) if self.k_gate is not None else st
            fg = cv2.bitwise_and(a, g)
            out.update(struktur=s, gerbang=g, tergerbang=fg)
        else:
            fg = a
        fg = cv2.bitwise_and(fg, self.proc)
        if self.k_close is not None:
            fg = cv2.bitwise_and(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close), self.proc)
        out["mask"] = fg
        return out

    def mask(self, frame):
        return self.stages(frame)["mask"], self.scale, self.offset


# --------------------------------------------------------------------------- #
# Daftar metode untuk penilaian dan uji video
# --------------------------------------------------------------------------- #
METHODS = ("TIP", "BS", "Usulan")


def build(name: str, ref, proc_mask) -> Method:
    """Objek metode dari namanya: 'TIP', 'BS', atau 'Usulan'. Semua parameter tetap."""
    if name == "TIP":
        return TIP(proc_mask)
    if name == "BS":
        return BS(ref, proc_mask)
    if name == "Usulan":
        return Proposed(ref, proc_mask)
    raise ValueError(f"metode tidak dikenal: {name}")
