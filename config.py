"""
Pengaturan bersama semua skrip: deteksi kendaraan malam hari berbasis kotak.

Semua path relatif dihitung dari folder file ini, jadi skrip bisa dijalankan
dari folder mana pun. Video tidak disalin: dibaca langsung dari ../data.
"""
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "data"

# --------------------------------------------------------------------------- #
# Kamera
# --------------------------------------------------------------------------- #
CAMERAS = {
    "d57": {
        "video": DATA / "D57_20260827182614.mp4",
        "nama": "Pettarani - Andi Djemma",
    },
    "d83": {
        "video": DATA / "D83_20260827185818.mp4",
        "nama": "Alauddin - Talasalapang",
    },
}

# --------------------------------------------------------------------------- #
# Frame evaluasi (Modul 1)
# --------------------------------------------------------------------------- #
N_FRAMES = 50          # frame evaluasi per video, diambil merata sepanjang video
SKIP_EDGE_S = 30.0     # 30 detik awal dan akhir video tidak dipakai

# Latar referensi = median temporal frame yang jauh dari frame evaluasi (Modul 2).
# Posisi relatif di dalam tiap selang antar-frame evaluasi (0..1, frame evaluasi di 0.5).
REF_OFFSETS = (0.1, 0.3, 0.7, 0.9)

# --------------------------------------------------------------------------- #
# Segmen waktu (analisis per bagian video) dan klip uji video (Modul 7)
# --------------------------------------------------------------------------- #
# Setiap video dibagi 3 segmen sama panjang. Akurasi dilaporkan per segmen dari frame
# evaluasi yang jatuh di segmen itu; setiap segmen juga punya satu klip video kontinu
# (di tengah segmen) untuk uji waktu proses dan video hasil berkotak.
SEGMENT_NAMES = ("awal", "tengah", "akhir")
CLIP_S = 180.0          # panjang klip uji video per segmen (detik)

# --------------------------------------------------------------------------- #
# Folder
# --------------------------------------------------------------------------- #
FRAMES_DIR = BASE / "frames"   # frames/<kamera>/<kamera>_NN.png + index.csv
REF_DIR = BASE / "ref"         # ref/<kamera>.png (latar referensi)
ROI_DIR = BASE / "roi"         # roi/<kamera>.json (zona evaluasi)
VERIFY_DIR = BASE / "verifikasi"   # verifikasi/<kamera>.json (verifikasi manual hasil deteksi)
OUT_DIR = BASE / "hasil"       # tabel dan CSV hasil
VIDEO_OUT = OUT_DIR / "video"  # video hasil berkotak per klip segmen
FIG_DIR = BASE / "fig"         # gambar untuk paper


def cameras(name: str) -> list[str]:
    """Daftar kamera dari argumen --kamera ('semua' = semua kamera)."""
    if name == "semua":
        return list(CAMERAS)
    if name not in CAMERAS:
        raise SystemExit(f"Kamera {name!r} tidak dikenal. Pilihan: {', '.join(CAMERAS)}, semua")
    return [name]


def add_camera_arg(parser, allow_all: bool = True, default: str = "semua") -> None:
    choices = list(CAMERAS) + (["semua"] if allow_all else [])
    parser.add_argument("--kamera", choices=choices, default=default,
                        help="kamera yang diproses" + (" ('semua' = semua kamera)" if allow_all else ""))


def segment_bounds(duration: float) -> list[tuple[float, float]]:
    """Batas waktu (mulai, selesai) setiap segmen, dalam detik."""
    n = len(SEGMENT_NAMES)
    return [(k * duration / n, (k + 1) * duration / n) for k in range(n)]


def segment_of(t: float, duration: float) -> int:
    """Nomor segmen (1, 2, 3) untuk waktu t."""
    n = len(SEGMENT_NAMES)
    return min(n, int(t / (duration / n)) + 1)


def clip_window(duration: float, seg: int) -> tuple[float, float]:
    """Klip uji video sepanjang CLIP_S di tengah segmen `seg` (1-based)."""
    a, b = segment_bounds(duration)[seg - 1]
    mid = (a + b) / 2
    return max(a, mid - CLIP_S / 2), min(b, mid + CLIP_S / 2)


def fmt_time(t: float) -> str:
    """Detik -> 'm:ss.s' atau 'h:mm:ss'."""
    t = max(0.0, float(t))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:04.1f}" if h else f"{int(m)}:{s:04.1f}"
