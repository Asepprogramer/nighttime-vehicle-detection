"""
Modul 5 - Penilaian: Accuracy, Precision, Recall, F1 dari verifikasi manual.

    python evaluate.py

Cara penilaian mengikuti paper EMITTER 1141 (Anwar dkk.): hasil deteksi setiap metode
diperiksa manual frame demi frame (verify.py), tanpa kotak ground truth yang digambar.
Dari verifikasi itu:
  TP = kotak deteksi yang benar
  FP = kotak deteksi yang salah
  FN = kendaraan di zona yang tidak mendapat kotak benar (terlewat)
  Accuracy  = TP / (TP + FP + FN) x 100%      (Eq. 6 paper 1141)
  Precision = TP / (TP + FP) x 100%           (Eq. 7)
  Recall    = TP / (TP + FN) x 100%           (Eq. 8)
  F1-score  = 2 x Precision x Recall / (Precision + Recall)
Jumlah TP, FP, FN dijumlahkan atas semua frame. Hanya frame yang ketiga hasilnya sudah
diverifikasi (status selesai) yang dipakai, supaya ketiga metode dinilai pada frame yang sama.
Hasil: hasil/tabel.md, hasil/hasil.csv, hasil/segmen.csv.
"""
import csv
import json

import config
import methods
from frames import load_index

METHODS = methods.METHODS


def score(tp: int, fp: int, fn: int) -> dict:
    acc = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(TP=tp, FP=fp, FN=fn, Accuracy=acc, Precision=p, Recall=r, F1=f1)


def load_counts(cam: str) -> tuple[list[dict], int]:
    """Per frame yang lengkap diverifikasi: {file, segmen, metode: (tp, fp, fn)}."""
    p = config.VERIFY_DIR / f"{cam}.json"
    rows = load_index(cam)
    if not p.exists():
        return [], len(rows)
    with open(p, encoding="utf-8") as f:
        ver = json.load(f)
    out = []
    for r in rows:
        hasil = ver["frames"].get(r["file"], {}).get("hasil", {})
        if not all(hasil.get(m, {}).get("status") == "selesai" for m in METHODS):
            continue
        rec = dict(file=r["file"], segmen=r["segmen"])
        for m in METHODS:
            h = hasil[m]
            fp = len(h["salah"])
            rec[m] = (len(h["kotak"]) - fp, fp, len(h["terlewat"]))
        out.append(rec)
    return out, len(rows)


def total(recs: list[dict], m: str) -> dict:
    return score(*(sum(r[m][k] for r in recs) for k in range(3)))


def pct(x: float) -> str:
    return f"{100 * x:.2f}"


def main():
    rows_all, rows_seg, L = [], [], ["# Hasil penilaian deteksi (verifikasi manual)", "",
                                     "Accuracy = TP/(TP+FP+FN), Precision = TP/(TP+FP), Recall = TP/(TP+FN), "
                                     "F1 = 2PR/(P+R), seperti paper EMITTER 1141. Semua metode memakai parameter "
                                     "tetap tanpa training/tuning.", ""]
    per_cam = {}
    for cam in config.CAMERAS:
        recs, n_all = load_counts(cam)
        if not recs:
            print(f"[{cam}] belum ada frame yang ketiga hasilnya selesai diverifikasi (python verify.py --kamera {cam}).")
            continue
        per_cam[cam] = {m: total(recs, m) for m in METHODS}
        L += [f"## Kamera {cam} ({config.CAMERAS[cam]['nama']}), {len(recs)} dari {n_all} frame", "",
              "| Metode | TP | FP | FN | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) |",
              "|---|---|---|---|---|---|---|---|"]
        for m in METHODS:
            s = per_cam[cam][m]
            rows_all.append(dict(kamera=cam, metode=m, n_frame=len(recs), **s))
            L.append(f"| {m} | {s['TP']} | {s['FP']} | {s['FN']} | {pct(s['Accuracy'])} | {pct(s['Precision'])} | "
                     f"{pct(s['Recall'])} | {pct(s['F1'])} |")
        L += ["", f"### {cam} per segmen waktu", "",
              "| Segmen | Frame | " + " | ".join(f"{m} Acc (%) | {m} F1 (%)" for m in METHODS) + " |",
              "|---|---|" + "---|" * (2 * len(METHODS))]
        for seg, name in enumerate(config.SEGMENT_NAMES, 1):
            sub = [r for r in recs if r["segmen"] == seg]
            if not sub:
                continue
            cells = []
            for m in METHODS:
                s = total(sub, m)
                rows_seg.append(dict(kamera=cam, segmen=seg, nama_segmen=name, metode=m, n_frame=len(sub), **s))
                cells += [pct(s["Accuracy"]), pct(s["F1"])]
            L.append(f"| {seg} ({name}) | {len(sub)} | " + " | ".join(cells) + " |")
        L.append("")
    if not per_cam:
        raise SystemExit("Belum ada hasil verifikasi. Jalankan `python verify.py --kamera d57` dulu.")
    if len(per_cam) > 1:
        L += ["## Rata-rata kedua kamera", "",
              "| Metode | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) |", "|---|---|---|---|---|"]
        for m in METHODS:
            vals = {k: sum(per_cam[c][m][k] for c in per_cam) / len(per_cam)
                    for k in ("Accuracy", "Precision", "Recall", "F1")}
            L.append(f"| {m} | {pct(vals['Accuracy'])} | {pct(vals['Precision'])} | {pct(vals['Recall'])} | "
                     f"{pct(vals['F1'])} |")
        L.append("")
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, data in (("hasil.csv", rows_all), ("segmen.csv", rows_seg)):
        with open(config.OUT_DIR / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            for r in data:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    with open(config.OUT_DIR / "tabel.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))
    print(f"-> {config.OUT_DIR / 'tabel.md'}, hasil.csv, segmen.csv")


if __name__ == "__main__":
    main()
