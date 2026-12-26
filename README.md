# Deteksi Kendaraan Malam Hari Berbasis Kotak

Perbandingan **Traditional Image Processing (TIP)** dan **Background Subtraction (BS)**
seperti paper referensi (Anwar dkk., IJCS 53(1), 2026), ditambah **metode usulan** untuk
kondisi malam hari. Fokus penelitian hanya **deteksi objek**: setiap objek di badan jalan
diberi satu bounding box. Tidak ada counting dan tidak ada klasifikasi.

- **Tanpa training dan tanpa tuning.** Ketiga metode memakai parameter tetap dan langsung
  memproses frame (pra-pemrosesan → citra biner → kotak).
- **Tanpa ground truth yang digambar.** Penilaian mengikuti paper EMITTER 1141 (Anwar dkk.):
  hasil deteksi tiap metode **diverifikasi manual frame demi frame**, lalu dihitung
  **Accuracy, Precision, Recall, dan F1-score**.

## Daftar isi

- [Ringkasan novelty](#ringkasan-novelty)
- [Data dan protokol pengujian](#data-dan-protokol-pengujian)
- [Alur kerja](#alur-kerja)
- [Metode](#metode)
- [Penilaian](#penilaian)
- [Panduan verifikasi](#panduan-verifikasi)
- [Struktur folder](#struktur-folder)
- [Hal yang perlu dilaporkan di paper](#hal-yang-perlu-dilaporkan-di-paper)

## Ringkasan novelty

Paper referensi menutup dengan saran *"hybrid approaches to leverage the strengths of both
techniques while investigating optimization strategies for even faster processing"*. Metode
usulan menjawab dua hal itu untuk kondisi malam hari:

| Masalah malam hari | TIP (paper) | BS (paper) | Komponen usulan |
|---|---|---|---|
| Kendaraan gelap di jalan gelap | tepi lemah, terpecah | selisih < 50, terlewat | selisih kontras **Weber** (domain log) |
| Silau, sorot lampu, pantulan jalan basah, bayangan | – | jadi objek palsu / kotak membesar | **gerbang struktur**: gradien dari selisih (hibrida TIP + BS) |
| Struktur statis (marka, teks, trotoar) | jadi objek palsu | – | hilang karena memakai latar |
| Waktu proses | paling lambat | ekstraksi kotak lambat (mask resolusi penuh berderau) | **crop + grayscale dulu + pyrDown** (blur dan perkecil dalam satu operasi) |

## Data dan protokol pengujian

| Kamera | Video (di `../data`) | Resolusi, fps | Durasi |
|---|---|---|---|
| `d57` | `D57_20260827182614.mp4` (Pettarani - Andi Djemma) | 1920x1080, 25 | 39:33 |
| `d83` | `D83_20260827185818.mp4` (Alauddin - Talasalapang) | 1280x720, 25 | 2:36:00 |

Setiap video dibagi **3 segmen sama panjang** (awal, tengah, akhir), karena pencahayaan dan
kepadatan lalu lintas berubah sepanjang malam.

| | Penilaian akurasi | Uji video |
|---|---|---|
| Data | 50 frame/video, merata sepanjang video | 1 klip kontinu 3 menit di tengah tiap segmen |
| Per segmen | d57: 16 / 18 / 16 frame, d83: 17 / 16 / 17 frame | d57: 5:05, 18:16, 31:27; d83: 24:30, 1:16:30, 2:08:30 |
| Hasil | Accuracy, Precision, Recall, F1 (total dan per segmen) | waktu proses semua frame, video mosaik berkotak |

## Alur kerja

Langkah 1 sampai 3 **sudah dijalankan**. Langkah 4 dikerjakan manual. Langkah 5 sampai 7
dijalankan setelah verifikasi selesai.

| Langkah | Perintah | Hasil |
|---|---|---|
| 1. Frame evaluasi | `python frames.py --kamera semua` | `frames/<kamera>/` (50 PNG + `index.csv`) |
| 2. Latar referensi | `python background.py --kamera semua` | `ref/<kamera>.png` |
| 3. Zona evaluasi | `python roi.py cek --kamera semua` | `roi/<kamera>.json`, `fig/roi_<kamera>.png` |
| **4. Verifikasi manual** | `python verify.py --kamera d57` lalu `--kamera d83` | `verifikasi/<kamera>.json` |
| 5. Penilaian | `python evaluate.py` | `hasil/tabel.md`, `hasil.csv`, `segmen.csv` |
| 6a. Waktu proses per segmen | `python benchmark.py --kamera semua` | `hasil/benchmark.md`, `.csv`, `.json` |
| 6b. Video hasil berkotak | `python benchmark.py --kamera semua --video` | `hasil/video/<kamera>_segmen<k>_<nama>.mp4` |
| 7. Gambar | `python figures.py semua` | `fig/*.png`, `fig/*.pdf` |

### 1. Frame evaluasi: `frames.py`

Dari setiap video diambil 50 frame merata (tanpa 30 detik awal dan akhir), disimpan sebagai
PNG lossless. Setiap frame diberi nomor segmen (1 = awal, 2 = tengah, 3 = akhir).

### 2. Latar referensi: `background.py`

Paper referensi memakai satu foto parkiran kosong. Jalan raya di malam hari hampir tidak
pernah kosong, jadi latar disusun dari **median temporal 200 frame** yang tersebar di
sepanjang video dan tidak pernah sama dengan frame evaluasi. Gambar di
`../data/data jalan kosong` tidak dipakai karena latar d57 di sana (median 60 detik) masih
memuat motor "hantu" di lajur dekat, yang akan terdeteksi sebagai objek palsu di setiap frame.

### 3. Zona evaluasi: `roi.py`

`roi/<kamera>.json` berisi polygon badan jalan kedua ruas (garis biru muda). Hanya kotak yang
**titik tengah-bawahnya** (titik kontak dengan jalan) ada di dalam zona yang dinilai, dan
hanya kendaraan di dalam zona yang bisa dihitung terlewat. Ruas yang terlalu jauh, trotoar,
dan teks OSD kamera tidak dimasukkan.

### 4. Verifikasi manual: `verify.py`

Untuk setiap frame, hasil ketiga metode ditampilkan satu per satu **tanpa nama metode**
("Hasil 1/2/3", urutan diacak per frame) supaya penilaian adil. Anda cukup:

- klik kotak yang **salah** (berubah merah); kotak yang tidak diklik dianggap benar;
- klik kendaraan di zona yang **terlewat** (penanda kuning);
- tekan **Enter** bila layar itu sudah diperiksa.

Totalnya 300 layar (50 frame × 3 hasil × 2 kamera). Pekerjaan tersimpan otomatis; tekan `q`
untuk berhenti dan `j` untuk melanjutkan dari layar pertama yang belum selesai. Aturannya ada
di [Panduan verifikasi](#panduan-verifikasi).

### 5. Penilaian: `evaluate.py`

Menghitung Accuracy, Precision, Recall, dan F1 per kamera, per segmen, dan rata-rata kedua
kamera, dari frame yang ketiga hasilnya sudah diverifikasi (supaya ketiga metode dinilai pada
frame yang sama).

### 6. Uji video per segmen: `benchmark.py`

Ketiga metode memproses **setiap frame** klip 3 menit di tengah tiap segmen (±4.500 frame per
klip). Waktu decode video tidak dihitung, dan ketiga metode memproses frame yang sama secara
bergiliran. *pra* = pra-pemrosesan saja; *penuh* = sampai daftar kotak.

- **6a, waktu proses**: T_avg, FPS, T_min, T_max, T_total untuk gabungan tiga klip (seperti
  Tabel III paper), ditambah T_avg dan FPS per segmen. `--ulang 3` mengulang pengukuran, dan
  `--thread 1` mengukur kondisi satu inti. **Jalankan dengan charger terpasang dan aplikasi
  lain ditutup.**
- **6b, video hasil** (`--video`): mosaik TIP | BS | Usulan dengan kotak yang sama seperti
  yang dinilai, H.264 ±30 MB per klip. Waktu proses tidak dilaporkan pada mode ini karena
  encoder video ikut memakai CPU.

Klip tidak menghitung jumlah kendaraan; klip hanya dipakai untuk waktu proses dan tampilan.

### 7. Gambar: `figures.py`

| Gambar | Isi |
|---|---|
| `fig/tahap_<kamera>_<metode>` | tahapan pra-pemrosesan tiap metode (seperti Gambar 4 dan 7 paper IJCS) |
| `fig/deteksi_<kamera>` | hasil ketiga metode berdampingan: benar hijau, salah merah, terlewat kuning |
| `fig/segmen` | Accuracy dan F1 per segmen waktu |
| `fig/kecepatan` | F1 vs FPS (akurasi vs kecepatan) |
| `fig/roi_<kamera>` | zona evaluasi |

## Metode

Ketiga metode berbagi tahap akhir yang sama, seperti paper referensi yang berbagi tahap
*mask application + countNonZero + threshold*:

```
citra biner AND area proses -> connected components (8-tetangga)
-> kotak setiap komponen dengan jumlah piksel non-zero >= A_min          (Eq. 1 paper IJCS)
-> hanya kotak yang titik tengah-bawahnya di zona evaluasi
```

**A_min tetap**: 200 px pada resolusi 720p, diskalakan dengan luas frame (200 px untuk d83,
450 px untuk d57). Nilai ini setara kendaraan terkecil yang relevan, yaitu motor di ujung
jauh zona (sekitar 15×25 px pada 720p, minimal separuh kotaknya terisi foreground).

### TIP (replikasi paper IJCS, Gambar 4)

grayscale (Eq. 2) → Gaussian blur 3×3, σ = 1 → adaptive threshold Gaussian (blok 25, C 16,
biner terbalik) → median blur 5 → dilasi 3×3 (Eq. 4).

### BS (replikasi paper IJCS, Algoritma 1)

|frame − latar| per kanal BGR (Eq. 5) → grayscale (Eq. 2) → threshold 50 (Eq. 3).

### Metode usulan (NWBS: *Night-robust Weber-gradient Background Subtraction*)

1. **Crop, grayscale dulu, pyrDown.** Hanya persegi pembungkus area proses yang diolah,
   diubah ke grayscale sebelum differencing (1 kanal, bukan 3), lalu `pyrDown`, yang sekaligus
   menjalankan blur Gaussian 5×5 dan perkecilan 1/2. Besaran latar dihitung sekali saja.
2. **Kontras Weber.** Frame dan latar dipetakan dengan LUT
   ℓ(v) = 255·ln(1 + v/c) / ln(1 + 255/c), lalu D = ℓ(f) − ℓ(b). Selisih di domain log adalah
   selisih *relatif*: kendaraan gelap di jalan gelap menghasilkan selisih besar, sedangkan
   selisih di daerah sangat terang (silau) dikompres. Piksel kandidat: |D| > t_d.
3. **Gerbang struktur (hibrida TIP + BS).** S = (|∂D/∂x| + |∂D/∂y|)/2 dengan Sobel 3×3 pada
   selisih. Perubahan cahaya (sorot lampu, pantulan, bayangan) mengubah kecerahan secara halus,
   jadi gradien selisihnya kecil. Kendaraan mengubah struktur, jadi gradien selisihnya besar.
   Piksel dipertahankan bila |D| > t_d dan berada dalam jarak k_gate dari piksel S > t_s.
4. **Closing** dengan kernel kecil untuk menyatukan pecahan satu kendaraan.

**Parameter tetap** (ditetapkan sekali, tidak di-tuning), mengikuti skala paper:

| Parameter | Nilai | Alasan |
|---|---|---|
| resolusi proses | 1/2 (`pyrDown` sekali) | blur 5×5 setara langkah Gaussian blur paper, piksel 4× lebih sedikit |
| c | 8 | membatasi penguatan derau di piksel sangat gelap |
| t_d | 40 | setara ambang 50 BS paper pada intensitas jalan malam (±70); lebih peka di area gelap, lebih toleran di area silau |
| t_s | 24 | ambang gradien selisih |
| k_gate, k_close | 3, 5 | skala yang sama dengan dilasi 3×3 dan median 5 pada TIP paper |

## Penilaian

Mengikuti paper EMITTER 1141, dari hasil verifikasi manual:

- **TP** = kotak deteksi yang benar
- **FP** = kotak deteksi yang salah
- **FN** = kendaraan di zona yang tidak mendapat kotak benar (terlewat)

| Metrik | Rumus |
|---|---|
| Accuracy | TP / (TP + FP + FN) × 100% (Eq. 6 paper 1141) |
| Precision | TP / (TP + FP) × 100% (Eq. 7) |
| Recall | TP / (TP + FN) × 100% (Eq. 8) |
| F1-score | 2 × Precision × Recall / (Precision + Recall) |

TP, FP, dan FN dijumlahkan atas semua frame yang ketiga hasilnya sudah diverifikasi.

## Panduan verifikasi

### Kotak BENAR (biarkan hijau)

Kotak mengenai **satu** pengguna jalan (mobil, motor beserta pengendaranya, truk, bus, angkot,
sepeda, becak, pejalan kaki di badan jalan) dan menutupi sebagian besar badannya.

### Kotak SALAH (klik → merah)

- Kotak tanpa kendaraan: silau, sorot atau pantulan lampu di aspal, bayangan, marka, pot, rambu.
- Kotak kecil yang hanya menutupi **kurang dari separuh** kendaraan (misalnya hanya lampu atau
  atapnya). Bila kendaraan itu tidak punya kotak benar lain, tambahkan juga penanda terlewat.
  Kotak yang kecil karena kendaraannya memang kecil (motor jauh) tetap benar bila pas.
- Kotak yang menggabungkan dua kendaraan atau lebih.
- Kotak yang ikut memuat bayangan atau silau sampai kendaraannya mengisi **kurang dari
  separuh** kotak. Bila kotak hanya memuat sedikit bayangan dan kendaraannya masih mengisi
  lebih dari separuh kotak, kotak itu tetap **benar**.

### TERLEWAT (klik di kendaraan → penanda kuning)

Setiap kendaraan di zona (garis biru muda) yang tidak punya kotak benar. Contoh:

- kotak gabungan dua motor = 1 kotak salah + 2 penanda terlewat;
- mobil yang hanya mendapat beberapa kotak potongan kecil = kotak-kotak itu salah + 1 penanda
  terlewat; bila salah satu potongan sudah menutupi sebagian besar mobil, potongan itu benar
  dan sisanya salah.

Bila kendaraan yang terlewat berada di dalam kotak lain (misalnya di dalam kotak gabungan),
tahan **Shift** saat mengklik supaya yang ditambahkan penanda, bukan mengubah kotak.

### Tombol

| Aksi | Mouse / tombol |
|---|---|
| Ubah kotak benar ↔ salah | klik kiri di kotak |
| Tambah penanda terlewat | klik kiri di luar kotak, atau Shift + klik kiri di mana saja |
| Hapus penanda terlewat | klik kanan di penanda |
| Perbesar / perkecil | roda mouse |
| Geser tampilan | klik kanan atau klik tengah lalu seret |
| Layar selesai diperiksa | **Enter** (otomatis pindah ke layar berikutnya) |
| Layar berikutnya / sebelumnya | `n` atau spasi / `p` (atau panah kanan/kiri) |
| Undo | `u` |
| Terang/normal, sembunyikan kotak, zona | `g`, `b`, `r` |
| Tampilan penuh | `f` |
| Lompat ke layar yang belum selesai | `j` |
| Bantuan di layar | `h` |
| Simpan / simpan dan keluar | `s` / `q` atau Esc |

Tips: tekan `g` untuk mencerahkan tampilan dan perbesar dengan roda mouse saat memeriksa
kendaraan gelap atau yang jauh. Tekan `b` untuk melihat frame tanpa kotak.

## Struktur folder

```
pro3/
├── config.py        pengaturan bersama (kamera, jumlah frame, segmen, folder)
├── frames.py        Modul 1: frame evaluasi            -> frames/<kamera>/
├── background.py    Modul 2: latar referensi (median)  -> ref/<kamera>.png
├── roi.py           Modul 3: zona evaluasi             -> roi/<kamera>.json
├── methods.py       TIP, BS, usulan (parameter tetap, A_min tetap)
├── verify.py        Modul 4: verifikasi manual         -> verifikasi/<kamera>.json
├── evaluate.py      Modul 5: Accuracy, Precision, Recall, F1 -> hasil/
├── benchmark.py     Modul 6: uji video per segmen      -> hasil/benchmark.*, hasil/video/
└── figures.py       Modul 7: gambar paper              -> fig/
```

## Hal yang perlu dilaporkan di paper

- **Tanpa training/tuning dan tanpa ground truth gambar.** Semua parameter ditetapkan sekali;
  penilaian dengan verifikasi manual hasil deteksi, seperti paper EMITTER 1141.
- **Verifikasi buta**: nama metode disembunyikan dan urutannya diacak per frame. Penilai tetap
  bisa menebak metode dari gaya kotaknya, jadi ini mengurangi, bukan menghilangkan, bias.
- **Satu penilai.** Sebaiknya verifikasi ulang sebagian frame beberapa hari kemudian untuk
  melaporkan konsistensi penilaian.
- **Latar** adalah median temporal, bukan satu frame kosong seperti di paper referensi, karena
  jalan malam yang ramai tidak punya frame kosong. Latar tidak diperbarui selama video.
- **Zona evaluasi** tidak mencakup ruas terjauh; objek di sana terlalu kecil dan saling menutupi.
- **Kendaraan yang berdempetan** dalam arus padat bisa tergabung menjadi satu kotak. Ini
  keterbatasan semua metode berbasis citra biner.
- **Waktu proses** bergantung pada perangkat dan beban; laporkan spesifikasi dari
  `hasil/benchmark.md`. Angka waktu diambil dari run tanpa `--video`.
