# RELAY — Pipeline Testing Wi-Fi CSI Sensing

Folder terpadu (`C:\Users\ASUS\Documents\Github\wifi_scanning\testing`) berisi seluruh kode eksperimen **Stage 1 (Self-Supervised Disentanglement)**, **Stage 2 (Spatially-Indexed Retrieval Memory — Algorithm 1)**, pengujian **Klaim C1, C2, & C4**, uji statistik (**95% Paired Bootstrap CI 10.000 resamples** & **McNemar's Exact Test + Cohen's $g$**), serta konverter offline **Widar3.0**.

Seluruh skrip memakai resolusi path berbasis `PROJECT_ROOT` (`testing/`), sehingga dapat dijalankan baik dari dalam `testing/` maupun dari root `wifi_scanning/` tanpa error path.

---

## Struktur Proyek (`testing/`)

```text
wifi_scanning/
└── testing/
    ├── data/
    │   ├── widar_raw/             # Tempat menaruh file mentah .dat Widar3.0 (diunduh terpisah)
    │   ├── widar_npy/             # File CSI .npy hasil konversi (shape: 3 x 30 x 256)
    │   └── metadata.csv           # Dibuat otomatis oleh src/convert_widar.py
    ├── src/
    │   ├── __init__.py
    │   ├── dataset.py             # Lazy loader WidarCSIDataset + DummyWidarDataset
    │   ├── model.py               # RELAYModel, HSIC (float32), Augmentasi, SpatialMemory
    │   └── convert_widar.py       # Konverter offline .dat (Intel 5300) -> .npy + metadata.csv
    ├── experiments/
    │   ├── train_stage1.py        # Training Stage 1 pada source domains (FP16, seed control)
    │   ├── eval_c1_c2.py          # Evaluasi beku C1 (Linear Probe), C2 (Ablasi Memori), & C4 (OOM)
    │   └── run_multiseed.py       # Runner & agregator otomatis >= 5 seeds (mean ± std)
    ├── checkpoints/               # Bobot model terlatih (.pt) per seed
    ├── analysis/                  # Audit hasil metrik JSON per seed & ringkasan multi-seed
    ├── figures/                   # Output grafik PDF untuk Section V paper
    ├── .gitignore                 # Mengabaikan .dat/.npy/.pt agar tidak masuk Git
    ├── requirements.txt           # Daftar dependensi Python
    └── README.md                  # Panduan ini
```

---

## Urutan Eksekusi Step-by-Step

Masuk ke folder `testing` terlebih dahulu:

```powershell
cd C:\Users\ASUS\Documents\Github\wifi_scanning\testing
```

### Langkah 1: Instalasi Dependensi

```powershell
python -m pip install -r requirements.txt
```

### Langkah 2: Tahap 1 — Sanity Check di Laptop GTX 1650 (`--dummy`)

```powershell
python experiments/train_stage1.py --dummy --epochs 30 --batch_size 32 --seed 42
python experiments/eval_c1_c2.py --dummy --ckpt checkpoints/relay_seed42.pt --seed 42 --n_ref_per_room 16 --oom_rooms 4
```

### Langkah 3: Menyiapkan & Mengonversi Subset Widar3.0 (`.dat` $\rightarrow$ `.npy` + `metadata.csv`)

> **Penting:** Berdasarkan `README_baidudisk.md` resmi Widar3.0, hanya satu file (`20181211.zip`) yang berada di **Room 3 (Office)** dengan 6 gestur: `1: Push&Pull`, `2: Sweep`, `3: Clap`, `4: Slide`, `5: Draw-O(Horizontal)`, `6: Draw-Zigzag(Horizontal)`.

1. **Unduh 3 file ZIP dari folder `CSI/`** agar ketiga ruangan memiliki **6 gestur yang 100% identik (`1..6`)**:
   - **Room 1 (Classroom):** `20181130_user5_10_11.zip` (`6.5 GB`, User 5, 10, 11 — gestur `1..6` identik, gestur `7..9` otomatis disaring)
   - **Room 2 (Hall):** `20181204.zip` (`2.1 GB`, User 1) dan/atau `20181209.zip` (`1.6 GB`, User 2 & 6)
   - **Room 3 (Office):** `20181211.zip` (`5.5 GB`, User 3, 7, 8, 9)
2. **Ekstrak ke dalam `testing/data/widar_raw/`** dengan menjaga folder tanggal aslinya:
   ```text
   testing/data/widar_raw/
   ├── 20181130_user5_10_11/   # Otomatis dipetakan -> room_id = 1 (Classroom)
   ├── 20181204/               # Otomatis dipetakan -> room_id = 2 (Hall)
   ├── 20181209/               # Otomatis dipetakan -> room_id = 2 (Hall, opsional)
   └── 20181211/               # Otomatis dipetakan -> room_id = 3 (Office)
   ```
3. **Jalankan konverter sekali saja** (otomatis melewati 7 file kosong pada *Bug Notice* dan menyaring 6 gestur identik `1..6`):
   ```powershell
   python src/convert_widar.py --gesture_filter 1 2 3 4 5 6 --rx_filter 1
   ```
   *(Hapus `--rx_filter 1` jika ingin mengonversi semua 6 receiver `r1..r6`.)*

### Langkah 4: Tahap 2 — Pilot Run 1 Seed pada Data Widar3.0 (Zero Leakage)

```powershell
python experiments/train_stage1.py --source_rooms 1 2 --epochs 50 --batch_size 32 --seed 42
python experiments/eval_c1_c2.py --ckpt checkpoints/relay_seed42.pt --target_rooms 3 --domain_col loc_id --seed 42
```

### Langkah 5: Tahap 4 — Full Run Multi-Seed ($\ge 5$ Seeds)

```powershell
python experiments/run_multiseed.py --source_rooms 1 2 --target_rooms 3 --domain_col loc_id --epochs 50 --seeds 0 1 2 3 4
```
