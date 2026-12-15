"""
Konverter Offline Dataset Widar3.0 (.dat Intel 5300) -> .npy (3, 30, N_t) + data/metadata.csv.

Mendukung dua backend pembacaan CSI secara otomatis:
1. `csiread.Intel` (jika pustaka Cython csiread tersedia, misal di Linux / Kaggle / Colab).
2. Pure-NumPy Intel 5300 BFEE parser (fallback bawaan bit-exact sesuai Halperin read_bfee.c,
   berjalan langsung di Windows Python 3.14 tanpa memerlukan Microsoft C++ Build Tools).

Contoh pemakaian:
    python src/convert_widar.py --raw_dir data/widar_raw --out_dir data/widar_npy --metadata data/metadata.csv
"""

import argparse
import os
import re
import struct
import numpy as np
import pandas as pd
from scipy.signal import resample
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def resolve_project_path(path, prefer_existing=False):
    """Resolve path relatif terhadap CWD atau PROJECT_ROOT (wifi_scanning/testing)."""
    if os.path.isabs(path):
        return path
    if prefer_existing and os.path.exists(path):
        return os.path.abspath(path)
    candidate = os.path.join(PROJECT_ROOT, path)
    if prefer_existing and os.path.exists(candidate):
        return candidate
    return candidate

try:
    import csiread  # type: ignore

    HAS_CSIREAD = True
except ImportError:
    HAS_CSIREAD = False


# Mapping tanggal folder resmi Widar3.0 ke room_id sesuai README_baidudisk.md (MobiSys 2019)
WIDAR_DATE_TO_ROOM = {
    # Room 1: Classroom
    "20181109": 1,
    "20181112": 1,
    "20181115": 1,
    "20181116": 1,
    "20181121": 1,
    "20181130": 1,
    # Room 2: Hall
    "20181117": 2,
    "20181118": 2,
    "20181127": 2,
    "20181128": 2,
    "20181204": 2,
    "20181205": 2,
    "20181208": 2,
    "20181209": 2,
    # Room 3: Office
    "20181211": 3,
}

# Format standar nama file Widar3.0: user{uid}-{label}-{loc}-{orient}-{rep}-r{rx}.dat
WIDAR_FNAME_RE = re.compile(
    r"user(?P<user>\d+)-(?P<label>\d+)-(?P<loc>\d+)-(?P<orient>\d+)-(?P<rep>\d+)(?:-r(?P<rx>\d+))?\.dat$",
    re.IGNORECASE,
)


def read_intel5300_dat_numpy(filepath):
    """
    Pure-NumPy parser untuk file biner Intel 5300 Linux 802.11n CSI Tool (.dat, kode 0xBB).
    Mengembalikan array amplitudo CSI berukuran (3, 30, T) float32.
    """
    with open(filepath, "rb") as f:
        buf = f.read()

    n_bytes = len(buf)
    cur = 0
    records = []

    while cur + 3 <= n_bytes:
        field_len = struct.unpack_from(">H", buf, cur)[0]
        code = buf[cur + 2]
        cur += 3
        if field_len <= 1 or cur + (field_len - 1) > n_bytes:
            break
        payload_bytes = buf[cur : cur + field_len - 1]
        cur += field_len - 1

        if code != 0xBB or len(payload_bytes) < 20:
            continue

        nrx = payload_bytes[8]
        ntx = payload_bytes[9]
        rssi_a = payload_bytes[10]
        rssi_b = payload_bytes[11]
        rssi_c = payload_bytes[12]
        agc = payload_bytes[14]
        antenna_sel = payload_bytes[15]
        csi_len = struct.unpack_from("<H", payload_bytes, 16)[0]

        expected_len = (30 * (nrx * ntx * 8 * 2 + 3) + 7) // 8
        if nrx < 1 or ntx < 1 or csi_len != expected_len or 20 + csi_len > len(payload_bytes):
            continue

        records.append((nrx, ntx, rssi_a, rssi_b, rssi_c, agc, antenna_sel, payload_bytes[20 : 20 + csi_len]))

    if not records:
        raise ValueError(f"Tidak ditemukan paket CSI Intel 5300 (0xBB) yang valid di {filepath}")

    # Kelompokkan berdasarkan pasangan (nrx, ntx) dominan pada rekaman
    ref_nrx, ref_ntx = records[0][0], records[0][1]
    filtered = [r for r in records if r[0] == ref_nrx and r[1] == ref_ntx]
    n_pkts = len(filtered)
    csi_byte_len = len(filtered[0][7])

    # Padding 2 byte ekstra di kanan agar pembacaan bit lintas batas byte aman secara vektor
    raw = np.zeros((n_pkts, csi_byte_len + 2), dtype=np.uint16)
    rssi_arr = np.zeros((n_pkts, 3), dtype=np.float32)
    agc_arr = np.zeros(n_pkts, dtype=np.float32)
    ant_sel_arr = np.zeros(n_pkts, dtype=np.uint8)

    for idx, (_, _, ra, rb, rc, agc, asel, cbytes) in enumerate(filtered):
        raw[idx, :csi_byte_len] = np.frombuffer(cbytes, dtype=np.uint8)
        rssi_arr[idx] = (ra, rb, rc)
        agc_arr[idx] = agc
        ant_sel_arr[idx] = asel

    n_streams = ref_nrx * ref_ntx
    csi = np.zeros((n_pkts, 30, ref_ntx, ref_nrx), dtype=np.complex64)

    for s_idx in range(30):
        base_bit = s_idx * (3 + 16 * n_streams) + 3
        for j in range(n_streams):
            bit_pos = base_bit + 16 * j
            byte_pos = bit_pos // 8
            rem = bit_pos % 8

            re_u8 = ((raw[:, byte_pos] >> rem) | (raw[:, byte_pos + 1] << (8 - rem))) & 0xFF
            im_u8 = ((raw[:, byte_pos + 1] >> rem) | (raw[:, byte_pos + 2] << (8 - rem))) & 0xFF

            re_i8 = re_u8.astype(np.uint8).view(np.int8).astype(np.float32)
            im_i8 = im_u8.astype(np.uint8).view(np.int8).astype(np.float32)

            tx_i = j // ref_nrx
            rx_i = j % ref_nrx
            csi[:, s_idx, tx_i, rx_i] = re_i8 + 1j * im_i8

    # Ambil stream Tx pertama -> (T, 30, Nrx)
    csi_tx0 = csi[:, :, 0, :]

    # Reorder antena sesuai perm dari antenna_sel jika Nrx == 3
    if ref_nrx == 3:
        p0 = ant_sel_arr & 0x3
        p1 = (ant_sel_arr >> 2) & 0x3
        p2 = (ant_sel_arr >> 4) & 0x3
        valid_perm = ((p0 + p1 + p2) == 3) & (p0 < 3) & (p1 < 3) & (p2 < 3)
        for t_i in np.where(valid_perm)[0]:
            perm = [p0[t_i], p1[t_i], p2[t_i]]
            temp = csi_tx0[t_i].copy()
            csi_tx0[t_i, :, perm[0]] = temp[:, 0]
            csi_tx0[t_i, :, perm[1]] = temp[:, 1]
            csi_tx0[t_i, :, perm[2]] = temp[:, 2]

    # Skala RSSI kasar (dB -> daya linier, mengikuti get_scaled_csi.m Halperin)
    amp = np.abs(csi_tx0)  # (T, 30, Nrx)
    rssi_lin = np.where(rssi_arr > 0, 10.0 ** (rssi_arr / 10.0), 0.0).sum(axis=1)
    total_rss_db = 10.0 * np.log10(np.maximum(rssi_lin, 1e-6)) - 44.0 - agc_arr
    csi_pwr = np.maximum((amp ** 2).sum(axis=(1, 2)), 1e-6)
    scale = np.sqrt((10.0 ** (total_rss_db / 10.0)) / (csi_pwr / 30.0))
    amp = amp * scale[:, None, None]

    # Ubah ke (3, 30, T); jika Nrx < 3, pad antena dengan pengulangan tepi
    amp = np.transpose(amp, (2, 1, 0)).astype(np.float32)  # (Nrx, 30, T)
    if amp.shape[0] < 3:
        amp = np.pad(amp, ((0, 3 - amp.shape[0]), (0, 0), (0, 0)), mode="edge")
    elif amp.shape[0] > 3:
        amp = amp[:3]
    return amp


def extract_csi_amplitude(filepath, n_time=256, use_resample=True):
    """Membaca file .dat Intel 5300 menjadi array amplitudo float32 berukuran (3, 30, n_time)."""
    if HAS_CSIREAD:
        csidata = csiread.Intel(filepath, nrxnum=3, ntxnum=3, pl_size=0)
        csidata.read()
        csi = csidata.get_scaled_csi()  # (T, 30, Nrx, Ntx)
        amp = np.abs(csi[:, :, :3, 0])  # (T, 30, Nrx)
        amp = np.transpose(amp, (2, 1, 0)).astype(np.float32)
        if amp.shape[0] < 3:
            amp = np.pad(amp, ((0, 3 - amp.shape[0]), (0, 0), (0, 0)), mode="edge")
    else:
        amp = read_intel5300_dat_numpy(filepath)

    T = amp.shape[-1]
    if T == n_time:
        return amp
    if use_resample and T >= 16:
        amp_rs = resample(amp, n_time, axis=-1).astype(np.float32)
        return np.maximum(amp_rs, 0.0)
    if T > n_time:
        start = (T - n_time) // 2
        return amp[:, :, start : start + n_time]
    return np.pad(amp, ((0, 0), (0, 0), (0, n_time - T)), mode="edge")


def infer_room_id(filepath, raw_dir):
    """Menentukan room_id dari struktur folder Widar3.0 (YYYYMMDD, 20181130_user5_10_11, atau roomX)."""
    rel = os.path.relpath(filepath, raw_dir)
    parts = rel.replace("\\", "/").split("/")
    for p in parts[:-1]:
        m_date = re.search(r"(201\d{5})", p)
        if m_date and m_date.group(1) in WIDAR_DATE_TO_ROOM:
            return WIDAR_DATE_TO_ROOM[m_date.group(1)]
        m_room = re.match(r"room[_-]?(\d+)", p, re.IGNORECASE)
        if m_room:
            return int(m_room.group(1))
    return 1


def main():
    parser = argparse.ArgumentParser(description="Konversi offline Widar3.0 .dat -> .npy + metadata.csv")
    parser.add_argument(
        "--raw_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "widar_raw"),
        help="Folder berisi file .dat Widar3.0",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "widar_npy"),
        help="Folder tujuan file .npy",
    )
    parser.add_argument(
        "--metadata",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "metadata.csv"),
        help="Path output metadata.csv",
    )
    parser.add_argument("--n_time", type=int, default=256, help="Panjang waktu seragam N_t")
    parser.add_argument(
        "--rx_filter",
        type=int,
        nargs="*",
        default=None,
        help="Opsional: filter nomor receiver r1..r6 (misal --rx_filter 1)",
    )
    parser.add_argument(
        "--gesture_filter",
        type=int,
        nargs="*",
        default=None,
        help="Opsional: filter ID gestur yang diambil (misal --gesture_filter 1 2 3 4 5 6)",
    )
    parser.add_argument("--no_resample", action="store_true", help="Gunakan crop/pad alih-alih Fourier resample")
    args = parser.parse_args()

    args.raw_dir = resolve_project_path(args.raw_dir, prefer_existing=True)
    args.out_dir = resolve_project_path(args.out_dir, prefer_existing=False)
    args.metadata = resolve_project_path(args.metadata, prefer_existing=False)

    if not os.path.isdir(args.raw_dir):
        raise SystemExit(
            f"[Error] Direktori '{args.raw_dir}' belum ada. "
            f"Letakkan file .dat Widar3.0 di dalam '{args.raw_dir}' terlebih dahulu."
        )

    dat_files = []
    for root, _, files in os.walk(args.raw_dir):
        for fn in sorted(files):
            if fn.lower().endswith(".dat"):
                dat_files.append(os.path.join(root, fn))

    if not dat_files:
        raise SystemExit(f"[Error] Tidak ditemukan file .dat di dalam '{args.raw_dir}'.")

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.metadata)), exist_ok=True)

    backend_name = "csiread.Intel" if HAS_CSIREAD else "Pure-NumPy Intel5300 BFEE Parser"
    print(f"[Konverter Widar3.0] Backend: {backend_name} | Total kandidat .dat: {len(dat_files)}")

    rows = []
    skipped = 0
    for fpath in tqdm(dat_files, desc="Converting .dat -> .npy"):
        fname = os.path.basename(fpath)
        m = WIDAR_FNAME_RE.match(fname)
        if not m:
            skipped += 1
            continue

        if os.path.getsize(fpath) == 0:
            skipped += 1
            continue

        rx_id = int(m.group("rx")) if m.group("rx") else 1
        if args.rx_filter and rx_id not in args.rx_filter:
            continue

        user_id = int(m.group("user"))
        label = int(m.group("label"))
        if args.gesture_filter and label not in args.gesture_filter:
            continue
        loc_id = int(m.group("loc"))
        orient_id = int(m.group("orient"))
        rep_id = int(m.group("rep"))
        room_id = infer_room_id(fpath, args.raw_dir)

        try:
            amp = extract_csi_amplitude(
                fpath, n_time=args.n_time, use_resample=not args.no_resample
            )
        except Exception as exc:
            print(f"[Skip] Gagal membaca {fpath}: {exc}")
            skipped += 1
            continue

        out_name = f"r{room_id}_u{user_id}_g{label}_l{loc_id}_o{orient_id}_rep{rep_id}_rx{rx_id}.npy"
        out_path = os.path.join(args.out_dir, out_name)
        np.save(out_path, amp)

        rows.append(
            {
                "filepath": out_name,
                "label": label,
                "room_id": room_id,
                "loc_id": loc_id,
                "orient_id": orient_id,
                "user_id": user_id,
                "rx_id": rx_id,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(args.metadata, index=False)
    print(
        f"[Selesai] Berhasil mengonversi {len(df)} sampel ke '{args.out_dir}' "
        f"(dilewati: {skipped}). Metadata disimpan di '{args.metadata}'."
    )


if __name__ == "__main__":
    main()
