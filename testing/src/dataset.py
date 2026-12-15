import os
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class WidarCSIDataset(Dataset):
    """
    Dataset untuk Widar3.0 (.npy per sampel) dengan dukungan lazy-loading maupun RAM caching.
    Format setiap file .npy: shape (3, 30, N_t) -> [antena, subcarrier, waktu].
    Mendukung domain_col: 'room_id', 'loc_id', 'orient_id', 'user_id', atau 'room_loc'.
    """

    def __init__(
        self,
        metadata_csv,
        data_root,
        allowed_rooms=None,
        n_time=256,
        domain_col="room_id",
        cache_ram=False,
        split_col="room_id",
        allowed_values=None,
    ):
        df = pd.read_csv(metadata_csv)
        if domain_col == "room_loc":
            df["room_loc"] = df["room_id"].astype(str) + "_" + df["loc_id"].astype(str)
        elif domain_col not in df.columns:
            raise ValueError(
                f"Kolom '{domain_col}' tidak ditemukan di {metadata_csv}. "
                f"Kolom tersedia: {list(df.columns)} (atau 'room_loc')"
            )

        if split_col not in df.columns:
            raise ValueError(
                f"Kolom split '{split_col}' tidak ditemukan di {metadata_csv}. "
                f"Kolom tersedia: {list(df.columns)}"
            )

        filter_vals = allowed_values if allowed_values is not None else allowed_rooms
        if filter_vals is not None:
            self.df = df[df[split_col].isin(filter_vals)].reset_index(drop=True)
        else:
            self.df = df.reset_index(drop=True)

        if len(self.df) == 0:
            raise ValueError(
                f"Tidak ada sampel untuk {split_col} in {filter_vals} di {metadata_csv}."
            )

        self.data_root = data_root
        self.n_time = n_time
        self.domain_col = domain_col

        # Remap label & domain_id ke indeks 0..C-1 secara deterministik (dari seluruh metadata)
        self.label_map = {v: i for i, v in enumerate(sorted(df["label"].unique()))}
        self.room_map = {v: i for i, v in enumerate(sorted(df["room_id"].unique()))}
        self.domain_map = {v: i for i, v in enumerate(sorted(df[domain_col].unique()))}
        self.n_domains = len(self.domain_map)

        self.y_arr = np.array([self.label_map[v] for v in self.df["label"]], dtype=np.int64)
        self.d_arr = np.array([self.domain_map[v] for v in self.df[domain_col]], dtype=np.int64)
        self.filepaths = [os.path.join(self.data_root, fp) for fp in self.df["filepath"]]

        self.cached_x = None
        if cache_ram:
            t0 = time.time()
            buf = np.empty((len(self.df), 3, 30, self.n_time), dtype=np.float32)
            for idx, path in enumerate(self.filepaths):
                csi = self._load_and_norm(path)
                buf[idx] = csi
            self.cached_x = buf
            mb = buf.nbytes / (1024 ** 2)
            print(
                f"[Dataset] RAM cache aktif: {len(buf)} sampel ({mb:.1f} MB) dimuat dalam {time.time()-t0:.2f} detik.",
                flush=True,
            )

    def __len__(self):
        return len(self.df)

    def _pad_or_crop(self, arr):
        # arr: (3, 30, T)
        T = arr.shape[-1]
        if T == self.n_time:
            return arr
        elif T > self.n_time:
            start = (T - self.n_time) // 2
            return arr[:, :, start : start + self.n_time]
        else:
            pad_w = self.n_time - T
            return np.pad(arr, ((0, 0), (0, 0), (0, pad_w)), mode="edge")

    def _load_and_norm(self, path):
        csi = np.load(path).astype(np.float32)  # (3, 30, T)
        csi = self._pad_or_crop(csi)
        # Normalisasi per-window (menjaga variasi antar-subcarrier & antar-antena sebagai ciri ruang)
        mean = csi.mean()
        std = csi.std() + 1e-6
        return (csi - mean) / std

    def __getitem__(self, idx):
        if self.cached_x is not None:
            csi = self.cached_x[idx]
        else:
            csi = self._load_and_norm(self.filepaths[idx])
        return (
            torch.from_numpy(csi),
            torch.tensor(self.y_arr[idx], dtype=torch.long),
            torch.tensor(self.d_arr[idx], dtype=torch.long),
        )


class DummyWidarDataset(Dataset):
    """
    Dataset sintetis berbasis fisika multipath Wi-Fi CSI untuk sanity-check kode di GTX 1650
    sebelum data Widar3.0 penuh siap.
    """

    def __init__(
        self,
        n_samples=1200,
        n_classes=6,
        rooms=(0, 1),
        n_time=256,
        seed=42,
        profile_seed=2026,
    ):
        rng = np.random.default_rng(seed)
        profile_rng = np.random.default_rng(profile_seed)
        self.n_samples = n_samples
        self.n_time = n_time
        self.n_classes = n_classes
        self.n_domains = max(max(rooms) + 1, 8)

        max_room = self.n_domains
        n_locs = 4

        b1 = profile_rng.normal(0.0, 1.0, size=(3, 30, 1)).astype(np.float32)
        b2 = profile_rng.normal(0.0, 1.0, size=(3, 30, 1)).astype(np.float32)
        b1 = b1 / (np.linalg.norm(b1) + 1e-6) * np.sqrt(90.0)
        b2 = b2 - (np.sum(b1 * b2) / (np.sum(b1 * b1) + 1e-6)) * b1
        b2 = b2 / (np.linalg.norm(b2) + 1e-6) * np.sqrt(90.0)

        room_base_theta = {
            0: -0.55,
            1: +0.55,
            2: -0.65,
            3: +0.65,
            4: +0.30,
            5: -0.40,
        }

        self.room_macro = {}
        self.zone_thetas = {}
        self.zone_statics = {}
        for r in range(max_room):
            if r >= 4:
                macro = profile_rng.normal(loc=-1.8, scale=2.2, size=(3, 30, 1)).astype(np.float32)
            else:
                macro = profile_rng.normal(loc=0.0, scale=0.28, size=(3, 30, 1)).astype(np.float32)
            self.room_macro[r] = macro

            base_th = room_base_theta.get(r, float(profile_rng.uniform(-0.65, 0.65)))
            loc_offsets = np.linspace(-0.45, 0.45, n_locs, dtype=np.float32)
            for loc in range(n_locs):
                th = float(base_th + loc_offsets[loc])
                self.zone_thetas[(r, loc)] = th
                static_rl = 1.25 * (np.cos(th) * b1 + np.sin(th) * b2) + macro
                self.zone_statics[(r, loc)] = static_rl.astype(np.float32)

        self.y = rng.integers(0, n_classes, size=n_samples)
        self.d = rng.choice(rooms, size=n_samples)
        locs = rng.integers(0, n_locs, size=n_samples)

        t = np.linspace(0, 2 * np.pi, n_time, dtype=np.float32)[None, None, :]
        sub_idx = np.linspace(0.0, 1.0, 30, dtype=np.float32)[None, :, None]
        band_x = 1.0 - sub_idx
        band_y = sub_idx

        self.data = []
        for i in range(n_samples):
            r_id = int(self.d[i])
            l_id = int(locs[i])
            room_static = self.zone_statics[(r_id, l_id)]
            theta = self.zone_thetas[(r_id, l_id)]

            alpha_y = (2.0 * np.pi * float(self.y[i]) / float(n_classes)) + float(
                rng.normal(0.0, 0.12)
            )
            phi_obs = alpha_y + theta

            freq_x = 3.2 + 1.8 * np.cos(phi_obs)
            freq_y = 3.2 + 1.8 * np.sin(phi_obs)
            ph1 = float(rng.uniform(0, 2 * np.pi))
            ph2 = float(rng.uniform(0, 2 * np.pi))

            gesture = 0.85 * (
                band_x * np.sin(freq_x * t + ph1) + band_y * np.sin(freq_y * t + ph2)
            )
            noise = rng.normal(0, 0.15, size=(3, 30, n_time)).astype(np.float32)

            x = room_static + gesture + noise
            x = (x - x.mean()) / (x.std() + 1e-6)
            self.data.append(x.astype(np.float32))

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.data[idx]),
            torch.tensor(self.y[idx], dtype=torch.long),
            torch.tensor(self.d[idx], dtype=torch.long),
        )
