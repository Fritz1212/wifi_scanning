r"""
RELAY IRL Wi-Fi Presence & Sensing Web Server (http://localhost:8000).

Mendukung 3 sumber sinyal real-time:
  1. windows_wifi : Langsung memakai Wi-Fi bawaan laptop Windows (netsh wlan RSSI dBm + BSSIDs),
                    tanpa perlu alat tambahan — cocok untuk uji coba langsung di kamar/ruangan!
  2. esp32_csi    : Membaca paket CSI multi-subcarrier real-time dari ESP32 via USB Serial (esp-csi)
                    lengkap dengan deskriptor spasial RELAY (phi_geom) & deteksi Out-of-Memory (delta).
  3. widar_demo   : Memutar sampel data CSI Widar3.0 nyata (testing/data/widar_npy/) + mode ruang kosong
                    untuk demo/verifikasi UI kapan saja.

Cara menjalankan:
    cd C:\Users\ASUS\Documents\Github\wifi_scanning\testing
    python irl_webapp/server.py
Lalu buka browser ke: http://localhost:8000
"""

import argparse
import asyncio
import collections
import datetime
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    import serial  # type: ignore
    import serial.tools.list_ports  # type: ignore

    HAS_PYSERIAL = True
except ImportError:
    HAS_PYSERIAL = False

APP_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(APP_DIR, "static")
TESTING_ROOT = os.path.abspath(os.path.join(APP_DIR, ".."))


def _run_hidden(cmd: List[str], timeout: float = 2.5) -> str:
    """Jalankan command Windows tanpa memunculkan jendela console berkedip."""
    kwargs = {"text": True, "encoding": "utf-8", "errors": "ignore", "timeout": timeout}
    if os.name == "nt":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        kwargs["startupinfo"] = si
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return subprocess.check_output(cmd, **kwargs)


def scan_windows_wifi() -> Dict:
    """
    Membaca RSSI (dBm) & link rate dari interface Wi-Fi aktif serta daftar AP (BSSID)
    yang terlihat oleh Windows.
    """
    aps: Dict[str, Dict] = {}
    connected_bssid = None

    # 1. Interface aktif -> RSSI exact integer dBm + Rx/Tx rate (sangat responsif)
    try:
        out_if = _run_hidden(["netsh", "wlan", "show", "interfaces"])
        m_bssid = re.search(r"AP BSSID\s*:\s*([0-9a-fA-F:]+)", out_if)
        m_ssid = re.search(r"^\s*SSID\s*:\s*(.+)$", out_if, re.M)
        m_rssi = re.search(r"Rssi\s*:\s*(-?\d+)", out_if)
        m_sig = re.search(r"Signal\s*:\s*(\d+)%", out_if)
        m_rx = re.search(r"Receive rate \(Mbps\)\s*:\s*([\d\.]+)", out_if)
        if m_bssid:
            bssid = m_bssid.group(1).lower()
            connected_bssid = bssid
            sig = int(m_sig.group(1)) if m_sig else 0
            rssi = float(m_rssi.group(1)) if m_rssi else (-100.0 + sig * 0.5)
            aps[bssid] = {
                "bssid": bssid,
                "ssid": m_ssid.group(1).strip() if m_ssid else "Connected AP",
                "rssi": rssi,
                "signal_pct": sig,
                "rx_mbps": float(m_rx.group(1)) if m_rx else 0.0,
                "connected": True,
            }
    except Exception:
        pass

    # 2. Daftar seluruh AP / BSSID di sekitar ruangan
    try:
        out_net = _run_hidden(["netsh", "wlan", "show", "networks", "mode=bssid"])
        cur_ssid = ""
        cur_bssid = None
        for raw_line in out_net.splitlines():
            line = raw_line.strip()
            m_s = re.match(r"^SSID\s+\d+\s*:\s*(.*)$", line)
            if m_s:
                cur_ssid = m_s.group(1).strip() or "(Hidden)"
                cur_bssid = None
                continue
            m_b = re.match(r"^BSSID\s+\d+\s*:\s*([0-9a-fA-F:]+)$", line)
            if m_b:
                cur_bssid = m_b.group(1).lower()
                if cur_bssid not in aps:
                    aps[cur_bssid] = {
                        "bssid": cur_bssid,
                        "ssid": cur_ssid,
                        "rssi": -90.0,
                        "signal_pct": 0,
                        "rx_mbps": 0.0,
                        "connected": (cur_bssid == connected_bssid),
                    }
                continue
            m_p = re.match(r"^Signal\s*:\s*(\d+)%", line)
            if m_p and cur_bssid and cur_bssid in aps:
                sig = int(m_p.group(1))
                aps[cur_bssid]["signal_pct"] = sig
                # Jangan timpa dBm presisi dari interface terkoneksi
                if not aps[cur_bssid]["connected"]:
                    aps[cur_bssid]["rssi"] = round(-100.0 + sig * 0.5, 1)
    except Exception:
        pass

    return {
        "aps": list(aps.values()),
        "total_known": max(1, len(aps)),
        "seen_count": len(aps),
    }


def parse_esp32_csi_line(line: str) -> Optional[np.ndarray]:
    """
    Mem-parsing satu baris output standar esp-csi:
      CSI_DATA,type,id,mac,rssi,...,[i0 q0 i1 q1 ...]
    Mengembalikan vektor amplitudo subcarrier float32 (misal panjang 52 atau 64).
    """
    if "CSI_DATA" not in line or "[" not in line or "]" not in line:
        return None
    try:
        bracket = line[line.index("[") + 1 : line.rindex("]")]
        nums = [int(v) for v in re.split(r"[\s,]+", bracket.strip()) if v]
        if len(nums) < 20:
            return None
        arr = np.array(nums, dtype=np.float32)
        if len(arr) % 2 != 0:
            arr = arr[:-1]
        imag = arr[0::2]
        real = arr[1::2]
        amp = np.sqrt(real * real + imag * imag)
        # Buang subcarrier null/DC di tepi bila 64 subcarrier
        if len(amp) >= 64:
            amp = amp[6:58]
        return amp
    except Exception:
        return None


def compute_spatial_descriptor_1d(vec: np.ndarray) -> np.ndarray:
    """Deskriptor spasial RELAY phi_geom(x) ter-normalisasi L2 untuk sinyal 1D/subcarrier."""
    v = vec.astype(np.float32)
    diff = np.diff(v) if len(v) > 1 else np.zeros(1, dtype=np.float32)
    feat = np.concatenate([v, diff])
    norm = float(np.linalg.norm(feat)) + 1e-6
    return feat / norm


class PresenceEngine:
    """
    Mesin deteksi keberadaan orang real-time berbasis RELAY Spatial Memory:
      - Mendukung kalibrasi ruang kosong 10 detik (membuat entri memori M tanpa label)
      - Deteksi keberadaan & gerak (0, 1, 2+) dengan histeresis anti-kedip
      - Deteksi Out-of-Memory (perubahan tata letak / perpindahan posisi router) untuk mode CSI
    """

    def __init__(self, initial_mode: str = "windows_wifi", com_port: Optional[str] = None, baudrate: int = 115200):
        self.lock = threading.Lock()
        self.mode = initial_mode
        self.com_port = com_port
        self.baudrate = baudrate
        self.sensitivity = 1.0  # 0.5 (rendah) .. 2.0 (tinggi)
        self.running = True

        # Buffer riwayat RSSI per BSSID & skor gerak
        self.rssi_history: Dict[str, collections.deque] = {}
        self.rx_history: collections.deque = collections.deque(maxlen=20)
        self.score_history: collections.deque = collections.deque(maxlen=60)
        self.csi_window: collections.deque = collections.deque(maxlen=40)

        # Baseline ruang kosong (RELAY Spatial Memory M)
        self.calibrating = False
        self.calib_end_time = 0.0
        self.calib_rssi_samples: Dict[str, List[float]] = {}
        self.calib_rx_samples: List[float] = []
        self.calib_csi_samples: List[np.ndarray] = []

        self.baseline_rssi: Dict[str, Dict[str, float]] = {}  # bssid -> {mean, std}
        self.baseline_rx_mean: Optional[float] = None
        self.baseline_csi_mean: Optional[np.ndarray] = None
        self.baseline_csi_std: float = 1.0
        self.memory_rhos: List[np.ndarray] = []
        self.calibrated_at: Optional[str] = None

        # State output dengan histeresis
        self.people_count = 0
        self.status_text = "No one is in the room"
        self.last_motion_ts = 0.0
        self.consecutive_high = 0
        self.oom_flag = False
        self.max_sim = 1.0

        # Snapshot telemetry untuk frontend
        self.latest_aps: List[Dict] = []
        self.seen_aps = 0
        self.total_known_aps = 1
        self.current_score = 0.0
        self.threshold = 1.6
        self.csi_packets_per_sec = 0
        self.serial_error: Optional[str] = None
        self.demo_occupied = False
        self._widar_files: List[str] = []
        self._widar_idx = 0
        self._load_widar_index()

        self.worker_thread = threading.Thread(target=self._loop, daemon=True)
        self.worker_thread.start()

    def _load_widar_index(self):
        npy_dir = os.path.join(TESTING_ROOT, "data", "widar_npy")
        if os.path.isdir(npy_dir):
            files = sorted(f for f in os.listdir(npy_dir) if f.endswith(".npy"))
            self._widar_files = [os.path.join(npy_dir, f) for f in files[:200]]

    def start_calibration(self, duration_sec: float = 10.0):
        with self.lock:
            self.calibrating = True
            self.calib_end_time = time.time() + duration_sec
            self.calib_rssi_samples = {}
            self.calib_rx_samples = []
            self.calib_csi_samples = []
            self.oom_flag = False
            self.status_text = f"Calibrating empty room ({int(duration_sec)}s)..."

    def set_config(self, mode: Optional[str] = None, sensitivity: Optional[float] = None, com_port: Optional[str] = None, demo_occupied: Optional[bool] = None):
        with self.lock:
            if mode in ("windows_wifi", "esp32_csi", "widar_demo") and mode != self.mode:
                self.mode = mode
                self.score_history.clear()
                self.csi_window.clear()
                self.people_count = 0
                self.consecutive_high = 0
                self.serial_error = None
            if sensitivity is not None:
                self.sensitivity = max(0.3, min(3.0, float(sensitivity)))
            if com_port is not None:
                self.com_port = com_port.strip() or None
            if demo_occupied is not None:
                self.demo_occupied = bool(demo_occupied)

    def _finish_calibration_locked(self):
        self.calibrating = False
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        if self.mode == "windows_wifi":
            self.baseline_rssi = {}
            for bssid, vals in self.calib_rssi_samples.items():
                if vals:
                    arr = np.array(vals, dtype=np.float32)
                    self.baseline_rssi[bssid] = {
                        "mean": float(arr.mean()),
                        "std": max(0.35, float(arr.std())),
                    }
            if self.calib_rx_samples:
                self.baseline_rx_mean = float(np.median(self.calib_rx_samples))
            self.calibrated_at = now_str
        elif self.calib_csi_samples:
            mat = np.stack(self.calib_csi_samples, axis=0)  # (N, S)
            self.baseline_csi_mean = mat.mean(axis=0)
            # Noise floor ruang kosong (std temporal per subcarrier)
            self.baseline_csi_std = max(0.05, float(mat.std(axis=0).mean()))
            self.memory_rhos = [compute_spatial_descriptor_1d(v) for v in mat[-20:]]
            self.calibrated_at = now_str

    def _update_occupancy_locked(self, score: float, threshold: float, strong_threshold: float):
        now = time.time()
        self.current_score = float(score)
        self.threshold = float(threshold)
        self.score_history.append(round(float(score), 3))

        if self.calibrating:
            rem = max(0, int(math.ceil(self.calib_end_time - now)))
            self.people_count = 0
            self.status_text = f"Calibrating empty room ({rem}s) — please step away"
            if now >= self.calib_end_time:
                self._finish_calibration_locked()
                self.status_text = "No one is in the room"
            return

        if score >= threshold:
            self.consecutive_high += 1
            if self.consecutive_high >= 2:
                self.last_motion_ts = now
        else:
            self.consecutive_high = 0

        # Histeresis: tahan status terisi 4.5 detik setelah gangguan terakhir agar tidak berkedip
        if (now - self.last_motion_ts) <= 4.5 and self.last_motion_ts > 0:
            if score >= strong_threshold:
                self.people_count = 2
                self.status_text = "Multiple people or strong motion detected"
            else:
                self.people_count = 1
                self.status_text = "1 person is in the room"
        else:
            self.people_count = 0
            self.status_text = "No one is in the room"

    def _step_windows_wifi(self):
        scan = scan_windows_wifi()
        aps = scan["aps"]
        now = time.time()

        with self.lock:
            self.latest_aps = aps
            self.seen_aps = scan["seen_count"]
            self.total_known_aps = max(self.total_known_aps, scan["total_known"])

            ap_scores = []
            for ap in aps:
                bssid = ap["bssid"]
                rssi = float(ap["rssi"])
                if bssid not in self.rssi_history:
                    self.rssi_history[bssid] = collections.deque(maxlen=15)
                self.rssi_history[bssid].append(rssi)

                if self.calibrating:
                    self.calib_rssi_samples.setdefault(bssid, []).append(rssi)
                    if ap.get("connected") and ap.get("rx_mbps", 0) > 0:
                        self.calib_rx_samples.append(float(ap["rx_mbps"]))

                hist = np.array(self.rssi_history[bssid], dtype=np.float32)
                # Auto-baseline adaptif halus jika belum pernah kalibrasi manual
                if bssid not in self.baseline_rssi and len(hist) >= 6:
                    self.baseline_rssi[bssid] = {
                        "mean": float(np.median(hist)),
                        "std": max(0.45, float(hist.std())),
                    }

                base = self.baseline_rssi.get(bssid)
                if base is not None:
                    dev_db = abs(rssi - base["mean"])
                    roll_std = float(hist[-8:].std()) if len(hist) >= 4 else 0.0
                    roll_ptp = float(hist[-8:].max() - hist[-8:].min()) if len(hist) >= 4 else 0.0
                    # Gabungan shadowing tubuh (dev_db) + fluktuasi multipath (roll_std + ptp)
                    s_ap = (dev_db / max(1.0, base["std"] * 1.5)) + 1.3 * roll_std + 0.35 * roll_ptp
                    ap["baseline_dbm"] = round(base["mean"], 1)
                    ap["delta_db"] = round(rssi - base["mean"], 1)
                    ap_scores.append(s_ap)
                else:
                    ap["baseline_dbm"] = round(rssi, 1)
                    ap["delta_db"] = 0.0

                if ap.get("connected") and ap.get("rx_mbps", 0) > 0:
                    rx_val = float(ap["rx_mbps"])
                    self.rx_history.append(rx_val)
                    if self.baseline_rx_mean is None and len(self.rx_history) >= 6:
                        self.baseline_rx_mean = float(np.median(self.rx_history))
                    if self.baseline_rx_mean and self.baseline_rx_mean > 0:
                        rx_drop = max(0.0, (self.baseline_rx_mean - rx_val) / self.baseline_rx_mean)
                        if rx_drop > 0.12:
                            ap_scores.append(rx_drop * 8.0)

            raw_score = float(max(ap_scores)) if ap_scores else 0.0
            eff_thresh = 1.65 / self.sensitivity
            strong_thresh = 4.2 / self.sensitivity
            self._update_occupancy_locked(raw_score, eff_thresh, strong_thresh)

    def _step_esp32_csi(self):
        if not HAS_PYSERIAL:
            with self.lock:
                self.serial_error = "pyserial belum terpasang. Jalankan: python -m pip install pyserial"
                self._update_occupancy_locked(0.0, 1.5, 4.0)
            time.sleep(0.5)
            return

        port = self.com_port
        if not port:
            ports = list(serial.tools.list_ports.comports())
            if ports:
                port = ports[0].device
        if not port:
            with self.lock:
                self.serial_error = "ESP32 belum terdeteksi di port COM. Colokkan USB ESP32 atau ganti ke Windows Wi-Fi."
                self.seen_aps = 0
                self._update_occupancy_locked(0.0, 1.5, 4.0)
            time.sleep(0.6)
            return

        try:
            with serial.Serial(port, self.baudrate, timeout=0.5) as ser:
                with self.lock:
                    self.serial_error = None
                pkt_cnt = 0
                t_sec = time.time()
                while self.running and self.mode == "esp32_csi":
                    raw_line = ser.readline().decode("utf-8", errors="ignore")
                    amp = parse_esp32_csi_line(raw_line)
                    if amp is None:
                        continue
                    pkt_cnt += 1
                    with self.lock:
                        self.csi_window.append(amp)
                        if self.calibrating:
                            self.calib_csi_samples.append(amp)
                        if time.time() - t_sec >= 0.35:
                            self.csi_packets_per_sec = int(pkt_cnt / max(0.01, time.time() - t_sec))
                            pkt_cnt = 0
                            t_sec = time.time()
                            self.seen_aps = 1
                            self.total_known_aps = 1
                            if len(self.csi_window) >= 8:
                                mat = np.stack(list(self.csi_window), axis=0)
                                dyn_std = float(mat.std(axis=0).mean())
                                if self.baseline_csi_mean is not None:
                                    ratio = dyn_std / self.baseline_csi_std
                                    rho = compute_spatial_descriptor_1d(mat.mean(axis=0))
                                    if self.memory_rhos:
                                        sims = [float(np.dot(rho, r)) for r in self.memory_rhos]
                                        self.max_sim = max(sims)
                                        self.oom_flag = self.max_sim < 0.90
                                    score = max(0.0, ratio - 1.0) * 1.4
                                else:
                                    score = dyn_std
                                eff_thresh = 1.5 / self.sensitivity
                                strong_thresh = 4.0 / self.sensitivity
                                self._update_occupancy_locked(score, eff_thresh, strong_thresh)
        except Exception as exc:
            with self.lock:
                self.serial_error = f"Gagal membuka {port}: {exc}"
            time.sleep(1.0)

    def _step_widar_demo(self):
        """Memutar data CSI Widar3.0 nyata (saat occupied) vs sinyal ruang tenang (saat empty)."""
        with self.lock:
            occ = self.demo_occupied
            self.seen_aps = 1
            self.total_known_aps = 1
            self.latest_aps = [
                {
                    "bssid": "widar3.0:rx1:demo",
                    "ssid": "Widar3.0 CSI Replay (3x30x256)",
                    "rssi": -49.0 if not occ else -54.5,
                    "signal_pct": 98 if not occ else 84,
                    "baseline_dbm": -49.0,
                    "delta_db": 0.0 if not occ else -5.5,
                    "connected": True,
                }
            ]
            if occ and self._widar_files:
                arr = np.load(self._widar_files[self._widar_idx % len(self._widar_files)])
                self._widar_idx += 1
                arr_n = (arr - arr.mean()) / (arr.std() + 1e-6)
                dyn_std = float((arr_n - arr_n.mean(axis=-1, keepdims=True)).std())
                score = dyn_std * 4.2 + float(np.random.uniform(0.0, 0.35))
            elif occ:
                score = float(np.random.uniform(2.2, 3.6))
            else:
                score = float(np.random.uniform(0.15, 0.55))

            eff_thresh = 1.5 / self.sensitivity
            strong_thresh = 4.5 / self.sensitivity
            self._update_occupancy_locked(score, eff_thresh, strong_thresh)

    def _loop(self):
        while self.running:
            mode = self.mode
            if mode == "windows_wifi":
                self._step_windows_wifi()
                time.sleep(0.35)
            elif mode == "esp32_csi":
                self._step_esp32_csi()
            else:
                self._step_widar_demo()
                time.sleep(0.40)

    def snapshot(self) -> Dict:
        with self.lock:
            now_str = datetime.datetime.now().strftime("%H:%M:%S")
            if self.mode == "esp32_csi":
                footer_src = f"ESP32 CSI · {self.csi_packets_per_sec} pkt/s"
            elif self.mode == "widar_demo":
                footer_src = "Widar3.0 CSI Replay (1 of 1 receiver)"
            else:
                footer_src = f"{self.seen_aps} of {self.total_known_aps} access points seen"

            return {
                "people_count": self.people_count,
                "status_text": self.status_text,
                "updated_at": now_str,
                "footer_source": footer_src,
                "mode": self.mode,
                "calibrating": self.calibrating,
                "calibrated_at": self.calibrated_at,
                "sensitivity": self.sensitivity,
                "current_score": round(self.current_score, 3),
                "threshold": round(self.threshold, 3),
                "score_history": list(self.score_history),
                "aps": self.latest_aps,
                "oom_flag": self.oom_flag,
                "max_sim": round(self.max_sim, 3),
                "serial_error": self.serial_error,
                "demo_occupied": self.demo_occupied,
                "com_port": self.com_port or "",
            }


app = FastAPI(title="RELAY Wi-Fi Room Presence")
engine: Optional[PresenceEngine] = None


class ConfigBody(BaseModel):
    mode: Optional[str] = None
    sensitivity: Optional[float] = None
    com_port: Optional[str] = None
    demo_occupied: Optional[bool] = None


class CalibBody(BaseModel):
    duration_sec: float = 10.0


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/state")
def get_state():
    return JSONResponse(engine.snapshot())


@app.post("/api/calibrate")
def post_calibrate(body: CalibBody):
    engine.start_calibration(duration_sec=max(3.0, min(30.0, body.duration_sec)))
    return JSONResponse({"ok": True, "state": engine.snapshot()})


@app.post("/api/config")
def post_config(body: ConfigBody):
    engine.set_config(
        mode=body.mode,
        sensitivity=body.sensitivity,
        com_port=body.com_port,
        demo_occupied=body.demo_occupied,
    )
    return JSONResponse({"ok": True, "state": engine.snapshot()})


@app.get("/api/ports")
def list_ports():
    if not HAS_PYSERIAL:
        return JSONResponse({"pyserial": False, "ports": []})
    ports = [{"device": p.device, "description": p.description} for p in serial.tools.list_ports.comports()]
    return JSONResponse({"pyserial": True, "ports": ports})


@app.websocket("/ws")
async def ws_stream(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            await ws.send_text(json.dumps(engine.snapshot()))
            await asyncio.sleep(0.35)
    except WebSocketDisconnect:
        return
    except Exception:
        return


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def main():
    global engine
    parser = argparse.ArgumentParser(description="RELAY IRL Wi-Fi Presence Web App")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mode", type=str, default="windows_wifi", choices=["windows_wifi", "esp32_csi", "widar_demo"])
    parser.add_argument("--com", type=str, default=None, help="Port COM ESP32 (misal COM3)")
    parser.add_argument("--baud", type=int, default=115200)
    args = parser.parse_args()

    engine = PresenceEngine(initial_mode=args.mode, com_port=args.com, baudrate=args.baud)
    print(f"[RELAY IRL Web] Running at http://localhost:{args.port} | Mode: {args.mode}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
