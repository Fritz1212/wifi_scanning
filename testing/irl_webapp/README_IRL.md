# RELAY IRL Wi-Fi Room Presence Web App (`localhost:8000`)

Aplikasi web real-time untuk menguji deteksi keberadaan orang (*people presence*) di ruangan nyata menggunakan sinyal Wi-Fi.

## Cara Menjalankan Langsung di Laptop Windows (Tanpa Alat Tambahan)

```powershell
cd C:\Users\ASUS\Documents\Github\wifi_scanning\testing
python irl_webapp/server.py
```

Lalu buka browser ke: **http://localhost:8000**

### Tips Uji Coba IRL (Mode `Windows Wi-Fi (Live RSSI)`):
1. Letakkan laptop berjarak **2–4 meter** dari router Wi-Fi Anda (misal `Chrisenza` atau **Ruijie EW1200**).
2. Klik tombol **`Calibrate Empty Room (10s)`** lalu menjauh dari garis lurus antara laptop & router selama 10 detik agar baseline ruang kosong tersimpan.
3. Setelah kalibrasi selesai, berjalan atau melintas di antara laptop dan router — angka **`0`** akan otomatis berubah menjadi **`1`** (`1 person is in the room`) atau **`2+`** saat gerakan kuat.
4. Klik **`Live Signal & Settings`** jika ingin melihat grafik sinyal real-time, mengubah sensitivitas (`0.4x – 2.5x`), atau berpindah ke mode **ESP32 CSI** / **Widar3.0 Replay**.

---

## Upgrade ke Mode ESP32 CSI + Router Ruijie EW1200 (Sensitivitas Jauh Lebih Tinggi)

Mode Wi-Fi bawaan laptop Windows hanya membaca 1 angka RSSI (resolusi 1 dB), sedangkan **ESP32 + Ruijie EW1200** membaca **52–64 subcarrier CSI penuh** (mampu mendeteksi gerakan halus & perubahan tata letak *Out-of-Memory* RELAY):

1. Pasang `pyserial`:
   ```powershell
   python -m pip install pyserial
   ```
2. Flash firmware resmi Espressif `esp-csi` (`examples/get-started/csi_recv_router`) ke ESP32 Anda dengan SSID/password **Ruijie EW1200**.
3. Colokkan ESP32 ke port USB laptop, buka **http://localhost:8000** $\rightarrow$ klik **`Live Signal & Settings`** $\rightarrow$ pilih **`ESP32 CSI (USB Serial)`**, klik **`Calibrate Empty Room (10s)`**, lalu uji gerakan di ruangan!
