# Hand Tracking Filter Web

Aplikasi hand tracking berbasis browser untuk Netlify. Semua deteksi dan filter berjalan di browser; tidak ada server Python yang diperlukan.

## Jalankan lokal

Gunakan server lokal HTTPS atau HTTP:

```powershell
python -m http.server 8000
```

Buka `http://localhost:8000`.

## Upload ke GitHub

1. Buat repository baru di GitHub.
2. Upload seluruh isi folder ini, terutama `index.html`, `netlify.toml`, dan `hand_landmarker.task`.
3. Pastikan nama repository tidak memblokir file model.

## Deploy ke Netlify

1. Login ke Netlify.
2. Pilih **Add new project** > **Import an existing project**.
3. Pilih repository GitHub.
4. Isi build setting:
   - Build command: kosongkan
   - Publish directory: `.` atau kosongkan
5. Klik **Deploy**.
6. Setelah deploy selesai, buka alamat Netlify dan pilih **Aktifkan Kamera**.

## Penting

- Kamera memerlukan HTTPS. Netlify menyediakan HTTPS secara otomatis.
- Browser wajib mengizinkan akses kamera.
- Gestur yang tersedia:
  - Jempol ke bawah: `EXTREME THUNDERSTORM` dengan hujan dan petir
  - Bentuk hati menggunakan ibu jari dan telunjuk: `FLYING LOVE`
  - Jari telunjuk dan jari tengah membentuk gestur dua jari: `CYBERPUNK LASER CLUB`
