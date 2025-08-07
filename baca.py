import numpy as np

# Ganti 'nama_file.npy' dengan nama file Anda
nama_file = 'models/X_val.npy'

try:
    # Memuat data dari file .npy
    data = np.load(nama_file)

    # Menampilkan isi data
    print("Isi dari file:", nama_file)
    print(data)

    # Anda juga bisa melihat informasi tambahan tentang array tersebut
    print("\nInformasi tambahan:")
    print("Tipe data:", data.dtype)
    print("Bentuk (shape):", data.shape)
    print("Jumlah dimensi:", data.ndim)

except FileNotFoundError:
    print(f"Error: File '{nama_file}' tidak ditemukan.")
except Exception as e:
    print(f"Terjadi error: {e}")