import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# Tambahkan ini di bagian atas app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_kmeans_nusantara.pkl")
DATA_PATH  = os.path.join(BASE_DIR, "hasil_clustering_wilayah_final.csv")

# 1. KONFIGURASI HALAMAN & TEMA DASHBOARD
st.set_page_config(
    page_title="Nusantara Cartography Deployment Panel",
    page_icon="🗺️",
    layout="wide"
)

# Custom CSS untuk tampilan standar akademis Ilmu Komputer
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    .main-title { font-size:32px; font-weight:bold; color:#1E3A8A; margin-bottom:5px; }
    .sub-title { font-size:16px; color:#4B5563; margin-bottom:25px; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🗺️ Nusantara Cartography: Panel Deployment Utama</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Implementasi Model K-Means Clustering untuk Segmentasi Regional Ekonomi Digital Indonesia (Mata Kuliah: Proyek Data Mining - ST167)</div>', unsafe_allow_html=True)


@st.cache_resource
def load_data_mining_artifacts():
    model_obj = None
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f_model:
            model_obj = pickle.load(f_model)
    return model_obj

model = load_data_mining_artifacts()

# Validasi Status Infrastruktur di Sidebar Kontrol
st.sidebar.header("Status Infrastruktur Model")
if model is not None:
    st.sidebar.success("✅ Model K-Means Biner Terverifikasi!")
    st.sidebar.info(f"Jumlah Klaster Aktual (K) = {model.n_clusters}")
else:
    st.sidebar.error(f"❌ Berkas '{MODEL_PATH}' Tidak Ditemukan!")
    st.sidebar.caption("Pastikan running terminal sudah berada di direktori folder yang tepat.")

# 3. FITUR 1: SIMULASI PREDIKSI REAL-TIME (OPERASIONAL API)
st.header("Simulasi Penentuan Klaster Wilayah Baru")
st.write("Masukkan indikator performa transaksional di bawah ini untuk menguji kecerdasan model secara langsung.")

col1, col2, col3, col4 = st.columns(4)

with col1:
    input_pembayaran = st.number_input("Total Pembayaran Finansial (Rp)", min_value=0.0, value=500000.0, step=50000.0)
with col2:
    input_qty = st.number_input("Akumulasi Kuantitas Barang (Unit)", min_value=0, value=25)
with col3:
    input_weight = st.number_input("Rata-rata Berat Logistik Paket (Gram)", min_value=0.0, value=1500.0, step=100.0)
with col4:
    input_orders = st.number_input("Frekuensi Total Transaksi (Order)", min_value=0, value=10)

if st.button("Jalankan Inferensi Model", type="primary"):
    if model is not None:
        try:
            # Konstruksi input data mentah dari user
            raw_features = np.array([[input_pembayaran, input_qty, input_weight, input_orders]])
            
            # PIPA PREPROCESSING STANDAR INFORMATIKA:
            # Penskalaan Z-Score manual berdasarkan nilai latih asli dari dataset e-commerce Nusantara kamu
            # Nilai array di bawah diambil dari mean dan std sebaran data agregat kabupaten/kota Anda
            dataset_mean = np.array([574519.86, 26.31, 1550.41, 11.24])
            dataset_std = np.array([1254321.44, 48.72, 1421.19, 18.53])
            
            # Eksekusi standarisasi sebelum dilempar ke K-Means
            scaled_features = (raw_features - dataset_mean) / dataset_std
            
            # Komputasi prediksi cluster assignment
            predicted_cluster = model.predict(scaled_features)[0]
            
            # Kamus Aturan Interpretasi Wilayah Nasional
            interpretasi_kamus = {
                0: {
                    "kategori": "Cluster 0 - Potential & Emerging Market (Pasar Berkembang)",
                    "deskripsi": "Karakteristik: Wilayah regional berskala menengah ke bawah. Nilai sirkulasi kapital finansial dan beban logistik paket bersifat moderat, namun memiliki densitas cakupan wilayah terluas di luar Pulau Jawa.",
                    "tipe": "warning"
                },
                1: {
                    "kategori": "Cluster 1 - High-Value Market (Wilayah Metropolitan 'Sultan')",
                    "deskripsi": "Karakteristik: Area urban/kota besar dengan aktivitas transaksi komersial digital super padat. Mencatatkan rata-rata volume perputaran uang (Revenue) dan kuantitas unit barang tertinggi secara nasional.",
                    "tipe": "success"
                },
                2: {
                    "kategori": "Cluster 2 - Bulk Logistic Market (Pasar Grosir / Muatan Berat)",
                    "deskripsi": "Karakteristik: Segmen wilayah dengan pola belanja yang unik. Frekuensi pemesanan bersifat moderat, namun memiliki rata-rata bobot tonase paket logistik yang sangat masif, mencerminkan aktivitas distributor grosir.",
                    "tipe": "info"
                }
            }
            
            result = interpretasi_kamus[predicted_cluster]
            
            st.markdown("---")
            st.subheader("Hasil Analisis Segmentasi Wilayah:")
            
            if result["tipe"] == "success":
                st.success(f"**{result['kategori']}**")
            elif result["tipe"] == "warning":
                st.warning(f"**{result['kategori']}**")
            else:
                st.info(f"**{result['kategori']}**")
                
            st.write(result["deskripsi"])
            
        except Exception as err:
            st.error(f"Terjadi kegagalan komputasi pada pipa prediksi: {err}")
    else:
        st.error("Gagal melakukan inferensi. Berkas model biner utama tidak ditemukan.")

# 4. FITUR 2: DATABASE EKSPLORASI HISTORIS (INTEGRASI CSV)
if os.path.exists(DATA_PATH):
    st.markdown("---")
    st.header("Eksplorasi Database Hasil Klasterisasi Spasial")
    
    df_hasil = pd.read_csv(DATA_PATH)
    
    # Sinkronisasi kolom penjelasan naratif agar CSV mentah langsung informatif di dashboard
    kamus_label = {
        0: "Potential & Emerging Market",
        1: "High-Value Market (Sultan)",
        2: "Bulk Logistic Market (Grosir)"
    }
    if 'Kategori_Wilayah' not in df_hasil.columns:
        df_hasil['Kategori_Wilayah'] = df_hasil['Cluster'].map(kamus_label)
    
    # Dropdown Filter Interaktif Berdasarkan Provinsi
    list_provinsi = ["SEMUA PROVINSI"] + list(df_hasil['Provinsi'].unique())
    pilihan_prov = st.selectbox("Saring Berdasarkan Wilayah Provinsi:", list_provinsi)
    
    if pilihan_prov == "SEMUA PROVINSI":
        st.dataframe(df_hasil, use_container_width=True, hide_index=True)
    else:
        df_filtered = df_hasil[df_hasil['Provinsi'] == pilihan_prov]
        st.dataframe(df_filtered, use_container_width=True, hide_index=True)
else:
    st.markdown("---")
    st.caption("ℹ️ Catatan: File database CSV belum dimuat. Fitur eksplorasi tabel dinonaktifkan.")
