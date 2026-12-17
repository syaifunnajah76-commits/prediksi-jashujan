import json
import math
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.metrics import mean_absolute_error, r2_score

app = FastAPI(title="API Prediksi Kebutuhan Jas Hujan - Jawa")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("model_jashujan.joblib")
with open("data_historis.json", "r", encoding="utf-8") as f:
    data_historis = json.load(f)

NAMA_BULAN = [
    "", "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember"
]


class InputCuaca(BaseModel):
    curah_hujan: float
    suhu: float
    kelembapan: float
    bulan: int


def tentukan_kategori(skor: float, curah_hujan_mingguan: float):
    if skor >= 45 or curah_hujan_mingguan >= 85:
        return (
            "Wajib Bawa Jas Hujan",
            "Curah hujan mingguan tinggi dan potensi kebutuhan jas hujan melonjak. Pastikan selalu sedia jas hujan sebelum berkendara.",
        )
    elif skor >= 22 or curah_hujan_mingguan >= 40:
        return (
            "Siaga Hujan",
            "Cuaca berpotensi hujan, sebaiknya simpan jas hujan di bagasi motor atau tas.",
        )
    return (
        "Cenderung Cerah",
        "Curah hujan mingguan dan indeks kebutuhan jas hujan tergolong rendah.",
    )


def hitung_metrik_model():
    df = pd.DataFrame(data_historis)
    if "bulan" not in df.columns:
        df["bulan"] = pd.to_datetime(df["tanggal"]).dt.month
    X = df[["curah_hujan", "suhu", "kelembapan", "bulan"]]
    y_true = df["skor_jashujan"]
    y_pred = model.predict(X)
    return {
        "algoritma": "Random Forest Regressor",
        "total_sampel": len(df),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "r2_score": round(float(r2_score(y_true, y_pred)), 2),
    }


METRIK_MODEL = hitung_metrik_model()


@app.get("/api/metrics")
def get_metrics():
    return METRIK_MODEL


@app.get("/api/historis")
def get_historis():
    return data_historis[-104:]  # 2 tahun terakhir (104 minggu)


@app.get("/api/forecast")
def get_forecast(target_year: int = Query(default=2027, ge=2022, le=2035)):
    df_hist = pd.DataFrame(data_historis)
    df_hist["dt"] = pd.to_datetime(df_hist["tanggal"])
    if "bulan" not in df_hist.columns:
        df_hist["bulan"] = df_hist["dt"].dt.month
    df_hist["minggu_ke"] = df_hist["dt"].dt.isocalendar().week.astype(int)

    tanggal_terakhir = df_hist["dt"].iloc[-1]
    tahun_dasar = int(tanggal_terakhir.year)

    if target_year <= tahun_dasar:
        target_year = tahun_dasar + 1

    tanggal_batas_akhir = pd.Timestamp(year=target_year, month=12, day=31)
    total_minggu = max(1, int((tanggal_batas_akhir - tanggal_terakhir).days // 7))

    # Profil cuaca musiman berdasarkan minggu ke-1 s.d. 52
    stat_mingguan = (
        df_hist.groupby("minggu_ke")
        .agg(
            hujan_mean=("curah_hujan", "mean"),
            hujan_std=("curah_hujan", "std"),
            suhu_mean=("suhu", "mean"),
            suhu_std=("suhu", "std"),
            lembap_mean=("kelembapan", "mean"),
            lembap_std=("kelembapan", "std"),
        )
        .fillna(0)
        .to_dict("index")
    )

    idx_waktu = np.arange(len(df_hist))
    slope_skor = float(np.polyfit(idx_waktu, df_hist["skor_jashujan"], 1)[0])
    slope_terkendali = max(-0.02, min(0.04, slope_skor * 0.4))

    base_mae = max(3.5, METRIK_MODEL["mae"])
    timeline = []

    for i in range(1, total_minggu + 1):
        tanggal_depan = tanggal_terakhir + pd.DateOffset(weeks=i)
        bulan_ke = int(tanggal_depan.month)
        tahun_ke = int(tanggal_depan.year)
        minggu_ke = int(tanggal_depan.isocalendar().week)

        st = stat_mingguan.get(minggu_ke) or stat_mingguan.get(52)
        gelombang_iklim = (
            0.7 * math.sin(2 * math.pi * i / 165.0)
            + 0.35 * math.cos(2 * math.pi * i / 82.0)
        )

        hujan_sim = max(
            2.0,
            float(st["hujan_mean"] + gelombang_iklim * min(st["hujan_std"], 22.0)),
        )
        suhu_sim = float(
            np.clip(
                st["suhu_mean"] - gelombang_iklim * min(st["suhu_std"], 0.5),
                21.0,
                34.0,
            )
        )
        lembap_sim = float(
            np.clip(
                st["lembap_mean"] + gelombang_iklim * min(st["lembap_std"], 3.0),
                55.0,
                96.0,
            )
        )

        df_input = pd.DataFrame([{
            "curah_hujan": hujan_sim,
            "suhu": suhu_sim,
            "kelembapan": lembap_sim,
            "bulan": bulan_ke,
        }])

        prediksi_rf = float(model.predict(df_input)[0])
        efek_tren = slope_terkendali * math.sqrt(i) * 1.4
        skor = max(1.0, min(98.0, round(prediksi_rf + efek_tren, 1)))

        margin_error = round(base_mae * (1 + 0.006 * i), 1)
        batas_bawah = max(0.0, round(skor - margin_error, 1))
        batas_atas = min(100.0, round(skor + margin_error, 1))

        status, _ = tentukan_kategori(skor, hujan_sim)

        timeline.append({
            "tanggal": tanggal_depan.strftime("%Y-%m-%d"),
            "tahun": tahun_ke,
            "bulan": bulan_ke,
            "prediksi_skor": skor,
            "batas_bawah": batas_bawah,
            "batas_atas": batas_atas,
            "curah_hujan": round(hujan_sim, 1),
            "status": status,
        })

    df_fc = pd.DataFrame(timeline)
    ringkasan_tahunan = []
    for thn, grup in df_fc.groupby("tahun"):
        idx_puncak = grup["prediksi_skor"].idxmax()
        baris_puncak = grup.loc[idx_puncak]
        skor_max = round(float(baris_puncak["prediksi_skor"]), 1)
        skor_avg = round(float(grup["prediksi_skor"].mean()), 1)
        hujan_avg = round(float(grup["curah_hujan"].mean()), 1)
        status_puncak, _ = tentukan_kategori(skor_max, float(baris_puncak["curah_hujan"]))

        ringkasan_tahunan.append({
            "tahun": int(thn),
            "rata_rata_skor": skor_avg,
            "skor_tertinggi": skor_max,
            "bulan_puncak": NAMA_BULAN[int(baris_puncak["bulan"])],
            "rata_rata_hujan": hujan_avg,
            "status": status_puncak,
        })

    return {
        "tahun_awal_data": tahun_dasar,
        "target_year": target_year,
        "timeline": timeline,
        "ringkasan_tahunan": ringkasan_tahunan,
    }


@app.post("/api/predict")
def predict_jashujan(data: InputCuaca):
    df_input = pd.DataFrame([{
        "curah_hujan": data.curah_hujan,
        "suhu": data.suhu,
        "kelembapan": data.kelembapan,
        "bulan": data.bulan,
    }])

    hasil = float(model.predict(df_input)[0])
    skor = max(0.0, min(100.0, round(hasil, 1)))
    status, saran = tentukan_kategori(skor, data.curah_hujan)

    return {
        "skor_kebutuhan": skor,
        "status": status,
        "saran": saran,
    }