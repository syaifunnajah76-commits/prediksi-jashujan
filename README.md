# RainSense AI — Prediksi Kebutuhan Jas Hujan (Pulau Jawa)

Aplikasi web berbasis Machine Learning untuk menganalisis tren dan memprediksi kebutuhan jas hujan di Jawa Barat, Jawa Tengah, dan Jawa Timur menggunakan data cuaca Open-Meteo dan Google Trends (2021–2026).

## Tech Stack
- **Frontend:** Next.js, Tailwind CSS, Recharts, Lucide Icons
- **Backend:** FastAPI, Python, pandas, NumPy, scikit-learn (Random Forest Regressor), joblib

## Menjalankan Secara Lokal

### Backend
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000