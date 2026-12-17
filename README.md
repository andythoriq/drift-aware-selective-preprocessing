# Drift-Aware Selective Preprocessing for Robust Tabular Prediction under Temporal Distribution Shift

## Struktur Repositori

- `configs/experiment_config.yaml` — Konfigurasi eksperimen terkunci (*seeds*, 4 dataset *TabReD*, jendela $M=5$, sub-split 60/40 `val_model`/`val_cal`, kisi $\tau$ & sensitivitas ternormalisasi, hiperparameter/HPO, *circuit-breaker*, dan protokol uji statistik).
- `src/` — **Prototipe verifikasi protokol tahap proposal** (`preprocessing.py`, `windowing.py`, `audit.py`): *pre-imputation KS*, `SelectivePreprocessor` (imputasi netral `0.0` pascatransformasi untuk fitur *eligible*), *chronological/tie-safe windowing*, serta audit PII, determinisme *seed*, SHA-256 bobot beku, dan *circuit-breaker*.
- `tests/test_protocol.py` — Rangkaian 16 *unit test* sintetis cepat (`pytest`) untuk memverifikasi integritas protokol bebas *data leakage*, kontrak YAML, dan uji reliabilitas 3 lapis **tanpa** menjalankan pelatihan penuh *TabReD*.
- `requirements.txt` & `pyproject.toml` — Daftar dependensi Python kompatibel target `3.10`–`3.12` serta konfigurasi proyek/pengujian.
- `LICENSE` & `.gitignore` — Lisensi MIT untuk kode prototipe serta pengecualian lingkungan virtual, *cache*, *checkpoint* model, dan data mentah.

> **Catatan Status Tahap Proposal (Nol Fabrikasi Hasil):** Repositori ini memuat **prototipe verifikasi protokol pada data sintetis (`src/` & `tests/`)** serta konfigurasi terkunci pra-eksekusi. *Training pipeline* penuh pada 4 dataset *TabReD* (15 *random seeds* XGBoost & MLP) beserta pembekuan artefak `requirements-lock.txt` (`pip freeze > requirements-lock.txt`) akan dieksekusi pada tahap implementasi penuh.

## Reproducibility & Lingkungan Eksekusi

Disarankan menggunakan lingkungan virtual Python **`3.10`–`3.12`** (catatan: `torch>=2.2.0,<2.6.0` pada `requirements.txt` penuh belum menyediakan *wheel* bawaan di sebagian sistem Python `3.13+`):

```bash
python -m venv .venv

# macOS / Linux:
source .venv/bin/activate

# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Menjalankan Verifikasi Protokol (Data Sintetis — Ringan)

Untuk sekadar memverifikasi protokol pada data sintetis (tanpa mengunduh `torch`/`xgboost`), cukup pasang dependensi inti ringan (`pip install numpy scipy scikit-learn psutil PyYAML pytest`), lalu jalankan:

```bash
pytest -v tests/test_protocol.py
```

Saat inisiasi eksekusi penuh pada perangkat target, kunci seluruh versi pustaka eksak dengan:

```bash
pip freeze > requirements-lock.txt
```

## Kepatuhan Lisensi & Privasi Data

Kode sumber pada repositori ini dirilis di bawah lisensi MIT (`LICENSE`). Dataset *TabReD* (*Sberbank Housing*, *Delivery ETA*, *Ecom Offers*, *Homesite Insurance*) **tidak diunggah secara mentah** ke repositori ini demi menghormati lisensi masing-masing penyedia (Kaggle & *TabReD* authors) serta kebijakan `.gitignore`. Pengunduhan otomatis untuk tahap eksekusi akan memanfaatkan repositori resmi *TabReD* disertai verifikasi integritas dan audit bebas *Personally Identifiable Information* (PII) melalui `src/audit.py`.
