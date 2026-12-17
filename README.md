# Drift-Aware Selective Preprocessing for Robust Tabular Prediction under Temporal Distribution Shift

## Struktur Repositori

- `configs/experiment_config.yaml` — Konfigurasi eksperimen terkunci (*seeds*, 4 dataset *TabReD*, jendela $M=5$, sub-split 70/30, kisi $\tau$, hiperparameter/HPO, dan protokol uji statistik).
- `src/` — **Prototipe verifikasi protokol tahap proposal** (`preprocessing.py`, `windowing.py`, `audit.py`): *pre-imputation KS*, `SelectivePreprocessor`, *chronological/tie-safe windowing*, serta audit PII, determinisme *seed*, SHA-256 bobot beku, dan *circuit-breaker*.
- `tests/test_protocol.py` — Rangkaian *unit test* sintetis cepat (`pytest`) untuk memverifikasi integritas protokol bebas *data leakage* dan uji reliabilitas 3 lapis **tanpa** menjalankan pelatihan penuh *TabReD*.
- `requirements.txt` — Daftar dependensi Python kompatibel target `3.10`–`3.12`.

> **Catatan Status Tahap Proposal (Nol Fabrikasi Hasil):** Repositori ini memuat **prototipe verifikasi protokol pada data sintetis (`src/` & `tests/`)** serta konfigurasi terkunci pra-eksekusi. *Training pipeline* penuh pada 4 dataset *TabReD* (15 *random seeds* XGBoost & MLP) beserta pembekuan artefak `requirements-lock.txt` (`pip freeze > requirements-lock.txt`).

## Reproducibility & Lingkungan Eksekusi

Disarankan menggunakan lingkungan virtual Python `3.10`–`3.12`:

```bash
python -m venv .venv

# macOS / Linux:
source .venv/bin/activate

# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Menjalankan Verifikasi Protokol (Data Sintetis)

```bash
pytest -v tests/test_protocol.py
```

Saat inisiasi eksekusi penuh pada perangkat target, kunci seluruh versi pustaka eksak dengan:

```bash
pip freeze > requirements-lock.txt
```

## Kepatuhan Lisensi & Privasi Data

Dataset *TabReD* (*Sberbank Housing*, *Delivery ETA*, *Ecom Offers*, *Homesite Insurance*) **tidak diunggah secara mentah** ke repositori ini demi menghormati lisensi masing-masing penyedia (Kaggle & *TabReD* authors) serta kebijakan `.gitignore`. Pengunduhan otomatis untuk tahap eksekusi akan memanfaatkan *TabReD* resmi disertai verifikasi integritas dan audit bebas *Personally Identifiable Information* (PII) melalui `src/audit.py`.
