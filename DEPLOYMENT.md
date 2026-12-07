# Production Deployment Guide

## Recommended Free Hosting Platform: Hugging Face Spaces (Docker)

**Why Hugging Face Spaces (Docker SDK)?**
- Free tier includes **16 GB RAM and 2 vCPU** (ideal for `scikit-learn`, `shap`, `pandas`, `opencv-python`, `PyMuPDF`, and `tesseract-ocr`).
- Supports `Dockerfile` out of the box on port `7860` with zero code changes.
- Optional `/data` persistent storage is auto-detected by `config.py` (`DATA_DIR`).

### Deploy on Hugging Face Spaces (3 Minutes)
1. Sign in at https://huggingface.co/spaces and click **Create new Space**.
2. Choose **Space SDK: Docker** -> **Blank** -> **Public** or **Private** -> **Free (2 vCPU, 16 GB)**.
3. Set **Variables and Secrets** in Space **Settings**:
   - **Secrets**: `SECRET_KEY` (long random hex string), `REVIEWER_PASSWORD` (your login password, or empty to disable login)
   - **Variables**: `REVIEWER_SESSION_MINUTES=30`, `MASK_OCR_TEXT=1`
4. Push or upload this folder (excluding `venv/`, `backups/`, `uploads/`, `instance/*.db`, `.env`) with a Space `README.md` header:
   ```yaml
   ---
   title: AI Loan Document Assistant
   sdk: docker
   app_port: 7860
   ---
   ```
5. Hugging Face builds `Dockerfile`, verifies `ml/loan_pipeline.pkl`, installs `tesseract-ocr`, and exposes the live HTTPS URL.

---

## Alternative Free Platform: Render (Docker Blueprint)

Included `render.yaml` deploys directly on Render:
1. Push this project to a GitHub repository.
2. Open https://dashboard.render.com -> **New +** -> **Blueprint** -> connect your repo.
3. Render reads `render.yaml`, builds `Dockerfile`, generates `SECRET_KEY`, prompts for `REVIEWER_PASSWORD`, and probes `/healthz`.
4. Note: Render's free web tier uses 512 MB RAM and ephemeral filesystem (uploaded files & SQLite reset on redeploy/sleep). Attach a Render Disk (`DATA_DIR=/var/data`) or set `DATABASE_URL` to Postgres for persistence.

---

## Local Production Server (Windows / Linux)

- **Windows (Waitress)**:
  ```powershell
  pip install waitress
  waitress-serve --listen=0.0.0.0:5000 --threads=4 wsgi:app
  ```
- **Linux / Docker (Gunicorn)**:
  ```bash
  gunicorn --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:${PORT:-7860} wsgi:app
  ```
> Always run `--workers 1` with `--threads 4` so AJAX `/api/status/<app_id>` polling shares memory with background OCR threads and SQLite writes remain serialized.
