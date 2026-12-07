FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    MPLCONFIGDIR=/tmp/loan_app_mplconfig

# Install Tesseract OCR engine and OpenCV/PyMuPDF runtime shared libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application source, ML artifacts, templates, static files, and dataset
COPY . .

# Ensure writable runtime directories exist (including Hugging Face Spaces non-root UID 1000)
RUN mkdir -p /app/instance /app/uploads /app/reports /tmp/loan_app_mplconfig \
    && chmod -R 777 /app/instance /app/uploads /app/reports /tmp/loan_app_mplconfig

# Retrain / verify ML pipeline compatibility inside the container if needed, or validate load
RUN python -c "from ml.predictor import predict; print('ML pipeline verified:', predict({'monthly_income':80000,'coapplicant_income':0,'loan_amount':500000,'loan_tenure':60,'credit_score':750,'existing_loans':0,'existing_monthly_emi':0})['likelihood_display'])"

EXPOSE 7860

# Single worker with 4 threads keeps SQLite locking safe and preserves in-memory _processing_status polling
CMD ["sh", "-c", "gunicorn --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:${PORT:-7860} wsgi:app"]
