import os
import secrets
import shutil
import tempfile

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


def _load_dotenv(path: str) -> None:
    """
    Tiny .env reader (no extra package). Lines look like  KEY=value  (quotes optional).
    Real environment variables always win. This avoids shell-specific syntax problems
    (cmd uses `set`, PowerShell uses `$env:`), so settings work the same everywhere.
    """
    if not os.path.exists(path):
        return
    with open(path, encoding='utf-8-sig') as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


_load_dotenv(os.path.join(BASE_DIR, '.env'))

# ── Flat config variables (imported directly by app.py) ─────────────────
# Secrets and machine-specific paths come from environment variables so that
# nothing sensitive is committed to source control.
#   SECRET_KEY          – set a long random value in production
#   REVIEWER_PASSWORD   – if set, reviewer actions (manual review, delete,
#                         history) require login at /login
#   TESSERACT_CMD       – full path to tesseract if it is not on PATH
#   LOAN_DATABASE_URI / LOAN_UPLOAD_FOLDER – override locations (used by tests)

# Optional persistent data root (e.g. Render Disk or HF Spaces /data)
DATA_DIR = os.environ.get('DATA_DIR', '').strip() or (
    '/data' if os.path.isdir('/data') and os.access('/data', os.W_OK) else BASE_DIR
)

# Ensure Matplotlib uses a writable config/cache directory in containers/sandboxes
os.environ.setdefault('MPLCONFIGDIR', os.path.join(tempfile.gettempdir(), 'loan_app_mplconfig'))

SECRET_KEY = os.environ.get('SECRET_KEY')
if not SECRET_KEY:
    # Random per-process key: safe default, but sessions reset on restart.
    SECRET_KEY = secrets.token_hex(32)
    print('[WARN] SECRET_KEY env var not set - using a temporary random key.')

INSTANCE_DIR = os.path.join(DATA_DIR, 'instance')
_raw_db_url = (
    os.environ.get('LOAN_DATABASE_URI')
    or os.environ.get('DATABASE_URL')
    or ''
).strip()
if _raw_db_url.startswith('postgres://'):
    _raw_db_url = 'postgresql://' + _raw_db_url[len('postgres://'):]

SQLALCHEMY_DATABASE_URI = _raw_db_url or (
    'sqlite:///' + os.path.join(INSTANCE_DIR, 'loan.db').replace('\\', '/')
)
SQLALCHEMY_TRACK_MODIFICATIONS = False
SQLALCHEMY_ENGINE_OPTIONS = (
    {'connect_args': {'timeout': 30}}
    if SQLALCHEMY_DATABASE_URI.startswith('sqlite:')
    else {'pool_pre_ping': True}
)

UPLOAD_FOLDER      = os.environ.get('LOAN_UPLOAD_FOLDER') or os.path.join(DATA_DIR, 'uploads')
REPORTS_DIR        = os.environ.get('LOAN_REPORTS_DIR') or os.path.join(DATA_DIR, 'reports')
MAX_CONTENT_LENGTH = 16 * 1024 * 1024   # 16 MB per request (all files together)
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'pdf', 'bmp', 'tiff'}
ML_PIPELINE_PATH   = os.path.join(BASE_DIR, 'ml', 'loan_pipeline.pkl')
ML_MODEL_PATH      = os.path.join(BASE_DIR, 'ml', 'loan_model.pkl')
ML_SCALER_PATH     = os.path.join(BASE_DIR, 'ml', 'scaler.pkl')
ML_FEATURES_PATH   = os.path.join(BASE_DIR, 'ml', 'feature_names.pkl')


def _find_tesseract() -> str:
    env = os.environ.get('TESSERACT_CMD')
    if env:
        return env
    found = shutil.which('tesseract')
    if found:
        return found
    for candidate in (
        r'C:\Program Files\Tesseract-OCR\tesseract.exe',
        '/usr/bin/tesseract',
        '/usr/local/bin/tesseract',
    ):
        if os.path.exists(candidate):
            return candidate
    return 'tesseract'


TESSERACT_CMD = _find_tesseract()

# Site login. The login page appears when the website is opened.
#   REVIEWER_PASSWORD=your-password   (in .env)  -> use your own password (recommended)
#   REVIEWER_PASSWORD=                (empty)    -> switches the login off
# If it is not set at all, the DEMO password below is used.
DEFAULT_DEMO_PASSWORD = 'loan@123'
REVIEWER_PASSWORD = os.environ.get('REVIEWER_PASSWORD', DEFAULT_DEMO_PASSWORD).strip().strip('"').strip("'")
if REVIEWER_PASSWORD == DEFAULT_DEMO_PASSWORD:
    print(f'[WARN] Using the DEMO login password "{DEFAULT_DEMO_PASSWORD}". '
          'Set REVIEWER_PASSWORD in the .env file to choose your own.')

# 0 = stay signed in until you click Logout or close the browser. N = also sign out after N idle minutes.
REVIEWER_SESSION_MINUTES = int(os.environ.get('REVIEWER_SESSION_MINUTES', '0'))

# Mask Aadhaar / PAN numbers before OCR text is stored in the database
MASK_OCR_TEXT = os.environ.get('MASK_OCR_TEXT', '1') != '0'

# Ensure required directories exist at import time
os.makedirs(INSTANCE_DIR, exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
