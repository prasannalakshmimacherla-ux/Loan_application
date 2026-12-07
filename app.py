"""
app.py – Main Flask application for AI Loan Document Verification Assistant.

Multi-page flow:
  /                  -> index (landing page / dashboard)
  /apply             -> Step 1: applicant details form
  /upload/<app_id>   -> Step 2: document upload
  /process/<app_id>  -> Step 3: OCR + verification + prediction (background)
  /results/<app_id>  -> Step 4: results dashboard (Overview, Verification, Review, AI, Applicant)
  /manual_review/<id>-> Reviewer final decision (permanently locked once saved)
  /download/<app_id> -> Optional PDF download
  /history           -> All past applications
  /api/status/<id>   -> AJAX polling for processing status
  /login, /logout    -> Site login: shown first when the website is opened

Automated Approval & Manual Review Policy:
  - Automatically sets final decision to Approved (Manual Review Not Required,
    permanently locked) ONLY when all 6 mandatory documents are uploaded and verified,
    OCR extraction succeeds, all details match, ML prediction succeeds, and all
    underwriting eligibility criteria are satisfied.
  - Otherwise routes the application to Manual Review Pending for authorised officer review.
"""

import os
import re
import json
import hmac
import time
import threading
from datetime import datetime, timezone
from functools import wraps
from urllib.parse import urlparse

from flask import (
    Flask, render_template, request, redirect,
    url_for, jsonify, send_file, flash, session, abort
)
from sqlalchemy import inspect, text, or_, event
from werkzeug.utils import secure_filename
from werkzeug.middleware.proxy_fix import ProxyFix

import config as _cfg
from config import (
    SECRET_KEY, SQLALCHEMY_DATABASE_URI, UPLOAD_FOLDER,
    ALLOWED_EXTENSIONS, MAX_CONTENT_LENGTH
)

# Optional settings: fall back to safe defaults if an older config.py is still in use
REVIEWER_PASSWORD = str(getattr(_cfg, 'REVIEWER_PASSWORD', os.environ.get('REVIEWER_PASSWORD', ''))).strip().strip('"').strip("'")
MASK_OCR_TEXT     = getattr(_cfg, 'MASK_OCR_TEXT', os.environ.get('MASK_OCR_TEXT', '1') != '0')
def _minutes(value) -> int:
    try:
        return max(0, int(str(value).strip()))
    except (ValueError, TypeError):
        return 0


# 0 (default) = stay signed in until Logout / browser closed; N = also sign out after N idle minutes
REVIEWER_SESSION_SECONDS = _minutes(getattr(_cfg, 'REVIEWER_SESSION_MINUTES',
                                            os.environ.get('REVIEWER_SESSION_MINUTES', 0))) * 60
from models.database import db, Applicant, LoanApplication, Document
from ocr.ocr_engine import extract_text, extract_fields
from ocr.verifier import verify_document, aggregate_verification, REQUIRED_DOCS
from ml.predictor import predict
from ml.explainer import explain
from ml.features import repayment_metrics
from ml.risk import get_risk_level, format_approval_likelihood
from ml.rules import evaluate_lending_rules
from reports.pdf_generator import generate_report, REPORTLAB_AVAILABLE

# ── App setup ─────────────────────────────────────────────────────────
app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)
app.secret_key = SECRET_KEY
app.config['SQLALCHEMY_DATABASE_URI']  = SQLALCHEMY_DATABASE_URI
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SQLALCHEMY_ENGINE_OPTIONS'] = getattr(_cfg, 'SQLALCHEMY_ENGINE_OPTIONS', {})
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'

db.init_app(app)

with app.app_context():
    if SQLALCHEMY_DATABASE_URI.startswith('sqlite:'):
        @event.listens_for(db.engine, 'connect')
        def _set_sqlite_wal(dbapi_connection, _connection_record):
            try:
                cur = dbapi_connection.cursor()
                cur.execute('PRAGMA journal_mode=WAL;')
                cur.execute('PRAGMA synchronous=NORMAL;')
                cur.close()
            except Exception:
                pass

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

if REVIEWER_PASSWORD:
    _idle = (f"idle sign-out after {REVIEWER_SESSION_SECONDS // 60} min" if REVIEWER_SESSION_SECONDS
             else "stays signed in until Logout or the browser is closed")
    print(f"[INFO] Login ENABLED - the login page shows when the website is opened ({_idle}).")
else:
    print("[WARN] Reviewer login is DISABLED - set REVIEWER_PASSWORD (see README) to turn it on.")


def _migrate_db():
    """Add newly introduced columns to an existing database (works for any URI)."""
    needed_cols = [
        ('manual_review_status', "TEXT DEFAULT 'Pending'"),
        ('reviewer_comments',    'TEXT'),
        ('reviewer_decision',    'TEXT'),
        ('reviewed_at',          'DATETIME'),
        ('is_locked',            'BOOLEAN DEFAULT 0'),
        ('decision_reason',      'TEXT'),
    ]
    try:
        insp = inspect(db.engine)
        if 'applicants' in insp.get_table_names():
            app_existing = {c['name'] for c in insp.get_columns('applicants')}
            with db.engine.begin() as conn:
                for col_name, col_type in (
                    ('existing_monthly_emi', 'FLOAT'),
                    ('interest_rate', 'FLOAT'),
                ):
                    if col_name not in app_existing:
                        conn.execute(text(
                            f'ALTER TABLE applicants ADD COLUMN {col_name} {col_type}'
                        ))
        if 'loan_applications' not in insp.get_table_names():
            return
        existing = {c['name'] for c in insp.get_columns('loan_applications')}
        with db.engine.begin() as conn:
            for col_name, col_type in needed_cols:
                if col_name not in existing:
                    conn.execute(text(
                        f'ALTER TABLE loan_applications ADD COLUMN {col_name} {col_type}'
                    ))
    except Exception as exc:
        print(f"[WARN] Database column migration notice: {exc}")


with app.app_context():
    db.create_all()
    _migrate_db()


@app.template_filter('currency')
def currency_filter(value):
    try:
        return f"{float(value or 0):,.0f}"
    except (ValueError, TypeError):
        return '0'


@app.template_filter('likelihood')
def likelihood_filter(la):
    return format_approval_likelihood(la.approval_probability, la.verification_status)


# ── Helpers ───────────────────────────────────────────────────────────
_processing_status: dict = {}   # app_id -> {'status', 'message', 'progress'}
_pipeline_lock = threading.Lock()

LOCKED_MESSAGE = ('This application has already been permanently finalized and locked. '
                  'Decisions cannot be altered or reversed.')


def _json_default(o):
    """Make numpy scalars/arrays and other odd types JSON-serialisable."""
    if hasattr(o, 'tolist'):
        return o.tolist()
    if hasattr(o, 'item'):
        return o.item()
    return str(o)


def _utcnow() -> datetime:
    """Naive UTC timestamp (keeps compatibility with existing SQLite rows)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _get_or_404(model, pk):
    obj = db.session.get(model, pk)
    if obj is None:
        abort(404)
    return obj


def _is_locked(loan_app) -> bool:
    """Single source of truth for 'decision is permanently final'."""
    return bool(
        getattr(loan_app, 'is_locked', False)
        or (loan_app.manual_review_status == 'Completed' and loan_app.reviewer_decision)
    )


def _manual_review_required(loan_app) -> bool:
    """Manual review applies only to applications the system could NOT auto-approve."""
    return loan_app.manual_review_status != 'Not Required'


def _allowed(filename: str) -> bool:
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


_MAGIC = {
    'pdf':  (b'%PDF',),
    'png':  (b'\x89PNG',),
    'jpg':  (b'\xff\xd8\xff',),
    'jpeg': (b'\xff\xd8\xff',),
    'bmp':  (b'BM',),
    'tiff': (b'II*\x00', b'MM\x00*'),
}


def _content_matches_extension(file) -> bool:
    """Check the file header matches the claimed extension."""
    ext = file.filename.rsplit('.', 1)[-1].lower()
    head = file.stream.read(8)
    file.stream.seek(0)
    return any(head.startswith(sig) for sig in _MAGIC.get(ext, ()))


def _resolve_path(path: str) -> str:
    """DB stores paths relative to UPLOAD_FOLDER; absolute legacy paths still work."""
    return path if os.path.isabs(path) else os.path.join(UPLOAD_FOLDER, path)


def _save_upload(file, app_id, doc_type: str) -> str:
    """Save uploaded file; return path RELATIVE to UPLOAD_FOLDER."""
    ext      = file.filename.rsplit('.', 1)[-1].lower()
    fname    = secure_filename(f'{app_id}_{doc_type}.{ext}')
    rel_dir  = str(app_id)
    folder   = os.path.join(UPLOAD_FOLDER, rel_dir)
    os.makedirs(folder, exist_ok=True)
    file.save(os.path.join(folder, fname))
    return os.path.join(rel_dir, fname)


def _remove_file_quietly(path: str):
    try:
        abs_path = os.path.abspath(_resolve_path(path))
        # Only ever delete inside the uploads folder
        if abs_path.startswith(os.path.abspath(UPLOAD_FOLDER) + os.sep) and os.path.isfile(abs_path):
            os.remove(abs_path)
    except OSError:
        pass


_AADHAAR_RE = re.compile(r'\b(\d{4})[\s-]?(\d{4})[\s-]?(\d{4})\b')
_PAN_RE     = re.compile(r'\b([A-Z]{2})[A-Z]{3}(\d{2})\d{2}([A-Z])\b')


def _mask_sensitive(text_value: str) -> str:
    """Mask Aadhaar (keep last 4) and PAN (keep first 2 and last char) for storage."""
    if not text_value:
        return text_value
    masked = _AADHAAR_RE.sub(lambda m: f'XXXX XXXX {m.group(3)}', text_value)
    masked = _PAN_RE.sub(lambda m: f'{m.group(1)}XXX{m.group(2)}XX{m.group(3)}', masked)
    return masked


def _ensure_risk_level(la) -> bool:
    """
    Guarantee la.risk_level is always set (Low / Medium / High).
    Uses the stored probability, else a fresh ML prediction from the form data,
    else 'High' (the conservative default, same as the Results page). Returns True if changed.
    """
    if la.risk_level in ('Low', 'Medium', 'High'):
        return False
    level = None
    try:
        prob = la.approval_probability
        if prob is None and la.applicant is not None:
            pr = predict(la.applicant.to_dict()) or {}
            prob = pr.get('probability')
        if prob is not None:
            level = get_risk_level(prob, la.verification_status or 'Failed',
                                   la.prediction or 'Manual Review Pending')['level']
    except Exception:
        level = None
    la.risk_level = level if level in ('Low', 'Medium', 'High') else 'High'
    return True


def _backfill_risk_levels() -> None:
    """Fill in risk for every application that has none (runs at startup)."""
    try:
        changed = False
        for la in LoanApplication.query.filter(
                (LoanApplication.risk_level.is_(None)) | (LoanApplication.risk_level == '')).all():
            changed = _ensure_risk_level(la) or changed
        if changed:
            db.session.commit()
    except Exception as exc:
        db.session.rollback()
        print(f"[WARN] Risk backfill notice: {exc}")


with app.app_context():
    _backfill_risk_levels()      # must come AFTER the function definitions above


def _set_manual_review(loan_app, reason: str, risk_level: str = 'High'):
    loan_app.prediction = 'Manual Review Pending'
    loan_app.manual_review_status = 'Pending'
    loan_app.is_locked = False
    loan_app.risk_level = risk_level if risk_level in ('Low', 'Medium', 'High') else 'High'
    loan_app.decision_reason = f"Manual Review Pending – {reason}"


def _set_unsuccessful(loan_app, status_label: str, reason: str, risk_level: str = 'High'):
    """Mark an unsuccessful application as unlocked and editable with an explicit actionable status."""
    loan_app.prediction = status_label
    loan_app.manual_review_status = 'Pending'
    loan_app.is_locked = False
    loan_app.risk_level = risk_level if risk_level in ('Low', 'Medium', 'High') else 'High'
    loan_app.decision_reason = f"{status_label} – {reason}"


def _set_auto_approved(loan_app, reason: str, risk_level: str = 'Low'):
    loan_app.prediction = 'Approved'
    loan_app.manual_review_status = 'Not Required'
    loan_app.is_locked = True
    loan_app.reviewed_at = _utcnow()
    loan_app.risk_level = risk_level if risk_level in ('Low', 'Medium', 'High') else 'Low'
    loan_app.decision_reason = f"Approved – {reason}"


def _run_pipeline(app_id: int):
    """
    Background thread: OCR -> verify -> predict -> decide (auto-approve or action required) -> SHAP.
    Populates _processing_status[app_id] throughout. Never touches a locked
    application.
    """
    def _update(status, message, progress):
        _processing_status[app_id] = {
            'status':   status,
            'message':  message,
            'progress': progress,
        }

    with app.app_context():
        try:
            _update('running', 'Loading application data...', 5)

            loan_app  = db.session.get(LoanApplication, app_id)
            if loan_app is None:
                _update('error', 'Application not found.', 0)
                return

            # ── Lock guard: a finalized decision must never be recomputed ──
            if _is_locked(loan_app):
                _update('done', 'Application is locked; decision unchanged.', 100)
                return

            applicant = loan_app.applicant
            documents = Document.query.filter_by(application_id=app_id).all()
            appl_dict = applicant.to_dict()

            # ── OCR (each document isolated so one failure cannot kill the run) ──
            _update('running', 'Performing OCR on documents...', 20)
            doc_results    = []
            uploaded_types = []
            ocr_status_map = {}

            for doc in documents:
                uploaded_types.append(doc.doc_type)
                try:
                    ocr_result = extract_text(_resolve_path(doc.file_path))
                    raw_text   = ocr_result.get('text', '') or ''
                    ocr_status = ocr_result.get('status', 'failed')
                except Exception as exc:
                    import traceback; traceback.print_exc()
                    print(f"[ERROR] OCR failed for {doc.doc_type}: {exc}")
                    raw_text, ocr_status = '', 'failed'

                ocr_status_map[doc.doc_type] = ocr_status
                # Verification uses the raw text; only the masked copy is stored.
                doc.ocr_text   = _mask_sensitive(raw_text) if MASK_OCR_TEXT else raw_text
                doc.ocr_status = ocr_status
                db.session.commit()

                try:
                    fields     = extract_fields(raw_text, doc.doc_type)
                    ver_result = verify_document(doc.doc_type, fields, appl_dict, ocr_status)
                except Exception as exc:
                    import traceback; traceback.print_exc()
                    print(f"[ERROR] Verification failed for {doc.doc_type}: {exc}")
                    ver_result = verify_document(doc.doc_type, {}, appl_dict, 'failed')
                doc_results.append(ver_result)

            # ── Verification ──────────────────────────────────────────
            _update('running', 'Verifying documents...', 50)
            verification = aggregate_verification(doc_results, uploaded_types)
            ver_status = verification.get('overall_status', 'Failed')  # 'Passed' or 'Failed'
            doc_status_map = {dr.get('doc_type'): dr.get('status') for dr in doc_results}

            all_mandatory_uploaded = all(dt in uploaded_types for dt in REQUIRED_DOCS)
            all_docs_verified = all(doc_status_map.get(dt) == 'passed' for dt in REQUIRED_DOCS)
            all_ocr_succeeded = all(
                ocr_status_map.get(dt) not in ('failed', 'no_tesseract', 'unreadable', 'corrupted', 'pending', None)
                for dt in REQUIRED_DOCS
            )
            no_doc_issues = (
                ver_status == 'Passed'
                and all_mandatory_uploaded
                and all_docs_verified
                and all_ocr_succeeded
                and not verification.get('missing_docs')
                and not verification.get('mismatched_fields')
                and not verification.get('ocr_uncertainties')
            )

            # ── ML Prediction & Decision Logic ────────────────────────
            _update('running', 'Evaluating application...', 70)
            try:
                pred_result = predict(appl_dict) or {}
            except Exception as exc:
                import traceback; traceback.print_exc()
                pred_result = {'available': False, 'probability': None, 'error_reason': str(exc)}

            loan_prob = pred_result.get('probability')
            ml_ok = bool(pred_result.get('available', loan_prob is not None)) and (loan_prob is not None)

            loan_app.verification_status  = ver_status
            loan_app.verification_details = json.dumps(verification, default=_json_default)
            loan_app.approval_probability = loan_prob if ml_ok else None

            if not no_doc_issues:
                summary_text = verification.get('summary', 'Inconsistencies or missing documents detected.')
                status_cat = verification.get('status_category')
                if status_cat == 'mismatch' or verification.get('mismatched_fields'):
                    # Check if mismatch was purely due to OCR extraction failure text
                    mismatches = verification.get('mismatched_fields') or []
                    is_pure_ocr_fail = (
                        not verification.get('missing_docs')
                        and (not all_ocr_succeeded or (mismatches and all('ocr' in m.lower() for m in mismatches)))
                    )
                    if is_pure_ocr_fail:
                        _set_unsuccessful(loan_app, 'Action Required', summary_text, risk_level='High')
                    else:
                        _set_unsuccessful(loan_app, 'Verification Failed', summary_text, risk_level='High')
                else:
                    # Missing documents or OCR failure -> Action Required
                    _set_unsuccessful(loan_app, 'Action Required', summary_text, risk_level='High')
            elif not ml_ok:
                # ML prediction unavailable or errored -> Action Required
                why = pred_result.get('error_reason') or 'ML prediction unavailable.'
                _set_unsuccessful(
                    loan_app,
                    'Action Required',
                    f"Documents verified, but ML approval prediction is unavailable ({why}). Please update incomplete financial details and re-submit.",
                    risk_level='High',
                )
            else:
                rules_eval = evaluate_lending_rules(appl_dict, loan_prob)
                if rules_eval['eligible']:
                    # All 6 mandatory docs passed, OCR succeeded, details matched, ML predicted, eligibility satisfied
                    risk = get_risk_level(loan_prob, 'Passed', 'Approved')
                    _set_auto_approved(
                        loan_app,
                        (
                            f"All 6 mandatory documents verified, OCR succeeded, applicant details matched, "
                            f"and {rules_eval['reason']} Final decision permanently locked."
                        ),
                        risk_level=risk['level'],
                    )
                else:
                    risk = get_risk_level(loan_prob, 'Passed', 'Not Approved')
                    _set_unsuccessful(
                        loan_app,
                        'Not Approved',
                        f"Documents verified, but underwriting eligibility criteria not satisfied ({rules_eval['reason']}). Update loan terms or details and re-submit.",
                        risk_level=risk['level'],
                    )

            db.session.commit()

            # ── SHAP (non-critical: a failure must not discard the decision) ──
            _update('running', 'Computing SHAP explanations...', 85)
            try:
                loan_app.shap_values_json = json.dumps(explain(appl_dict), default=_json_default)
                db.session.commit()
            except Exception as exc:
                import traceback; traceback.print_exc()
                db.session.rollback()
                print(f"[ERROR] SHAP explanation failed for application {app_id}: {exc}")

            _update('done', 'Processing complete.', 100)

        except Exception as exc:
            import traceback; traceback.print_exc()
            db.session.rollback()
            # Never leave an application half-processed: send it to a human.
            try:
                la = db.session.get(LoanApplication, app_id)
                if la is not None and not _is_locked(la):
                    _set_manual_review(la, f"Automated processing error ({exc}). Please review manually.")
                    db.session.commit()
            except Exception:
                db.session.rollback()
            _processing_status[app_id] = {
                'status':   'error',
                'message':  str(exc),
                'progress': 0,
            }


# ── Reviewer authentication (enabled only when REVIEWER_PASSWORD is set) ──
# The WHOLE site sits behind the login page: opening the website shows the login page
# first. The sign-in lasts until the browser is closed, the user logs out, or they are
# idle for REVIEWER_SESSION_SECONDS.
_OPEN_ENDPOINTS = {'login', 'static', 'health', 'healthz'}          # reachable without signing in


@app.route('/health')
@app.route('/healthz')
def healthz():
    """Health check endpoint for cloud platforms (Render, HF Spaces, Docker)."""
    return jsonify({'status': 'ok'}), 200
_MAX_LOGIN_ATTEMPTS = 5
_LOCKOUT_SECONDS = 60
_failed_logins: dict = {}      # client ip -> (failed_count, locked_until_timestamp)


def _reviewer_active() -> bool:
    """True if login is disabled, or the reviewer signed in recently."""
    if not REVIEWER_PASSWORD:
        return True
    ts = session.get('reviewer_at')
    if ts and (REVIEWER_SESSION_SECONDS == 0 or (time.time() - ts) < REVIEWER_SESSION_SECONDS):
        return True
    if ts:
        print(f"[AUTH] Signed out after {int(time.time() - ts)}s idle (limit {REVIEWER_SESSION_SECONDS}s).")
    session.pop('reviewer_at', None)
    return False


def _clean_next(value: str) -> str:
    """Only allow redirects to paths inside this site (blocks open redirects)."""
    if value and value.startswith('/') and not value.startswith('//'):
        return value
    return url_for('history')


def _login_return_path() -> str:
    """Where to send the reviewer after signing in."""
    if request.method == 'GET':
        return request.full_path.rstrip('?')
    ref_path = urlparse(request.referrer or '').path      # e.g. the Results page they clicked from
    return _clean_next(ref_path)


def reviewer_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not _reviewer_active():
            return redirect(url_for('login', next=_login_return_path()))
        if REVIEWER_PASSWORD:
            session['reviewer_at'] = time.time()          # sliding idle timeout
        return view(*args, **kwargs)
    return wrapped


@app.before_request
def _require_login():
    """Site-wide gate: nothing except the login page is reachable without signing in."""
    if not REVIEWER_PASSWORD or request.endpoint in _OPEN_ENDPOINTS:
        return None
    if _reviewer_active():
        session['reviewer_at'] = time.time()              # sliding idle timeout
        return None
    print(f"[AUTH] Not signed in -> login page (requested {request.path}).")
    if request.path.startswith('/api/'):                  # AJAX polling gets JSON, not a redirect
        return jsonify({'status': 'error', 'message': 'Login required.', 'progress': 0}), 401
    return redirect(url_for('login', next=_login_return_path()))


@app.context_processor
def _inject_reviewer_state():
    return {'reviewer_logged_in': bool(REVIEWER_PASSWORD) and _reviewer_active()}


@app.route('/login', methods=['GET', 'POST'])
def login():
    if not REVIEWER_PASSWORD:                              # login feature switched off
        return redirect(url_for('index'))

    nxt = _clean_next(request.values.get('next', ''))
    ip = request.remote_addr or 'local'
    now = time.time()
    count, locked_until = _failed_logins.get(ip, (0, 0))
    error = None

    if request.method == 'POST':
        if locked_until > now:
            error = f'Too many attempts. Please wait {int(locked_until - now) + 1} seconds and try again.'
        else:
            supplied = request.form.get('password', '')
            if hmac.compare_digest(supplied.encode(), REVIEWER_PASSWORD.encode()):
                _failed_logins.pop(ip, None)
                session['reviewer_at'] = now
                return redirect(url_for('index'))
            count += 1
            if count >= _MAX_LOGIN_ATTEMPTS:
                _failed_logins[ip] = (0, now + _LOCKOUT_SECONDS)
                error = f'Too many incorrect attempts. Locked for {_LOCKOUT_SECONDS} seconds.'
            else:
                _failed_logins[ip] = (count, 0)
                left = _MAX_LOGIN_ATTEMPTS - count
                error = f'Incorrect password. {left} attempt{"s" if left != 1 else ""} left.'

    return render_template('login.html', next=nxt, error=error,
                           idle_minutes=REVIEWER_SESSION_SECONDS // 60)


@app.route('/logout')
def logout():
    session.pop('reviewer_at', None)
    flash('You have been signed out successfully.', 'success')
    return redirect(url_for('login'))


# ── Input validation ──────────────────────────────────────────────────
def _parse_dob(value: str):
    for fmt in ('%Y-%m-%d', '%d/%m/%Y', '%d-%m-%Y'):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            continue
    return None


def _validate_applicant_form(f):
    """Return (clean_values, errors). Nothing is silently coerced to 0."""
    errors, v = [], {}

    def number(key, label, cast, lo=None, hi=None, required=True):
        raw = (f.get(key) or '').strip().replace(',', '')
        if raw == '':
            if required:
                errors.append(f'{label} is required.')
            v[key] = cast(0)
            return
        try:
            val = cast(float(raw)) if cast is int else float(raw)
        except ValueError:
            errors.append(f'{label} must be a number.')
            v[key] = cast(0)
            return
        if lo is not None and val < lo:
            errors.append(f'{label} must be at least {lo:g}.')
        if hi is not None and val > hi:
            errors.append(f'{label} must be at most {hi:g}.')
        v[key] = val

    v['full_name'] = (f.get('full_name') or '').strip()
    if len(v['full_name']) < 2:
        errors.append('Full name is required.')

    dob_raw = (f.get('dob') or '').strip()
    dob = _parse_dob(dob_raw) if dob_raw else None
    if dob is None:
        errors.append('A valid date of birth is required.')
    else:
        today = datetime.now().date()
        age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
        if age < 18:
            errors.append('Applicant must be at least 18 years old.')
        elif age > 100:
            errors.append('Date of birth is not valid.')
    v['dob'] = dob_raw

    # Dependents may arrive as "3+"
    dep_raw = (f.get('dependents') or '0').strip().rstrip('+') or '0'
    if dep_raw.isdigit() and int(dep_raw) <= 20:
        v['dependents'] = int(dep_raw)
    else:
        errors.append('Dependents must be a whole number between 0 and 20.')
        v['dependents'] = 0

    number('monthly_income',     'Monthly income',     float, lo=1)
    number('coapplicant_income', 'Co-applicant income', float, lo=0, required=False)
    number('credit_score',       'Credit score',       int,   lo=300, hi=900)
    number('existing_loans',     'Number of existing loans', int, lo=0, hi=50)   # "0" is valid
    number('loan_amount',        'Loan amount',        float, lo=1)
    number('loan_tenure',        'Loan tenure (months)', int, lo=1, hi=480)

    def optional_number(key, label, lo=None, hi=None):
        raw = (f.get(key) or '').strip().replace(',', '')
        if raw == '':
            v[key] = None
            return
        try:
            val = float(raw)
        except ValueError:
            errors.append(f'{label} must be a number.')
            v[key] = None
            return
        if lo is not None and val < lo:
            errors.append(f'{label} must be at least {lo:g}.')
        if hi is not None and val > hi:
            errors.append(f'{label} must be at most {hi:g}.')
        v[key] = val

    optional_number('existing_monthly_emi', 'Existing monthly EMIs', lo=0)

    # Mandatory text / dropdown fields (marked with a red * on the form)
    required_fields = [
        ('gender',          'Gender'),
        ('married',         'Marital status'),
        ('education',       'Education'),
        ('property_area',   'Property area'),
        ('employer_name',   'Employer / company name'),
        ('address',         'Current address'),
        ('loan_purpose',    'Loan purpose'),
    ]
    for key, label in required_fields:
        val = (f.get(key) or '').strip()
        if not val or val.lower().startswith('select'):   # blank or placeholder option
            errors.append(f'{label} is required.')

    email = (f.get('email') or '').strip()
    if not email:
        errors.append('Email address is required.')
    elif not re.fullmatch(r'[^@\s]+@[^@\s]+\.[^@\s]+', email):
        errors.append('Email address is not valid.')

    phone = (f.get('phone') or '').strip()
    if not phone:
        errors.append('Phone number is required.')
    elif not re.fullmatch(r'[+\d][\d\s-]{6,14}', phone):
        errors.append('Phone number is not valid.')
    return v, errors


# ── Routes ────────────────────────────────────────────────────────────

@app.route('/')
def index():
    recent = (LoanApplication.query
              .join(Applicant)
              .order_by(LoanApplication.created_at.desc())
              .limit(5).all())
    return render_template('index.html', recent=recent)


@app.route('/apply', methods=['GET', 'POST'])
def apply():
    if request.method == 'GET':
        return render_template('apply.html')

    f = request.form
    values, errors = _validate_applicant_form(f)
    if errors:
        for msg in errors:
            flash(msg, 'danger')
        return render_template('apply.html', form=f), 400

    applicant = Applicant(
        full_name       = values['full_name'],
        dob             = values['dob'],
        gender          = f.get('gender', ''),
        phone           = f.get('phone', '').strip(),
        email           = f.get('email', '').strip(),
        address         = f.get('address', ''),
        married         = f.get('married', 'No'),
        dependents      = values['dependents'],
        employment_type = f.get('employment_type', ''),
        employer_name   = f.get('employer_name', ''),
        education       = f.get('education', ''),
        property_area   = f.get('property_area', ''),
        monthly_income       = values['monthly_income'],
        coapplicant_income   = values['coapplicant_income'],
        credit_score         = values['credit_score'],
        existing_loans       = values['existing_loans'],
        existing_monthly_emi = values['existing_monthly_emi'],
        loan_amount          = values['loan_amount'],
        loan_tenure          = values['loan_tenure'],
        loan_purpose         = f.get('loan_purpose', ''),
    )
    db.session.add(applicant)
    db.session.flush()

    loan_app = LoanApplication(applicant_id=applicant.id)
    db.session.add(loan_app)
    db.session.flush()
    _ensure_risk_level(loan_app)          # risk is visible from the first moment
    db.session.commit()

    return redirect(url_for('upload_docs', app_id=loan_app.id))


@app.route('/edit/<int:app_id>', methods=['GET', 'POST'])
def edit_application(app_id):
    """Allow editing an unlocked/unsuccessful application so issues can be corrected."""
    loan_app  = _get_or_404(LoanApplication, app_id)
    applicant = loan_app.applicant

    if _is_locked(loan_app):
        flash(LOCKED_MESSAGE, 'warning')
        return redirect(url_for('results', app_id=app_id))

    if request.method == 'GET':
        prefill = {
            k: ('' if v is None else str(int(v) if isinstance(v, float) and v.is_integer() and k in ('dependents', 'credit_score', 'existing_loans', 'loan_tenure') else v))
            for k, v in applicant.to_dict().items()
        }
        return render_template('apply.html', form=prefill, editing=True, app_id=app_id)

    f = request.form
    values, errors = _validate_applicant_form(f)
    if errors:
        for msg in errors:
            flash(msg, 'danger')
        return render_template('apply.html', form=f, editing=True, app_id=app_id), 400

    applicant.full_name            = values['full_name']
    applicant.dob                  = values['dob']
    applicant.gender               = f.get('gender', '')
    applicant.phone                = f.get('phone', '').strip()
    applicant.email                = f.get('email', '').strip()
    applicant.address              = f.get('address', '')
    applicant.married              = f.get('married', 'No')
    applicant.dependents           = values['dependents']
    applicant.employment_type      = f.get('employment_type', '')
    applicant.employer_name        = f.get('employer_name', '')
    applicant.education            = f.get('education', '')
    applicant.property_area        = f.get('property_area', '')
    applicant.monthly_income       = values['monthly_income']
    applicant.coapplicant_income   = values['coapplicant_income']
    applicant.credit_score         = values['credit_score']
    applicant.existing_loans       = values['existing_loans']
    applicant.existing_monthly_emi = values['existing_monthly_emi']
    applicant.loan_amount          = values['loan_amount']
    applicant.loan_tenure          = values['loan_tenure']
    applicant.loan_purpose         = f.get('loan_purpose', '')

    # Clear prior evaluation so processing re-evaluates against corrected details
    loan_app.prediction           = None
    loan_app.decision_reason      = None
    loan_app.approval_probability = None
    loan_app.verification_status  = None
    loan_app.verification_details = None
    loan_app.shap_values_json     = None
    _processing_status.pop(app_id, None)
    db.session.commit()

    existing_count = Document.query.filter_by(application_id=app_id).count()
    flash('Applicant details updated. Submit documents or re-run verification.', 'success')
    return redirect(url_for('upload_docs', app_id=app_id))


@app.route('/upload/<int:app_id>', methods=['GET', 'POST'])
def upload_docs(app_id):
    loan_app  = _get_or_404(LoanApplication, app_id)
    applicant = loan_app.applicant

    if _is_locked(loan_app):
        flash(LOCKED_MESSAGE, 'warning')
        return redirect(url_for('results', app_id=app_id))

    if request.method == 'GET':
        existing = Document.query.filter_by(application_id=app_id).all()
        uploaded = {d.doc_type for d in existing}
        return render_template('upload.html',
                               loan_app=loan_app,
                               applicant=applicant,
                               uploaded=uploaded)

    # ── POST: save documents ──────────────────────────────────────────
    doc_types = [
        'aadhaar', 'pan', 'salary_slip', 'bank_statement',
        'employment_certificate', 'address_proof'
    ]

    # Validate everything first so a bad file never causes partial replacement
    to_save = []
    for dt in doc_types:
        file = request.files.get(dt)
        if file and file.filename:
            label = dt.replace('_', ' ').title()
            if not _allowed(file.filename):
                flash(f'Invalid file format for {label}. Allowed: '
                      f'{", ".join(sorted(e.upper() for e in ALLOWED_EXTENSIONS))}.', 'danger')
                return redirect(url_for('upload_docs', app_id=app_id))
            if not _content_matches_extension(file):
                flash(f'{label}: file content does not match its extension.', 'danger')
                return redirect(url_for('upload_docs', app_id=app_id))
            to_save.append((dt, file))

    if not to_save:
        existing_docs = Document.query.filter_by(application_id=app_id).all()
        if existing_docs:
            for d in existing_docs:
                d.ocr_status = 'pending'
            _processing_status.pop(app_id, None)
            db.session.commit()
            return redirect(url_for('process', app_id=app_id))
        flash('Please select at least one document to upload.', 'warning')
        return redirect(url_for('upload_docs', app_id=app_id))

    for dt, file in to_save:
        old = Document.query.filter_by(application_id=app_id, doc_type=dt).first()
        new_path = _save_upload(file, app_id, dt)       # save new file first
        if old is not None:
            if old.file_path != new_path:
                _remove_file_quietly(old.file_path)     # no orphan with old extension
            db.session.delete(old)
            db.session.flush()
        db.session.add(Document(
            application_id=app_id, doc_type=dt,
            file_path=new_path, ocr_status='pending',
        ))

    db.session.commit()
    return redirect(url_for('process', app_id=app_id))


@app.route('/process/<int:app_id>')
def process(app_id):
    """Launch background pipeline and show progress page."""
    loan_app  = _get_or_404(LoanApplication, app_id)

    if _is_locked(loan_app):
        flash(LOCKED_MESSAGE, 'warning')
        return redirect(url_for('results', app_id=app_id))

    with _pipeline_lock:                      # prevents two threads for one application
        cur_status = _processing_status.get(app_id, {}).get('status')
        pending_docs = Document.query.filter_by(
            application_id=app_id, ocr_status='pending').count()

        if cur_status != 'running':
            if loan_app.prediction and cur_status != 'error' and pending_docs == 0:
                # Already processed and nothing new uploaded: don't redo OCR
                return redirect(url_for('results', app_id=app_id))
            _processing_status[app_id] = {
                'status': 'running', 'message': 'Starting automated verification...', 'progress': 5
            }
            t = threading.Thread(target=_run_pipeline, args=(app_id,), daemon=True)
            t.start()

    return render_template('processing.html', app_id=app_id,
                           applicant=loan_app.applicant)


@app.route('/api/status/<int:app_id>')
def api_status(app_id):
    """AJAX endpoint polled by the processing page."""
    info = _processing_status.get(app_id)
    if not info:
        loan_app = db.session.get(LoanApplication, app_id)
        if loan_app and loan_app.prediction:
            return jsonify({'status': 'done', 'message': 'Processing complete.', 'progress': 100})
        return jsonify({'status': 'unknown', 'message': 'No job found.', 'progress': 0})
    return jsonify(info)


@app.route('/results/<int:app_id>')
def results(app_id):
    loan_app  = _get_or_404(LoanApplication, app_id)
    applicant = loan_app.applicant
    documents = Document.query.filter_by(application_id=app_id).all()

    verification = {}
    if loan_app.verification_details:
        try:
            verification = json.loads(loan_app.verification_details)
        except Exception:
            pass

    shap_data = []
    if loan_app.shap_values_json:
        try:
            shap_raw = json.loads(loan_app.shap_values_json)
            shap_data = shap_raw if isinstance(shap_raw, list) else []
        except Exception:
            pass

    appl_dict = applicant.to_dict() if applicant else {}
    financial_metrics = repayment_metrics(
        monthly_income=appl_dict.get('monthly_income'),
        coapplicant_income=appl_dict.get('coapplicant_income'),
        loan_amount=appl_dict.get('loan_amount'),
        tenure_months=appl_dict.get('loan_tenure'),
        existing_loans=appl_dict.get('existing_loans'),
        existing_monthly_emi=appl_dict.get('existing_monthly_emi'),
    ) if applicant else {}

    # Ensure stale cached probabilities are never shown when financial inputs are incomplete.
    unavailable_reason = None
    display_prob = loan_app.approval_probability
    if applicant and not financial_metrics.get('available_for_ml'):
        display_prob = None
        unavailable_reason = (
            '; '.join(financial_metrics.get('missing_reasons') or [])
            or 'Incomplete financial details for ML prediction.'
        )
    elif display_prob is None and applicant:
        try:
            pred_res = predict(appl_dict)
            if pred_res.get('available') and pred_res.get('probability') is not None:
                display_prob = pred_res['probability']
                loan_app.approval_probability = display_prob
                db.session.commit()
            else:
                unavailable_reason = pred_res.get('error_reason') or 'Model could not generate prediction for this applicant.'
        except Exception as e:
            db.session.rollback()
            unavailable_reason = str(e)
    elif display_prob is None:
        unavailable_reason = 'Applicant profile or ML prediction artifacts could not be retrieved.'

    likelihood_info = format_approval_likelihood(
        approval_probability=display_prob,
        verification_status=loan_app.verification_status,
        unavailable_reason=unavailable_reason,
        applicant_data=appl_dict if applicant else None,
    )

    # Underwriting eligibility summary (consistent with rules engine)
    rules_eval = {}
    if applicant:
        try:
            rules_eval = evaluate_lending_rules(appl_dict, display_prob)
        except Exception:
            rules_eval = {}
    if display_prob is None:
        underwriting_eligibility = 'Pending Review'
    elif rules_eval.get('eligible'):
        underwriting_eligibility = 'Satisfied'
    else:
        underwriting_eligibility = 'Not Satisfied'

    auto_approved = (
        loan_app.prediction == 'Approved'
        and loan_app.manual_review_status == 'Not Required'
    )

    # One-time backfill of decision_reason for legacy rows only.
    if not getattr(loan_app, 'decision_reason', None) and loan_app.prediction:
        if loan_app.prediction == 'Manual Review Pending':
            summary_desc = (verification.get('summary') if verification else None) \
                or 'Inconsistencies or missing documents detected.'
            loan_app.decision_reason = f"Manual Review Pending – {summary_desc}"
        elif loan_app.prediction in ('Action Required', 'Verification Failed', 'Not Approved'):
            summary_desc = (verification.get('summary') if verification else None) \
                or 'Action required to resolve document or eligibility issues.'
            loan_app.decision_reason = f"{loan_app.prediction} – {summary_desc}"
        elif loan_app.prediction == 'Approved':
            if loan_app.manual_review_status == 'Not Required':
                loan_app.decision_reason = ("Approved – All mandatory documents verified and underwriting eligibility criteria satisfied.")
            else:
                loan_app.decision_reason = ("Approved – All mandatory documents verified and approved by reviewer.")
        elif loan_app.prediction == 'Rejected':
            note = f' Officer notes: {loan_app.reviewer_comments}' if loan_app.reviewer_comments else ''
            loan_app.decision_reason = f"Manual Review Final Decision (Rejected) – Confirmed by reviewer.{note}"
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()

    return render_template('results.html',
                           loan_app=loan_app,
                           applicant=applicant,
                           documents=documents,
                           verification=verification,
                           shap_data=shap_data,
                           top_factors=shap_data[:5],
                           financial_metrics=financial_metrics,
                           likelihood_info=likelihood_info,
                           underwriting_eligibility=underwriting_eligibility,
                           rules_eval=rules_eval,
                           auto_approved=auto_approved,
                           is_locked=_is_locked(loan_app),
                           manual_review_required=not auto_approved,
                           pdf_available=REPORTLAB_AVAILABLE)


@app.route('/manual_review/<int:app_id>', methods=['POST'])
@reviewer_required
def manual_review(app_id):
    """
    Reviewer decision: Approve or Reject with comments.
    Permanent locking is enforced atomically: the UPDATE only succeeds while
    is_locked is still false, so concurrent or repeated submissions cannot
    overwrite a finalized decision.
    """
    loan_app = _get_or_404(LoanApplication, app_id)

    if _is_locked(loan_app):
        flash(LOCKED_MESSAGE, 'warning')
        return redirect(url_for('results', app_id=app_id))

    action   = request.form.get('action', '').strip().lower()
    comments = request.form.get('comments', '').strip()

    if action not in ('approve', 'reject'):
        flash('Invalid action requested for manual review.', 'danger')
        return redirect(url_for('results', app_id=app_id))

    decision = 'Approved' if action == 'approve' else 'Rejected'

    if decision == 'Rejected':
        risk_level = 'High'
    else:
        try:
            risk_level = get_risk_level(
                loan_app.approval_probability, loan_app.verification_status, 'Approved')['level']
        except Exception:
            risk_level = 'Medium'

    notes  = f" (Officer notes: {comments})" if comments else ""
    reason = (f"Manual Review Final Decision ({decision}) – Confirmed and permanently "
              f"locked by authorised reviewer.{notes}")

    try:
        # is_locked may be NULL on older rows, so treat NULL the same as False
        updated = (LoanApplication.query
               .filter(LoanApplication.id == app_id,
                       or_(LoanApplication.is_locked.is_(None),
                           LoanApplication.is_locked == False))   # noqa: E712
               .update({
                   'prediction':           decision,
                   'reviewer_decision':    decision,
                   'manual_review_status': 'Completed',
                   'reviewer_comments':    comments,
                   'reviewed_at':          _utcnow(),
                   'is_locked':            True,
                   'risk_level':           risk_level,
                   'decision_reason':      reason,
               }, synchronize_session=False))
        db.session.commit()
    except Exception as exc:
        import traceback; traceback.print_exc()
        db.session.rollback()
        flash(f'Could not save the decision: {exc}', 'danger')
        return redirect(url_for('results', app_id=app_id))

    if updated == 0:
        flash(LOCKED_MESSAGE, 'warning')
    else:
        flash(f'Manual review confirmed and permanently saved. '
              f'Application #{app_id} is locked as "{decision}".', 'success')
    return redirect(url_for('results', app_id=app_id))


@app.route('/download/<int:app_id>')
def download_report(app_id):
    loan_app  = _get_or_404(LoanApplication, app_id)
    applicant = loan_app.applicant

    verification = {}
    if loan_app.verification_details:
        try:
            verification = json.loads(loan_app.verification_details)
        except Exception:
            pass

    shap_data = []
    if loan_app.shap_values_json:
        try:
            raw = json.loads(loan_app.shap_values_json)
            shap_data = raw if isinstance(raw, list) else []
        except Exception:
            pass

    filepath = generate_report(
        applicant.to_dict(),
        loan_app.to_dict(),
        verification,
        shap_data,
    )
    if not filepath:
        flash('PDF generation is unavailable. Please install reportlab.', 'danger')
        return redirect(url_for('results', app_id=app_id))

    return send_file(filepath, as_attachment=True,
                     download_name=f'loan_report_{app_id}.pdf',
                     mimetype='application/pdf')


@app.route('/history')
@reviewer_required
def history():
    page  = request.args.get('page', 1, type=int)
    apps  = (LoanApplication.query
             .join(Applicant)
             .order_by(LoanApplication.created_at.desc())
             .paginate(page=page, per_page=10, error_out=False))
    if any([_ensure_risk_level(la) for la in apps.items]):
        db.session.commit()
    return render_template('history.html', apps=apps)


@app.route('/delete/<int:app_id>', methods=['POST'])
@reviewer_required
def delete_application(app_id):
    loan_app = _get_or_404(LoanApplication, app_id)
    applicant = loan_app.applicant
    applicant_name = applicant.full_name if applicant else f'Applicant #{app_id}'

    try:
        # 1. Delete uploaded files in uploads/<app_id>/
        app_upload_folder = os.path.join(app.config['UPLOAD_FOLDER'], str(app_id))
        if os.path.exists(app_upload_folder):
            import shutil
            shutil.rmtree(app_upload_folder, ignore_errors=True)

        # 2. Delete generated reports in reports/
        reports_dir = getattr(_cfg, 'REPORTS_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reports'))
        if os.path.exists(reports_dir):
            for fname in os.listdir(reports_dir):
                if f'_{app_id}_' in fname or fname == f'loan_report_{app_id}.pdf':
                    try:
                        os.remove(os.path.join(reports_dir, fname))
                    except OSError:
                        pass

        # 3. Delete Document records
        Document.query.filter_by(application_id=app_id).delete()

        # 4. Delete LoanApplication record
        db.session.delete(loan_app)
        db.session.commit()

        # 5. Delete Applicant if they have no other applications
        if applicant:
            remaining = LoanApplication.query.filter_by(applicant_id=applicant.id).count()
            if remaining == 0:
                db.session.delete(applicant)
                db.session.commit()

        flash(f'Application #{app_id} ({applicant_name}) was successfully deleted.', 'success')
    except Exception as exc:
        db.session.rollback()
        flash(f'Error deleting application: {str(exc)}', 'danger')

    return redirect(url_for('history'))


# ── Error handlers ────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    return render_template('error.html', code=404,
                           message='Page not found.'), 404

@app.errorhandler(413)
def too_large(e):
    return render_template('error.html', code=413,
                           message='Upload too large. The combined size of all files must be under 16 MB.'), 413

@app.errorhandler(500)
def server_error(e):
    db.session.rollback()
    return render_template('error.html', code=500,
                           message='Internal server error.'), 500


if __name__ == '__main__':
    # Debug mode exposes an interactive debugger - enable only explicitly, locally.
    debug = os.environ.get('FLASK_DEBUG') == '1'
    port = int(os.environ.get('PORT', '5000'))
    host = os.environ.get('HOST') or ('0.0.0.0' if os.environ.get('PORT') else '127.0.0.1')
    app.run(debug=debug, host=host, port=port)
