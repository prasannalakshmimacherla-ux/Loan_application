"""
test_env.py - import this BEFORE `from app import ...` in any test.

Points the app at a throw-away SQLite DB and upload folder so tests never touch
the real instance/loan.db. If LOAN_DATABASE_URI is already set, it is respected.
"""
import atexit
import os
import shutil
import sys
import tempfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if 'LOAN_DATABASE_URI' not in os.environ:
    _tmp = tempfile.mkdtemp(prefix='loan_test_')
    os.environ['LOAN_DATABASE_URI'] = 'sqlite:///' + os.path.join(_tmp, 'test.db').replace('\\', '/')
    os.environ['LOAN_UPLOAD_FOLDER'] = os.path.join(_tmp, 'uploads')
    os.environ.setdefault('SECRET_KEY', 'test-secret-key')
    os.environ['REVIEWER_PASSWORD'] = ''      # login disabled in tests
    atexit.register(shutil.rmtree, _tmp, ignore_errors=True)
