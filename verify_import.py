"""Smoke test: the app imports and the database tables can be created.
Uses the real database configured in config.py (safe: create_all only adds missing tables)."""
import os
import sys
import traceback

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

try:
    from app import app, db
    print('[OK] app imported')
    with app.app_context():
        db.create_all()
    print('[OK] DB tables created')
except Exception as e:
    traceback.print_exc()
    print(f'[ERROR] {e}')
    sys.exit(1)
