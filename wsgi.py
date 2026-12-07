"""
wsgi.py – Production WSGI entrypoint for Gunicorn (Linux/Docker) and Waitress (Windows).

Start locally (Windows):
  waitress-serve --listen=0.0.0.0:5000 --threads=4 wsgi:app

Start in production (Linux/Docker):
  gunicorn --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:7860 wsgi:app
"""

from app import app

__all__ = ['app']
