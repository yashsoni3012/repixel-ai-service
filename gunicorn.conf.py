import os

# Single-worker gthread keeps memory minimal (~70-180 MB RSS) while allowing
# /health to answer immediately during active image processing.
port = os.environ.get("AI_SERVICE_PORT") or os.environ.get("PORT") or "8000"
bind = f"0.0.0.0:{port}"

workers = 1
worker_class = "gthread"
threads = int(os.environ.get("GUNICORN_THREADS", "2"))

# Exceeds AI_REQUEST_TIMEOUT (120s) with download/encode headroom.
timeout = int(os.environ.get("GUNICORN_TIMEOUT", "150"))
graceful_timeout = 20
keepalive = 5

max_requests = 0

accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info").lower()
capture_output = True
