import os

# Single-worker gthread prevents duplicate PyTorch/Real-ESRGAN model copies in RAM
# while keeping /health responsive during active inference.
port = os.environ.get("AI_SERVICE_PORT") or os.environ.get("PORT") or "8000"
bind = f"0.0.0.0:{port}"

workers = 1
worker_class = "gthread"
threads = int(os.environ.get("GUNICORN_THREADS", "2"))

# Match REPIXEL_PROCESSING_TIMEOUT_SEC (300s) + encoding/download headroom
# so Gunicorn never SIGKILLs a worker mid-inference (which causes HTTP 502).
timeout = int(os.environ.get("GUNICORN_TIMEOUT", "330"))
graceful_timeout = 30
keepalive = 5

# Do not recycle the single worker and force reloading 128 MB of model weights.
max_requests = 0

accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info").lower()
capture_output = True
