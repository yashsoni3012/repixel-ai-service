# RePixel Python AI Microservice

Dedicated Python image-processing service consumed by `repixel-server` over HMAC-authenticated HTTP (`X-AI-Timestamp`, `X-AI-Signature`).

## Endpoints
- `GET /health`
- `POST /api/ai/enhance`
- `POST /api/ai/upscale`
- `POST /api/ai/restore-photo`
- `POST /api/ai/restore-face`
- `POST /api/ai/remove-background`

## Run
```bash
python app.py
```
Listens on `PORT` (default `8000`). Reads `AI_SERVICE_SECRET` from `.env` or `../repixel-server/.env`.
