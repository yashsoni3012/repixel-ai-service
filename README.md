# RePixel Python AI Microservice

Dedicated Python image-processing service consumed by `repixel-server` over HMAC-authenticated HTTP (`X-AI-Timestamp`, `X-AI-Signature`).

## Endpoints
- `GET /health` — Service & Real-ESRGAN model health diagnostics
- `POST /api/ai/upscale` — Official **RealESRGAN_x2plus** (2x) and **RealESRGAN_x4plus** (4x)
- `POST /api/ai/color-enhance`
- `POST /api/ai/restore-photo`

## Model Setup
Download the official Real-ESRGAN weights once into `models/` (or `REPIXEL_MODEL_DIR`):
```bash
python download_models.py
```

Or manually:
- **2x (`RealESRGAN_x2plus.pth`):** https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth
- **4x (`RealESRGAN_x4plus.pth`):** https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth

## GPU (CUDA) Acceleration
To use an NVIDIA GPU instead of CPU fallback, install CUDA-enabled PyTorch matching your driver:
```bash
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

## Environment Variables
| Variable | Default | Description |
| :--- | :--- | :--- |
| `AI_SERVICE_SECRET` | *(required)* | Shared HMAC-SHA256 secret matching `repixel-server` |
| `AI_SERVICE_PORT` | `8000` | Listen port |
| `REPIXEL_MODEL_DIR` | `./models` | Directory containing `.pth` model weights |
| `REALESRGAN_X2_MODEL_PATH` | `<MODEL_DIR>/RealESRGAN_x2plus.pth` | Path to native 2x weights |
| `REALESRGAN_X4_MODEL_PATH` | `<MODEL_DIR>/RealESRGAN_x4plus.pth` | Path to native 4x weights |
| `REPIXEL_DEVICE` | `auto` | `auto`, `cuda`, or `cpu` |
| `REPIXEL_USE_HALF` | `auto` | `auto` (FP16 on CUDA), `true`, or `false` |
| `REPIXEL_TILE_SIZE` | `256` | Tile size for tiled inference (`0` disables tiling; halves automatically on CUDA OOM) |
| `REPIXEL_TILE_PAD` | `16` | Overlap context padding per tile side |
| `REPIXEL_MAX_INPUT_DIM` | `4096` | Maximum allowed input width or height (px) |
| `REPIXEL_MAX_OUTPUT_DIM` | `12000` | Maximum allowed output width or height (px) |
| `REPIXEL_PROCESSING_TIMEOUT_SEC` | `180` | Per-job processing timeout in seconds |
| `REPIXEL_TEMP_DIR` | `./tmp` | Temporary scratch directory |
| `REPIXEL_TEMP_MAX_AGE_SEC` | `1800` | Auto-expiry age for temp files (seconds) |
| `REPIXEL_PRELOAD_MODELS` | `false` | Eagerly load both models at startup |
| `REPIXEL_COLOR_MAX_INPUT_DIM` | `6000` | Max input width/height for Color Enhancement |
| `REPIXEL_COLOR_ANALYSIS_MAX_DIM` | `1024` | Analysis proxy max dimension for Color Enhancement |
| `REPIXEL_COLOR_TIMEOUT_SEC` | `60` | Color Enhancement timeout (seconds) |

## Run
```bash
python app.py
```
For production (Linux/Docker):
```bash
gunicorn -w 1 --threads 4 -b 0.0.0.0:8000 --timeout 240 app:app
```
