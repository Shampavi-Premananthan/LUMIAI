# Low-Light Image Enhancement Studio

Full-stack low-light image enhancement app with a local FastAPI inference backend and a React/Vite frontend.

## What Runs Locally

- Zero-DCE dark and very-dark enhancement
- SwinLLIE quality enhancement
- DiffuNet enhancement
- Brightness classifier
- NIQE/BRISQUE metric helper weights

The only configured external model call is the optional server-side recommendation evaluator. Put those credentials in `.env.local`; do not commit them.

## Required Weights

The production weights are intentionally limited to:

- `pth/Epoch99.pth`
- `pth/best.pth`
- `pth/final.pth`
- `pth/model.pth`

These are tracked with Git LFS.

## Backend

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Backend URL: `http://localhost:7860`

## Frontend

```bash
cd low-light-image-enhancer/bright-image-studio-ui
npm install
cp .env.example .env.local
npm run dev
```

Frontend URL: `http://localhost:8080`

## External Evaluator

Set these in `low-light-image-enhancer/bright-image-studio-ui/.env.local`:

```bash
EVALUATOR_API_URL="https://your-provider.example/v1/chat/completions"
EVALUATOR_API_KEY="your_server_side_evaluator_key"
EVALUATOR_MODEL="your_evaluator_model"
RECOMMENDATION_PASSES="1"
```
