# ET FactLens

ET FactLens is an AI-assisted verification workspace for checking claims, summarizing news URLs, transcribing voice input, and scoring image relevance. It pairs a React/Vite frontend with a FastAPI backend that streams responses, retrieves live evidence, tracks references, and caches repeated verification work.

## Features

- Text claim verification with streamed verdicts and confidence metadata
- URL-based news summarization with extracted key event and timeline
- Cache-first corrective RAG flow for faster repeat checks
- Source references with stable `REF_001` style IDs
- Voice transcription through local or hosted Hugging Face speech models
- Image verification through a Hugging Face ViT endpoint with local CLIP fallback
- Light/dark React interface with separate state for Verify and Summarize modes
- Docker Compose and Render blueprint deployment support

## Architecture

```text
Frontend (React + Vite)
    |
    | HTTP/SSE
    v
Backend (FastAPI)
    |
    |-- Fact-check routes: verify claims and summarize news URLs
    |-- Voice routes: transcribe/classify uploaded audio
    |-- Image routes: score image/query relevance
    |-- Cache layer: Redis first, local fallback
    |-- RAG cache: cache-first evidence retrieval
    |-- External services: Groq, SerpAPI, News API, Hugging Face
```

## Tech Stack

- Frontend: React 19, Vite 7, Tailwind CSS 4, Framer Motion
- Backend: FastAPI, Uvicorn, Pydantic, Redis
- AI/ML: Groq chat completions, Hugging Face Transformers, Whisper, CLIP/ViT
- Retrieval: SerpAPI, article extraction, cache-backed corrective RAG
- Deployment: Docker, Docker Compose, Render blueprint

## Repository Layout

```text
.
|-- backend/
|   |-- app.py                    # FastAPI app and route registration
|   |-- routes/                   # Fact-check, voice, and image endpoints
|   |-- services/                 # Retrieval, cache, references, image, article helpers
|   |-- models/                   # LLM, embeddings, CLIP, Whisper wrappers
|   |-- ingestion/                # Data loading and indexing helpers
|   |-- training/                 # Whisper fine-tuning scripts
|   `-- evaluation/               # Evaluation and speech benchmark scripts
|-- frontend/
|   |-- src/                      # Active React application
|   |-- package.json              # Frontend scripts and dependencies
|   |-- Dockerfile
|   `-- nginx.conf
|-- src/                          # Older root-level frontend mirror
|-- docker-compose.yml            # Local multi-service container run
|-- render.yaml                   # Render blueprint
|-- DEPLOY_RENDER.md              # Render deployment guide
|-- CACHE_RAG_SYSTEM.md           # Cache/RAG design notes
|-- PERFORMANCE_OPTIMIZATIONS.md  # Verification performance notes
|-- TESTING_GUIDE.md              # Manual UI test guide
`-- IMPLEMENTATION_DETAILS.md     # Frontend state persistence details
```

The deployable frontend is under `frontend/`. The root-level `src/` folder appears to be an older mirror and is not used by `render.yaml` or `docker-compose.yml`.

## Prerequisites

- Python 3.11
- Node.js 20+
- Redis, optional for local development because the backend has an in-memory fallback
- Docker and Docker Compose, optional
- API keys for production-quality results

## Environment Variables

For local backend development, create a `.env` file at the repository root. `backend/app.py` loads this file automatically.

```env
# LLM
GROQ_API_KEY=
GROQ_MODEL=llama-3.1-8b-instant

# Search and news evidence
SERPAPI_KEY=
NEWS_API_KEY=

# Hugging Face image/speech support
HF_API_TOKEN=
HF_VIT_ENDPOINT=https://api-inference.huggingface.co/models/google/vit-base-patch16-224
SPEECH_ASR_MODEL=openai/whisper-tiny
SPEECH_ASR_TASK=transcribe
SPEECH_SAMPLE_RATE=16000
SPEECH_LANGUAGE=
SPEECH_CLASSIFIER_MODEL=

# Cache
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0
REDIS_TIMEOUT_SEC=0.15
REDIS_RETRY_AFTER_SEC=30
MAX_CACHE_SIZE_MB=100

# Backend access control
CORS_ORIGINS=http://localhost:5000

# Timeouts
RAG_SEARCH_TIMEOUT_SEC=2.5
ARTICLE_FETCH_TIMEOUT_SEC=4.0
```

For local frontend development, set the API URL in `frontend/.env.local` if the backend is not running at the default `http://localhost:8000/api`.

```env
VITE_API_BASE_URL=http://localhost:8000/api
```

If `GROQ_API_KEY` is missing, the backend falls back to mock text responses. If `SERPAPI_KEY` is missing, live evidence retrieval will return little or no corroborating news.

## Local Development

### Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Backend URLs:

- Health check: `http://localhost:8000/health`
- API docs: `http://localhost:8000/docs`
- Model status: `http://localhost:8000/check-models`

### Frontend

```powershell
cd frontend
npm ci
npm run dev
```

Frontend URL:

- App: `http://localhost:5000`

## Docker Compose

```powershell
docker compose up --build
```

Docker URLs:

- Frontend: `http://localhost:5000`
- Backend: `http://localhost:8001`
- Backend health: `http://localhost:8001/health`

The Compose setup builds the frontend with `VITE_API_BASE_URL=http://localhost:8001/api`.

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Backend health check |
| `GET` | `/check-models` | Dependency/model availability check |
| `POST` | `/api/fact-check` | Non-streaming claim verification or URL summarization |
| `POST` | `/api/fact-check-stream` | Server-sent events stream for verification/summarization |
| `POST` | `/api/voice-transcribe` | Upload audio and return transcript |
| `POST` | `/api/voice-classify` | Upload audio and return classifier labels, if configured |
| `POST` | `/api/image-verify` | Upload image and optional query for relevance scoring |
| `GET` | `/api/cache/stats` | Current cache usage statistics |
| `GET` | `/api/cache/status` | Detailed cache status and strategy |
| `POST` | `/api/cache/clear` | Clear cached verification data |

Example verification request:

```powershell
curl.exe -X POST http://localhost:8000/api/fact-check `
  -H "Content-Type: application/json" `
  -d '{"query":"NASA confirmed water ice on the Moon","mode":"verify","language":"en"}'
```

Example summarization request:

```powershell
curl.exe -X POST http://localhost:8000/api/fact-check `
  -H "Content-Type: application/json" `
  -d '{"query":"https://example.com/news/story","mode":"summarize","language":"en"}'
```

## Verification Flow

1. The user submits a claim in Verify mode.
2. The backend normalizes the claim and checks cached results.
3. On a cache miss, the backend searches recent web/news evidence through SerpAPI.
4. Evidence is assigned reference IDs and cached for future requests.
5. The LLM receives a compact evidence prompt and returns a verdict.
6. The response includes confidence, source metadata, references, cache stats, and timing details.

Summarize mode expects a news URL. The backend extracts article text, builds a compact summary source, and returns structured summary metadata.

## Build and Checks

Frontend production build:

```powershell
cd frontend
npm run build
```

Backend smoke check:

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/check-models
```

Manual UI state-switching checks are documented in [TESTING_GUIDE.md](TESTING_GUIDE.md).

## Deployment

### Render

This repository includes `render.yaml` for a three-service Render deployment:

- `et-factlens-backend`: FastAPI web service
- `et-factlens-frontend`: Vite static site
- `et-factlens-redis`: Render Key Value cache

Follow [DEPLOY_RENDER.md](DEPLOY_RENDER.md) for the full blueprint and manual setup flow. Store secrets in Render environment variables instead of committing `.env` files.

### Containers

The backend and frontend each include their own Dockerfile. Use `docker-compose.yml` for local full-stack runs, or build each service independently for custom infrastructure.

## Notes

- `backend/requirements.txt` is the dependency file used by Docker and Render for the backend service.
- Voice transcription defaults to `openai/whisper-tiny`, but can point to a local fine-tuned checkpoint such as `speech_models/finetuned-whisper-tiny`.
- `/api/voice-classify` returns unavailable until `SPEECH_CLASSIFIER_MODEL` is configured.
- Image verification tries the Hugging Face ViT inference endpoint first, then falls back to local CLIP if dependencies and model loading are available.
- Keep API keys out of git. Rotate any key that has ever been committed, shared, or pasted into public logs.

