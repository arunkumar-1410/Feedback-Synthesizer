# User Feedback Synthesizer

An evidence-backed customer feedback synthesis platform built with **FastAPI**, **SQLite**, **Groq**, **Hindsight Cloud**, and **React + Vite + Recharts**.

## Key Guardrails & Architecture
- **Idempotent Ingestion:** Streaming CSV parser (`backend/app/adapters.py`) computes deterministic SHA-256 `feedback_id`s so re-uploading the same CSV never creates duplicate SQLite or Hindsight records.
- **PII Protection:** Raw `customer_id` values are pseudonymized with a salted SHA-256 hash (`cust_<hash>`) before persistence. API keys stay strictly in `backend/.env` and are redacted from logs/errors.
- **Strict AI Schema Validation:** Groq responses are parsed and validated against Pydantic `AnalysisResult` (`backend/app/llm_analyzer.py`) with confidence/uncertainty tracking and raw-text traceability.
- **Deterministic Analytics:** All KPIs, percentages, and equivalent-window trend deltas (`backend/app/analytics.py`) are computed deterministically from SQLite—never by the LLM—with explicit sample sizes (`n`), low-data warnings, and non-causal disclaimers.
- **Hindsight Cloud Memory:** Reuses the existing `feedback-synthesizer` bank (`backend/app/hindsight_service.py`), retains deduplicated feedback with `source`, `date`, `category`, and `feedback_id` metadata, deduplicates recall results, and always closes connections via `client.close()`.

## Setup & Run

### 1. Backend
```powershell
cd backend
# Ensure backend/.env contains HINDSIGHT_API_URL, HINDSIGHT_API_KEY, HINDSIGHT_BANK_ID, and GROQ_API_KEY
.\venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```

### 2. Frontend
Requires Node.js 18+:
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### 3. Tests
```powershell
cd backend
.\venv\Scripts\python.exe -m pytest -v tests
.\venv\Scripts\python.exe test_hindsight.py
```

### 4. Demo Dataset
Upload `sample_data/demo_feedback.csv` in the dashboard with **"Label as Demo / Sample Data"** checked.
