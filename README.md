# SHS Cessation Chatbot — Personalized LLM Support for Smoke-Free Families

## Summary

**The problem:** Secondhand smoke harms millions of U.S. children, but most quit-smoking chatbots talk only about the smoker's own health. None focus on what parents can do to protect their kids.

**What this project does:** A web chatbot for parents that answers questions about quitting and keeping a smoke-free home and car. It searches a curated evidence base (CDC, pediatric sources, research) before answering, and tailors advice to the family's situation and the child's health. It remembers the conversation and keeps answers grounded and low-temperature to avoid made-up medical claims.

**Built with:** React + Vite (TypeScript), FastAPI, OpenAI, Pinecone RAG, SQLite conversation memory. Deployed on Azure App Service.

An LLM chatbot with retrieval-augmented generation (RAG) that helps **parents quit smoking and
protect their children from secondhand smoke (SHS)**. Answers are grounded in a curated evidence
base (CDC, Mayo Clinic, HealthyChildren.org, and peer-reviewed SHS research) retrieved from a
Pinecone vector index, then tailored to the parent's situation and their child's health concerns.

- **React + Vite** chat client with streaming replies, saved conversation history and suggested prompts
- **FastAPI** backend with conversation memory, context and token-budget management, and conversation summarisation
- **Pinecone RAG** over a curated SHS knowledge base, built by
  [shs-knowledge-base-ingestion](https://github.com/mukeshshubhpatel/shs-knowledge-base-ingestion)
- **OpenAI** for generation, at temperature 0.1 to reduce hallucination on medical content
- Reviewed by an interdisciplinary team (health informatics, pediatrics, health psychology, tobacco intervention)

> Paper: *Personalizing LLM Chatbot Responses for Parental Smoking Cessation and Reduced Child
> Secondhand Smoke Exposure* (manuscript).
>
> ⚠️ Educational support tool, not medical advice.

## Architecture

```
frontend/ (React/Vite) ──► backend/api_server.py (FastAPI)
                              ├─ core/context_manager.py, memory_store.py   (session memory, SQLite)
                              ├─ core/conversation_summarizer.py, token_budget.py
                              ├─ core/pinecone_rag.py, retrieval_manager.py  (evidence retrieval)
                              ├─ core/prompt_builder.py, system_prompt.py    (personalised prompts)
                              └─ core/llm_client.py                          (OpenAI)
```

## Repository layout

The repository is now separated by responsibility so frontend, backend, and older experiments are no longer mixed together.

- `backend/` - FastAPI API, Streamlit app, Python core modules, environment file, and runtime logs
- `frontend/` - React/Vite chat client
- `legacy/` - archived Pinecone-based chatbot code and preserved duplicate root module copies
- `scripts/` - local developer launch scripts
- `.venv/` - project virtualenv

## Active apps

- FastAPI API: `backend/api_server.py`
- Streamlit app: `backend/merged_smoking_rag_app.py`
- React app: `frontend/`

## Run

### Full dev stack

```bash
./scripts/run_chat_stack.sh
```

This starts:

- API at `http://localhost:8000/health`
- React app at `http://localhost:5173`

Logs are written to:

- `backend/logs/api_server.out.log`
- `backend/logs/react_app.out.log`

### Backend API only

```bash
cd backend
../.venv/bin/python -m uvicorn api_server:app --host 0.0.0.0 --port 8000
```

### Streamlit app only

```bash
cd backend
../.venv/bin/python -m streamlit run merged_smoking_rag_app.py
```

### Frontend only

```bash
cd frontend
npm run dev
```

### Frontend production build

```bash
cd frontend
npm run build
```

## Verified on this layout

The current repo structure and commands were validated on May 2, 2026 with:

- `./.venv/bin/python -m py_compile backend/api_server.py backend/merged_smoking_rag_app.py backend/core/*.py`
- `./.venv/bin/python -m py_compile legacy/root_module_copies/*.py legacy/shs_chatbot_pinecone/*.py`
- `npm run build` from `frontend/`
- FastAPI startup plus `GET /health`
- Streamlit startup on localhost
- Vite dev server startup with HTTP `200` on `/`

## Notes

- `backend/.env` is used for backend runtime configuration, including `OPENAI_API_KEY`.
- Pinecone RAG is supported in `backend/api_server.py` when these env vars are present:
  - `PINECONE_API_KEY`
  - `PINECONE_INDEX_HOST` or `PINECONE_INDEX_NAME`
  - optional `PINECONE_NAMESPACE`
  - optional `PINECONE_SEARCH_MODE=text` or `vector`
- `legacy/` is kept for reference. It was syntax-checked, but it is not part of the main FE/BE runtime path.

## Author

**Mukesh Kumar Patel** — [Portfolio](https://mukeshshubhpatel.github.io/Website/) ·
[LinkedIn](https://www.linkedin.com/in/mukesh-patel-413765154/)

## Deploying on Render

The app runs as two Render services:

| Service | Type | What it serves |
| --- | --- | --- |
| `shs-cessation-openai` (https://shs-cessation-openai.onrender.com) | Static Site | The React frontend (`frontend/`, build `npm install && npm run build`, publish `dist`) |
| `shs-cessation-api` | Web Service | The FastAPI backend, defined in `render.yaml` |

1. **Create the backend:** in Render choose **New > Blueprint**, pick this repo, and Render reads
   `render.yaml`. Enter `OPENAI_API_KEY` and the Pinecone values when asked. Never commit keys.
2. **Point the frontend at it:** on the static site, add the environment variable
   `VITE_API_BASE=https://<backend-name>.onrender.com` (no trailing slash), then
   **Manual Deploy > Clear build cache & deploy**. Vite bakes the value in at build time.
3. **Check:** `https://<backend-name>.onrender.com/health` should return `{"ok": true, ...}`.

`ALLOWED_ORIGINS` (comma-separated) limits which sites may call the API; leave it empty to allow all.
Without `VITE_API_BASE` the frontend calls `http://localhost:8000`, which is right for local work
but fails for visitors. The free plan sleeps after inactivity, so the first reply can take ~50 s.
