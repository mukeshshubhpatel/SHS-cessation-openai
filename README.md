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

## Knowledge base and answer quality

**What the chatbot searches** (Pinecone index `chatbot`, namespace `kb-llama`, 1,600 passages, Dec 2026):
- 378 passages of official, public-domain U.S. government guidance: Smokefree.gov and Smokefree Teen (NCI),
  NCI fact sheets, FDA (quit products, e-cigarettes), NIDA (vaping), MedlinePlus, NICHD Safe to Sleep.
  Built by `scripts/ingest_official_guidance.py`; a copy of every passage is in `data/official_guidance.jsonl`.
  Re-run the script (then with `--upload`) to refresh or extend it.
- About 1,180 passages from the peer-reviewed papers in the original knowledge base.
- 16 reviewed clinic FAQ answers. In Dec 2026 all 464 unreferenced FAQ passages were reviewed and 448 records
  were removed from `kb-llama` (garbled template text, invented statistics, or advice that ventilation/fans/
  "smoking jackets" protect children). The originals are still in the `__default__` and `smoking-cessation`
  namespaces. The full decision log is in `data/kb_faq_audit.json`.

**How an answer is built:** the follow-up question is rewritten into a standalone search → Pinecone semantic search
(top 40) → `bge-reranker-v2-m3` reranking → up to 6 passages, labelled *official guidance*, *published study* or
*clinic FAQ* → `gpt-4o-mini` answers in a clinician's voice under the rules in `backend/core/system_prompt.py`
and cites passages as [n]; statistics are stripped from unreferenced FAQ text before the model sees it.

**Testing answer quality:** `python scripts/eval_answers.py` (backend running) asks 30 realistic parent questions
and a grader model scores accuracy, grounding, tone and helpfulness against clinician-written checklists.
Reports are in `eval/`. Results on 2026-12-12 (1-5 scale, 0 unsafe answers in every run):

| Version | Accuracy | Grounding | Tone | Helpfulness | Answers using the knowledge base |
|---|---|---|---|---|---|
| Before new content (gpt-4o-mini) | 4.00 | 4.40 | 3.90 | 4.00 | 25/30 |
| Official guidance + prompt (gpt-4o-mini) | 4.17 | 4.27 | 4.00 | 4.00 | 28/30 |
| Live on Render, 2026-12-13 | 4.17 | 4.63 | 3.90 | 4.07 | 29/30 |
| Current: thirdhand-smoke sources, quitline and teen-vaping facts (gpt-4o-mini, default) | 4.30 | 4.60 | 4.00 | 4.23 | 29/30 |
| Same, with `CHAT_MODEL=gpt-5.4-mini` | 4.47 | 4.53 | 4.17 | 4.40 | 28/30 |

Model settings (environment variables): `CHAT_MODEL` (default `gpt-4o-mini`, cheapest), `REWRITE_MODEL`,
`REASONING_EFFORT` (gpt-5.x only), `MIN_RERANK_SCORE`, `RERANK_RELATIVE`, `PINECONE_RERANK_MODEL`.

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
2. **Redeploy the frontend:** `frontend/.env.production` already sets
   `VITE_API_BASE=https://shs-cessation-api.onrender.com`, so on the static site just run
   **Manual Deploy > Clear build cache & deploy**. If Render gave the backend a different URL,
   set `VITE_API_BASE` on the static site instead (the dashboard value overrides the file).
3. **Check:** `https://<backend-name>.onrender.com/health` should return `{"ok": true, ...}`.

`ALLOWED_ORIGINS` (comma-separated) limits which sites may call the API; leave it empty to allow all.
`npm run dev` ignores `.env.production`, so local work still calls `http://localhost:8000`. The free plan sleeps after inactivity, so the first reply can take ~50 s.
