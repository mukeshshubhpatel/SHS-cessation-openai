"""Re-index the SHS knowledge base so the chatbot's search matches its passages.

Why: the passages in the Pinecone index `chatbot` were embedded locally with BAAI/bge-large-en-v1.5,
but the index (and the chatbot's search) embeds questions with Pinecone's llama-text-embed-v2.
Different models give unrelated vectors, so retrieval returned random passages.

What it does (non-destructive): reads every passage from the `chatbot` index (namespaces
`__default__` and `smoking-cessation`), drops .gov boilerplate and very short chunks, and writes the
text into a NEW namespace `kb-llama` with upsert_records, so Pinecone embeds each passage with the
same llama model it uses for questions. The original namespaces are not modified.

Usage (needs PINECONE_API_KEY in the environment or in ../../SHS pinecone database/.env):
    python scripts/reindex_kb_llama.py
Then set on the backend: PINECONE_INDEX_NAME=chatbot, PINECONE_NAMESPACE=kb-llama,
PINECONE_INDEX_HOST=<chatbot index host>, PINECONE_SEARCH_MODE=text
"""
import os
import re
import time
from pathlib import Path

from dotenv import dotenv_values
from pinecone import Pinecone

INDEX, SOURCE_NS, TARGET_NS = "chatbot", ["__default__", "smoking-cessation"], "kb-llama"
BOILER = re.compile(r"A \.gov website belongs to an official government|lock \( \) or https://")

key = os.getenv("PINECONE_API_KEY") or dotenv_values(
    Path(__file__).resolve().parents[2] / ".." / "SHS pinecone database" / ".env").get("PINECONE_API_KEY")
if not key:
    raise SystemExit("Set PINECONE_API_KEY first.")
pc = Pinecone(api_key=key)
desc = pc.describe_index(INDEX)
idx = pc.Index(host=desc.host)
print("index host:", desc.host)

records, skipped = [], 0
for ns in SOURCE_NS:
    ids = [i for page in idx.list(namespace=ns) for i in page]
    for k in range(0, len(ids), 100):
        for vid, vec in idx.fetch(ids=ids[k:k + 100], namespace=ns).vectors.items():
            meta = dict(vec.metadata or {})
            text = str(meta.pop("text", "")).strip()
            if len(text) < 80 or (BOILER.search(text[:300]) and len(text) < 600):
                skipped += 1
                continue
            rec = {"_id": f"{ns[:4]}-{vid}"[:500], "text": text, "origin_namespace": ns}
            for mk, mv in meta.items():
                if mv is None:
                    continue
                ok = isinstance(mv, (str, int, float, bool)) or (isinstance(mv, list) and all(isinstance(x, str) for x in mv))
                rec[mk] = mv if ok else str(mv)
            if not str(rec.get("source") or "").strip():
                rec["source"] = str(meta.get("document_name") or meta.get("verified_source") or "SHS knowledge base (curated FAQ)")
            records.append(rec)
print(f"{len(records)} passages to write, {skipped} skipped")

for k in range(0, len(records), 48):
    batch = records[k:k + 48]
    for attempt in range(6):
        try:
            idx.upsert_records(TARGET_NS, batch)
            break
        except Exception as e:  # rate limits on the free plan
            if attempt == 5:
                raise
            wait = 20 * (attempt + 1)
            print(f"retry in {wait}s: {str(e)[:100]}")
            time.sleep(wait)
    print(f"written {min(k + 48, len(records))}/{len(records)}", flush=True)
    time.sleep(1.5)

time.sleep(10)
probe = records[0]
hit = idx.search(namespace=TARGET_NS, query={"inputs": {"text": probe["text"][:900]}, "top_k": 1})["result"]["hits"][0]
print("self-retrieval check:", "OK" if hit["_id"] == probe["_id"] else "FAILED", round(hit["_score"], 3))
