import hashlib
import re
from typing import Dict, List, Tuple


_STAT = re.compile(r"\d+(\.\d+)?\s*(%|percent|times|-fold|x\b)|\b(twice|double|triple|half)\b", re.I)


class RetrievalManager:
    """Retrieval rerank + dedupe + cache-key helpers."""

    def __init__(self, store):
        self.store = store

    @staticmethod
    def make_cache_key(age_category: str, query: str) -> str:
        norm = re.sub(r"\s+", " ", (query or "").strip().lower())
        return hashlib.md5(f"{age_category}:{norm}".encode("utf-8")).hexdigest()

    @staticmethod
    def _jaccard(a: str, b: str) -> float:
        sa = set(re.findall(r"\w+", a.lower()))
        sb = set(re.findall(r"\w+", b.lower()))
        if not sa or not sb:
            return 0.0
        return len(sa & sb) / max(1, len(sa | sb))

    def rerank_dedupe(self, query: str, docs: List[Dict], keep: int = 5) -> List[Dict]:
        q = (query or "").lower()
        ranked: List[Tuple[float, Dict]] = []
        for d in docs:
            text = (d.get("text") or "").strip()
            if not text:
                continue
            if d.get("reranked"):
                score = float(d.get("score", 0.0))  # cross-encoder score already measures relevance
                if d.get("origin") == "official":
                    score += 0.05  # tie-break toward official guidance written for the public
            else:
                base = float(d.get("score", 0.0))
                overlap = self._jaccard(q, text[:800])
                score = (base * 0.55) + (overlap * 1.25) - (0.35 if overlap < 0.05 else 0.0)
            ranked.append((score, d))
        ranked.sort(key=lambda x: x[0], reverse=True)

        result: List[Dict] = []
        for _, doc in ranked:
            text = (doc.get("text") or "").strip()
            if any(self._jaccard(text[:700], (x.get("text") or "")[:700]) > 0.6 for x in result):
                continue
            result.append(doc)
            if len(result) >= keep:
                break
        return result

    @staticmethod
    def evidence_block(docs: List[Dict], max_items: int = 6) -> str:
        """Numbered passages for the prompt, labelled published vs unreferenced so the model knows
        which ones it may quote numbers from."""
        generic = {"", "other", "pinecone", "unknown", "shs knowledge base (curated faq)", "shs clinic faq (reviewed)"}
        lines = []
        for i, d in enumerate(docs[:max_items], 1):
            name = ""
            for k in ("source", "verified_source", "document_name"):
                val = str(d.get(k) or "").strip()
                if val.lower() not in generic:
                    name = re.sub(r"\.(pdf|docx?)$", "", val, flags=re.I)
                    break
            if d.get("origin") == "official":
                label = f"official guidance: {d.get('source') or name}"
            elif d.get("origin") == "faq_reviewed" or not name:
                label, name = "clinic FAQ, unreferenced", ""
            else:
                label = f"published study: {name}"
            score = float(d.get("score", 0.0))
            snippet = re.sub(r"\s+", " ", (d.get("text") or "").strip())[:1400]
            if not name:
                # Unreferenced FAQ text: drop sentences with statistics so unsourced numbers can't be repeated.
                snippet = " ".join(s for s in re.split(r"(?<=[.!?])\s+", snippet) if not _STAT.search(s))
            if snippet:
                lines.append(f"[{i}] ({label}; relevance {score:.2f})\n{snippet}\n")
        return "\n".join(lines)
