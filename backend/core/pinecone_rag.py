import os
import re
from typing import Dict, List, Optional


def _clean_query(query: str) -> str:
    query = re.sub(r"[?]", "", (query or "").strip().lower())
    expansions = {
        "shs": "secondhand smoke",
        "ets": "environmental tobacco smoke",
        "second hand smoke": "secondhand smoke",
        "passive smoke": "secondhand smoke",
        "passive smoking": "secondhand smoke",
        "thirdhand smoke": "thirdhand smoke residue",
        "third hand smoke": "thirdhand smoke residue",
        "third-hand smoke": "thirdhand smoke residue",
        "sids": "sudden infant death syndrome",
        "cot death": "sudden infant death syndrome",
        "nrt": "nicotine replacement therapy",
        "cold turkey": "abrupt cessation",
        "vaping": "e-cigarette aerosol",
        "e-cig": "e-cigarette",
        "ecig": "e-cigarette",
    }
    for abbr, exp in expansions.items():
        query = query.replace(abbr, exp)
    return re.sub(r"\s+", " ", query).strip()


RERANK_MODEL = os.getenv("PINECONE_RERANK_MODEL", "bge-reranker-v2-m3")

_REF_PATTERNS = re.compile(r"doi:|doi\.org|journals\.permissions|all rights reserved|published by oxford|"
                           r"downloaded from|creativecommons|pmid", re.I)
_ET_AL = re.compile(r"et al\.", re.I)


def _tidy(text: str) -> str:
    """Remove PDF extraction noise (replacement characters, broken hyphenation, extra spaces)."""
    text = str(text or "").replace("\ufffd", " ").replace("\u00ad", "")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def _is_junk(text: str) -> bool:
    """Reference lists, copyright notices and survey-item dumps carry no usable advice."""
    if len(text) < 60:
        return True
    refs, cites = len(_REF_PATTERNS.findall(text)), len(_ET_AL.findall(text))
    if refs >= 2 or cites >= 4 or (refs >= 1 and cites >= 2):  # reference list / copyright page
        return True
    words = text.split()
    # PDF text with the spaces lost ("talkedaboutsmokingwithsomeone...") is unreadable
    return bool(words) and sum(len(w) > 25 for w in words) / len(words) > 0.08


class PineconeRAG:
    """Thin Pinecone search wrapper for SHS retrieval."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        index_host: Optional[str] = None,
        index_name: Optional[str] = None,
        namespace: Optional[str] = None,
        search_mode: str = "text",
    ):
        self.api_key = (api_key or "").strip()
        self.index_host = (index_host or "").strip()
        self.index_name = (index_name or "").strip()
        self.namespace = (namespace or "").strip()
        self.search_mode = (search_mode or "text").strip().lower()
        self._client = None
        self._index = None
        self._error: Optional[str] = None
        self._ready = False
        self._init()

    def _init(self) -> None:
        if not self.api_key:
            self._error = "PINECONE_API_KEY not configured"
            return
        if not (self.index_host or self.index_name):
            self._error = "PINECONE_INDEX_HOST or PINECONE_INDEX_NAME not configured"
            return

        try:
            try:
                from pinecone.grpc import PineconeGRPC as Pinecone  # type: ignore
            except Exception:
                from pinecone import Pinecone  # type: ignore

            self._client = Pinecone(api_key=self.api_key)
            if self.index_host:
                self._index = self._client.Index(host=self.index_host)
            else:
                self._index = self._client.Index(self.index_name)
            self._ready = True
        except Exception as exc:
            self._error = str(exc)

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def error_message(self) -> Optional[str]:
        return self._error

    def search(self, query: str, age_category: str, top_k: int = 6) -> List[Dict]:
        """Semantic search, then Pinecone's cross-encoder reranker (bge-reranker-v2-m3).

        The reranker reads the question and each passage together, so its score is a much
        better relevance signal than raw embedding similarity. Returned "score" is the
        rerank score (0-1) when reranking worked, otherwise the embedding similarity, and
        "reranked" says which.
        """
        if not self._ready or self._index is None or self.search_mode == "vector":
            return []

        clean = _clean_query(query)
        if not clean:
            return []

        fields = ["text", "chunk_text", "source", "verified_source", "document_name", "topic", "age_relevance", "origin"]

        def _get(obj, key, default=None):
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        def _run(rerank: bool):
            kwargs = dict(
                namespace=self.namespace or "__default__",
                query={"inputs": {"text": clean}, "top_k": 40},
                fields=fields,
            )
            if rerank:
                kwargs["rerank"] = {"model": RERANK_MODEL, "top_n": 20, "rank_fields": ["text"],
                                    "query": query.strip()}
            return self._index.search(**kwargs)

        reranked = True
        try:
            try:
                results = _run(rerank=True)
            except Exception as exc:  # reranker unavailable -> plain semantic search
                print(f"[pinecone_rag] rerank failed, using plain search: {type(exc).__name__}: {exc}", flush=True)
                reranked = False
                results = _run(rerank=False)
        except Exception as exc:  # keep the chat working, but make the failure visible in logs
            print(f"[pinecone_rag] search failed: {type(exc).__name__}: {exc}", flush=True)
            self._error = f"{type(exc).__name__}: {exc}"
            return []

        hits = _get(_get(results, "result", {}), "hits", []) or []
        matches: List[Dict] = []
        seen = set()
        for hit in hits:
            f = _get(hit, "fields", {}) or {}
            age_relevance = str(_get(f, "age_relevance", "all") or "all")
            if age_relevance not in {"all", age_category}:
                continue
            text = _tidy(_get(f, "text") or _get(f, "chunk_text") or _get(f, "content") or "")
            if not text or _is_junk(text):
                continue
            key = re.sub(r"\W+", "", text.lower())[:160]  # same passage stored several times
            if key in seen:
                continue
            seen.add(key)
            matches.append({
                "id": _get(hit, "_id", "") or _get(hit, "id", "") or "",
                "score": float(_get(hit, "_score", None) or _get(hit, "score", 0.0) or 0.0),
                "reranked": reranked,
                "source": _get(f, "source") or _get(f, "verified_source") or _get(f, "document_name") or "",
                "verified_source": _get(f, "verified_source") or "",
                "document_name": _get(f, "document_name") or "",
                "origin": _get(f, "origin") or "",
                "topic": _get(f, "topic", ""),
                "age_relevance": age_relevance,
                "text": text,
            })
            if len(matches) >= top_k:
                break
        return matches
