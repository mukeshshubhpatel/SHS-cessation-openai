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

    def search(self, query: str, age_category: str, top_k: int = 5) -> List[Dict]:
        if not self._ready or self._index is None:
            return []

        clean = _clean_query(query)
        if not clean:
            return []

        fields = ["text", "chunk_text", "source", "verified_source", "topic", "age_relevance"]
        matches: List[Dict] = []

        def _get(obj, key, default=None):
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)

        try:
            if self.search_mode == "vector":
                return []

            search_kwargs = {
                "top_k": max(8, top_k),
                "inputs": {"text": clean},
                "fields": fields,
            }
            if self.namespace:
                search_kwargs["namespace"] = self.namespace

            results = self._index.search(**search_kwargs)
            hits = _get(results, "result", {})
            hits = _get(hits, "hits", []) or []

            for hit in hits:
                fields_map = _get(hit, "fields", {}) or {}
                age_relevance = str(_get(fields_map, "age_relevance", "all") or "all")
                if age_relevance not in {"all", age_category}:
                    continue
                text = (
                    _get(fields_map, "text")
                    or _get(fields_map, "chunk_text")
                    or _get(fields_map, "content")
                    or ""
                )
                if not text:
                    continue
                matches.append(
                    {
                        "id": _get(hit, "_id", "") or _get(hit, "id", "") or "",
                        "score": float(_get(hit, "_score", None) or _get(hit, "score", 0.0) or 0.0),
                        "source": _get(fields_map, "source") or _get(fields_map, "verified_source") or "Pinecone",
                        "verified_source": _get(fields_map, "verified_source") or _get(fields_map, "source") or "",
                        "topic": _get(fields_map, "topic", ""),
                        "age_relevance": age_relevance,
                        "text": text,
                    }
                )

            if not matches:
                for hit in hits:
                    fields_map = _get(hit, "fields", {}) or {}
                    text = (
                        _get(fields_map, "text")
                        or _get(fields_map, "chunk_text")
                        or _get(fields_map, "content")
                        or ""
                    )
                    if not text:
                        continue
                    matches.append(
                        {
                            "id": _get(hit, "id", "") or "",
                            "score": float(_get(hit, "score", 0.0) or 0.0),
                            "source": _get(fields_map, "source") or _get(fields_map, "verified_source") or "Pinecone",
                            "verified_source": _get(fields_map, "verified_source") or _get(fields_map, "source") or "",
                            "topic": _get(fields_map, "topic", ""),
                            "age_relevance": _get(fields_map, "age_relevance", "all") or "all",
                            "text": text,
                        }
                    )

            return matches[:top_k]
        except Exception:
            return []
