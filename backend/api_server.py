import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError
from dotenv import load_dotenv, dotenv_values

from core.context_manager import ContextManager
from core.prompt_builder import PromptBuilder
from core.system_prompt import MEDICAL_PREFIX
from core.token_budget import TokenBudgeter
from core.retrieval_manager import RetrievalManager
from core.pinecone_rag import PineconeRAG
from core.conversation_summarizer import ConversationSummarizer
from core.memory_store import MemoryStore

# Answer model. gpt-4o-mini is the cheapest chat model on this account; set CHAT_MODEL to switch
# (e.g. gpt-5.4-mini for stronger answers at roughly 5-7x the price).
MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
# Model that turns follow-ups ("what about the car?") into a full search query (only called for follow-ups).
REWRITE_MODEL = os.getenv("REWRITE_MODEL", "gpt-4o-mini")

_ENV_PATH = Path(__file__).parent / ".env"
_ENV_TXT_PATH = Path(__file__).parent / ".env.txt"
if _ENV_PATH.exists():
    load_dotenv(dotenv_path=_ENV_PATH, override=True)
elif _ENV_TXT_PATH.exists():
    load_dotenv(dotenv_path=_ENV_TXT_PATH, override=True)

_dotenv_map: Dict[str, str] = {}
if _ENV_PATH.exists():
    _dotenv_map.update(dotenv_values(_ENV_PATH))
if _ENV_TXT_PATH.exists():
    _dotenv_map.update(dotenv_values(_ENV_TXT_PATH))

OPENAI_API_KEY = (
    os.getenv("OPENAI_API_KEY", "")
    or os.getenv("OPENAI_KEY", "")
    or (_dotenv_map.get("OPENAI_API_KEY") or "")
    or (_dotenv_map.get("OPENAI_KEY") or "")
)
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY missing")

openai_client = OpenAI(api_key=OPENAI_API_KEY)
store = MemoryStore(Path(__file__).parent / "logs" / "conversation_memory.sqlite")
context_manager = ContextManager(recent_min=4, recent_max=8)
summarizer = ConversationSummarizer()
budgeter = TokenBudgeter(max_input_tokens=int(os.getenv("MAX_INPUT_TOKENS", "6000")))
retrieval_manager = RetrievalManager(store)
prompt_builder = PromptBuilder(MEDICAL_PREFIX)
pinecone_rag = PineconeRAG(
    api_key=os.getenv("PINECONE_API_KEY", ""),
    index_host=os.getenv("PINECONE_INDEX_HOST", ""),
    index_name=os.getenv("PINECONE_INDEX_NAME", ""),
    namespace=os.getenv("PINECONE_NAMESPACE", ""),
    search_mode=os.getenv("PINECONE_SEARCH_MODE", "text"),
)

# Pinecone matches below this similarity are treated as "not relevant" (llama-text-embed-v2 cosine).
MIN_RAG_SCORE = float(os.getenv("MIN_RAG_SCORE", "0.2"))
# Reranker scores are relative: conversational questions score low even for good matches. Keep passages
# scoring at least RERANK_RELATIVE x the best match, and never below the absolute floor.
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "0.015"))
RERANK_RELATIVE = float(os.getenv("RERANK_RELATIVE", "0.3"))

app = FastAPI(title="SHS Chat API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    # Comma-separated list, e.g. "https://shs-cessation-openai.onrender.com". Empty = allow all.
    allow_origins=[o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()] or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sse(event: str, data: Dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=True)}\n\n"


def _is_shs_related(query: str) -> bool:
    q = (query or "").lower()
    terms = [
        "smoke", "smoking", "secondhand", "shs", "thirdhand", "nicotine", "cigarette",
        "tobacco", "quit", "cessation", "asthma", "sids", "baby", "child", "vape",
    ]
    return any(t in q for t in terms)


_GREETING = re.compile(r"^(hi+|hey+|hello+|hiya|yo|good (morning|afternoon|evening)|greetings|namaste|hola)\b", re.I)
_THANKS = re.compile(r"^(thanks|thank you|thx|ty|appreciate it|great,? thanks)\b", re.I)
_BYE = re.compile(r"^(bye|goodbye|see you|see ya|good night|take care)\b", re.I)
_HOW_ARE_YOU = re.compile(r"^(how are you|how r u|how's it going|what's up|whats up|sup)\b", re.I)
_WHO = re.compile(r"^(who are you|what are you|what can you do|what do you do|help)\??$", re.I)
_ACK = re.compile(r"^(ok|okay|k|cool|nice|great|got it|alright|sure|yes|no)[.!]*$", re.I)


def _small_talk_reply(query: str) -> Optional[str]:
    """Short, friendly replies for greetings and chit-chat, so they skip the health-education pipeline."""
    q = re.sub(r"[!.?,\s]+$", "", (query or "").strip())
    if not q or len(q.split()) > 6 or _is_shs_related(q):
        return None
    if _GREETING.match(q):
        return ("Hi, welcome. I can answer questions about secondhand smoke and your child's health, or help "
                "you plan a quit attempt. What's on your mind?")
    if _HOW_ARE_YOU.match(q):
        return "Doing well, thanks. What would you like to talk about today?"
    if _THANKS.match(q):
        return "You're welcome. I'm here whenever another question comes up."
    if _BYE.match(q):
        return "Take care of yourself and your family. Come back any time."
    if _WHO.match(q) or _WHO.match(q + "?"):
        return ("I'm a support assistant for parents and caregivers. I can explain how secondhand and thirdhand "
                "smoke affect children, share practical ways to keep your home and car smoke-free, and help "
                "you plan a quit attempt. What would you like to know?")
    if _ACK.match(q):
        return "Okay. What else would you like to go over?"
    return None


_GENERIC_SOURCES = {"", "pinecone", "session", "unknown", "other", "none"}


def _source_name(d: Dict) -> str:
    """Most informative label for a passage: document name first, then verified source."""
    for key in ("source", "verified_source", "document_name"):
        val = re.sub(r"\.(pdf|docx?)$", "", str(d.get(key) or "").strip(), flags=re.I)
        if val.lower() not in _GENERIC_SOURCES:
            return val
    return "SHS clinic FAQ (reviewed)"


def _source_label(d: Dict) -> str:
    """Footer label; official pages become clickable links."""
    name = _source_name(d)
    url = str(d.get("verified_source") or "")
    return f"[{name}]({url})" if d.get("origin") == "official" and url.startswith("http") else name


def _citable(d: Dict) -> bool:
    """Only official guidance and published studies are shown as sources; unreferenced FAQ text is not."""
    if d.get("origin") == "faq_reviewed":
        return False
    return _source_name(d) != "SHS clinic FAQ (reviewed)"


def _strip_uncitable_markers(text: str, docs: List[Dict]) -> str:
    """Remove [n] markers that point at passages we don't list as sources."""
    bad = {i for i, d in enumerate(docs, 1) if not _citable(d)}
    if not bad:
        return text
    text = re.sub(r"\[(\d+)\]", lambda m: "" if int(m.group(1)) in bad else m.group(0), text)
    return re.sub(r"[ \t]+([.,;:])", r"\1", text)


def _sources_footer(docs: List[Dict], answer: str = "") -> str:
    """Source list for the [n] markers the answer actually used (same numbering as the evidence block)."""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer or "")}
    groups: Dict[str, List[int]] = {}
    for i, d in enumerate(docs, 1):
        if not _citable(d) or (cited and i not in cited):
            continue
        if not cited and float(d.get("score", 0.0)) < 0.3:  # no markers: list only clearly relevant passages
            continue
        groups.setdefault(_source_label(d), []).append(i)
    lines = ["".join(f"[{n}]" for n in nums) + f" {name}" for name, nums in groups.items()]
    return ("\n\n**Sources**\n" + "\n".join(lines)) if lines else ""


def _fallback_evidence(query: str) -> str:
    return (
        "(No passage in the knowledge base matched this question. Answer only from settled CDC/AAP/NHS/WHO "
        "guidance, say if the answer depends on their situation, and do NOT use [n] markers.)"
    )


_FILLER_START = re.compile(
    r"^(i'?m (unable|not able) to (provide|write|give)[^.!?\n]*[.!?]\s*(however,?[^.!?\n]*[.!?]\s*)?|"
    r"i can(no|')t (provide|write|give)[^.!?\n]*(length|long|words)[^.!?\n]*[.!?]\s*(however,?[^.!?\n]*[.!?]\s*)?|"
    r"here'?s an? (structured |comprehensive |detailed )?(guide|overview)[^.!?\n]*[.!?:]\s*|great question|good question|certainly|absolutely|of course|sure thing|i understand( your concern)?|"
    r"i'm glad you asked|thanks for asking|that's a (great|good|really good) question)[^.!?\n]*[.!?]\s*", re.I)
_FILLER_END = re.compile(
    r"\s*(i hope (this|that) helps|feel free to|let me know if|if you have any (other|more) questions|"
    r"don't hesitate to|remember,? you('re| are) not alone)[^\n]*$", re.I)


def _tidy_answer(text: str) -> str:
    """Strip stock chatbot openers/closers that slip through the prompt."""
    t = (text or "").translate(str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}))
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    for _ in range(2):
        t = _FILLER_START.sub("", t, count=1).lstrip()
    # The model sometimes echoes the prompt's own wording ("A concrete next step you can take is to call...").
    t = re.sub(r"\b(?:a|one|as a|your) (?:concrete |good |simple )?next step(?: you can take)?(?: is| would be)?(?: to)?[:,]?\s+",
               "", t, flags=re.I)
    t = re.sub(r"(^|[.!?]\s+|\n)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
    for _ in range(2):
        t = _FILLER_END.sub("", t).rstrip()
    return t[:1].upper() + t[1:] if t else t


def _chat_kwargs(max_out: int) -> Dict:
    """gpt-5.x / o-series take reasoning_effort + max_completion_tokens (reasoning tokens count too)."""
    if MODEL.startswith(("gpt-5", "o1", "o3", "o4")):
        return {"reasoning_effort": os.getenv("REASONING_EFFORT", "low"), "max_completion_tokens": max_out + 2000}
    return {"temperature": 0.3, "max_tokens": max_out}


_FOLLOWUP = re.compile(r"\b(it|its|it's|that|this|those|these|them|they|there|what about|how about|and if|same|also)\b", re.I)


def _standalone_query(query: str, history: List[Dict]) -> str:
    """Rewrite a follow-up into a self-contained search query using the last few turns."""
    turns = [m for m in history if m.get("role") in ("user", "assistant")][-4:]
    if not turns:
        return query
    # Only spend a call on messages that lean on earlier turns: short ones or ones with "it/that/what about".
    if len(query.split()) > 12 and not _FOLLOWUP.search(query):
        return query
    convo = "\n".join(f"{m['role']}: {(m.get('text') or '')[:400]}" for m in turns)
    try:
        rsp = openai_client.chat.completions.create(
            model=REWRITE_MODEL,
            messages=[
                {"role": "system", "content": (
                    "Rewrite the parent's latest message as one standalone search query about secondhand smoke, "
                    "children's health or quitting smoking, filling in what 'it', 'that', 'the car' etc. refer to "
                    "from the conversation. If it is already standalone, return it unchanged. Output only the query.")},
                {"role": "user", "content": f"Conversation:\n{convo}\n\nLatest message: {query}"},
            ],
            temperature=0, max_tokens=60, timeout=15,
        )
        out = (rsp.choices[0].message.content or "").strip().strip('"')
        return out or query
    except Exception as exc:  # noqa: BLE001
        print(f"[api_server] query rewrite failed: {type(exc).__name__}: {exc}")
        return query


_WORDS = re.compile(r"(\d{1,2}[,.]\d{3}|\d{2,5})\s*(?:-|\s)?\s*words?\b", re.I)
_LONG_TERMS = ("detailed", "in detail", "in depth", "in-depth", "comprehensive", "long answer", "thorough",
               "everything about", "essay", "report", "full guide", "complete guide")
_LENGTH_REQUEST = re.compile(
    r"\b(?:in|of|with|using)?\s*(?:at ?least|about|around|approximately|minimum(?: of)?|max(?:imum)?(?: of)?|over|"
    r"more than)?\s*(?:\d{1,2}[,.]\d{3}|\d{2,5})\s*(?:-|\s)?\s*words?\b|\b(?:very |more )?(?:detailed|in[- ]depth|"
    r"comprehensive|thorough|long)\b", re.I)


def _requested_words(query: str) -> int:
    """Word count the parent asked for (0 = normal-length answer)."""
    m = _WORDS.search(query or "")
    if m:
        return max(0, min(5000, int(re.sub(r"[,.]", "", m.group(1)))))
    q = (query or "").lower()
    return 1000 if any(term in q for term in _LONG_TERMS) else 0


def _search_text(query: str) -> str:
    """Drop length instructions ("in at least 3000 words", "detailed") so they don't steer retrieval."""
    s = re.sub(r"\s+", " ", _LENGTH_REQUEST.sub(" ", query or "")).strip(" ,.?!")
    s = re.sub(r"^(?:can|could|would) you (?:please )?(?:provide|give|write|explain)(?: me)?(?: the| some)?(?: information)?\s*",
               "", s, flags=re.I).strip(" ,.?!")
    return s if len(s.split()) >= 3 else ""


def _plan_outline(topic: str, convo: str, words: int) -> List[str]:
    """Plan the sections of a long answer so it stays focused instead of padding to the word count."""
    n = max(4, min(10, words // 350))
    try:
        rsp = openai_client.chat.completions.create(
            model=REWRITE_MODEL,
            response_format={"type": "json_object"},
            temperature=0.2, max_tokens=400, timeout=20,
            messages=[
                {"role": "system", "content": (
                    f"Plan a {words}-word guide for a parent, written by a pediatric nurse. Return JSON "
                    f'{{"sections": [..]}} with exactly {n} section headings in a sensible order, each a short plain-'
                    "language heading a parent would use (no 'Understanding ...', no 'Introduction' or 'Conclusion'). "
                    "Every section must be about the parent's topic and be practical or clinically important for them. "
                    "No sections on schools, policy, research trends, pets, nutrition or exercise unless the topic is "
                    "about that.")},
                {"role": "user", "content": f"Topic: {topic}\nRecent conversation:\n{convo or '(none)'}"},
            ],
        )
        secs = json.loads(rsp.choices[0].message.content or "{}").get("sections") or []
        secs = [re.sub(r"^#+\s*", "", str(s)).strip() for s in secs if str(s).strip()][:n]
        return secs
    except Exception as exc:  # noqa: BLE001
        print(f"[api_server] outline failed: {type(exc).__name__}: {exc}")
        return []


_RESOURCE_ASK = re.compile(
    r"\b(where|who|free|number|phone|call|quit ?line|hotline|helpline|resources?|programs?|counsel\w*|text)\b", re.I)
_QUIT_TOPIC = re.compile(r"\b(quit\w*|smok\w*|vap\w*|cigarette\w*|nicotine|stop)\b", re.I)
_RESOURCE_FACTS = (
    "This question asks where to get help. Give these official resources (no [n] markers needed): lead with "
    "the free national quitline 1-800-QUIT-NOW (1-800-784-8669), which connects to the caller's state quitline "
    "for free coaching and often free nicotine patches or gum; then SmokefreeTXT (text QUIT to 47848) and "
    "smokefree.gov. The NCI line 1-877-44U-QUIT may be added after these. For a teen who vapes: "
    "teen.smokefree.gov and text DITCHVAPE to 88709. Their own doctor or the child's pediatrician can also help."
)

_TEEN = re.compile(r"\b(teen\w*|son|daughter|grandson|granddaughter|student|1[0-9]|(?:1[0-9])[- ]year[- ]old|"
                   r"high school|middle school)\b|\b(kid|kids|child|children)\s+(is|are|has been|have been|started|"
                   r"keeps?|caught)\s+(vap|using|juul)", re.I)
_VAPE = re.compile(r"\b(vap\w*|e-?cig\w*|juul|disposable|nicotine pouch\w*)\b", re.I)
_TEEN_VAPE_FACTS = (
    "This is about a young person who vapes. Make sure the answer also says, in plain words: nicotine is highly "
    "addictive and can harm the developing teen brain (attention, learning, mood); stay calm, ask questions and "
    "listen rather than lecture; offer help to quit: teen.smokefree.gov and the free text program (text DITCHVAPE "
    "to 88709); and their pediatrician can help, including with withdrawal and quit support. No [n] markers are "
    "needed for these points."
)


def _response_directive(
query: str, outline: Optional[List[str]] = None) -> str:
    q = (query or "").lower()
    directives = []
    if _RESOURCE_ASK.search(q) and _QUIT_TOPIC.search(q):
        directives.append(_RESOURCE_FACTS)
    if _TEEN.search(q) and _VAPE.search(q):
        directives.append(_TEEN_VAPE_FACTS)
    words = _requested_words(query)
    if words >= 400:
        directives.append(
            f"The parent asked for a long, detailed answer of at least {words} words, and you will write it. Start "
            "directly with the content: no sentence about length, ability or what you are about to write. Write an "
            "in-depth guide with short headings (## Heading), short paragraphs, and numbered steps only for things to do. "
            "Stay on the parent's topic: if the question or RECENT CONVERSATION is about one subject (for example "
            "thirdhand smoke, asthma, or quitting while pregnant), the whole guide goes deep on that subject (what it "
            "is, how it affects children at different ages, what the evidence shows, myths, practical steps at home, "
            "in the car and with caregivers, when to see a doctor, free help). Only if no topic is given, cover "
            "secondhand smoke and children broadly. Keep every section practical for a parent; no sections on schools, "
            "policy or the future of research. Do not write a conclusion section; it is added at the end if needed."
        )
        if outline:
            per = max(150, words // (len(outline) + 1))
            directives.append(
                "Write exactly these sections, in this order, each as a ## heading with about "
                f"{per} words (### subheadings only if really needed), then end with '## Key points' (4-6 short lines):\n"
                + "\n".join(f"{i}. {s}" for i, s in enumerate(outline, 1)))
    if any(term in q for term in ["paragraph", "paragraphs", "essay"]):
        directives.append("Use paragraph form instead of bullet points.")
    if any(term in q for term in ["bullet", "bullets", "list"]):
        directives.append("Use a short list only if it improves clarity.")
    if any(term in q for term in ["repeat", "repeated", "same response"]):
        directives.append("Avoid repeating phrases and vary sentence openings.")
    return "\n".join(directives) or "Answer naturally while following the user's requested format and length."


def _max_tokens_for_query(query: str) -> int:
    words = _requested_words(query)
    if words:
        return min(12000, int(words * 1.6) + 400)  # ~1.35 tokens per word plus headroom
    q = (query or "").lower()
    if any(term in q for term in ["paragraph", "paragraphs"]) or len(q.split()) > 18:
        return 1200
    return 700


def _looks_incomplete(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 60:
        return True
    if re.search(r"\b(to|for|with|about|and|or|because|including|such as)\s*$", t, re.IGNORECASE):
        return True
    if t.endswith(":"):
        return True
    if not re.search(r"[.!?]\s*$", t):
        return True
    return False


def _create_with_retry(**kwargs):
    """Call OpenAI once more after a short pause if the first try hits a temporary error."""
    try:
        return openai_client.chat.completions.create(**kwargs)
    except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as exc:
        print(f"[api_server] OpenAI temporary error, retrying once: {type(exc).__name__}")
        time.sleep(2)
        return openai_client.chat.completions.create(**kwargs)


async def _generate_stream(session_id: str, user_age: int, query: str):
    """Wrap the real generator so any failure reaches the browser as an error event
    instead of a silently closed connection (which left the chat stuck)."""
    try:
        async for event in _generate_stream_inner(session_id, user_age, query):
            yield event
    except Exception as exc:  # noqa: BLE001
        print(f"[api_server] stream failed: {type(exc).__name__}: {exc}")
        yield _sse("error", {"message": "Sorry, I couldn't finish that answer because of a temporary problem. Please tap Retry."})


async def _generate_stream_inner(session_id: str, user_age: int, query: str):
    t0 = time.time()
    age_tier = 3 if user_age >= 18 else (2 if user_age >= 14 else 1)
    if age_tier == 1:
        yield _sse("error", {"message": "This app is for parents/caregivers and teens 14+."})
        return

    store.upsert_session(session_id, user_age, age_tier)
    history = store.get_messages(session_id, limit=250)

    quick = _small_talk_reply(query)
    if quick:
        yield _sse("token", {"text": quick})
        turn_index = len(history) + 1
        store.append_message(session_id, "user", query, turn_index)
        store.append_message(session_id, "assistant", quick, turn_index + 1)
        yield _sse("done", {"final": quick, "session_id": session_id, "rag_docs_used": 0,
                            "trimmed_context": False, "sources": []})
        return
    summary = store.get_summary(session_id)
    memory = store.get_user_memory(session_id)
    if not memory:
        memory = {
            "age": user_age,
            "quit_progress": "",
            "cigarettes_per_day": "",
            "quit_date": "",
            "relapse_count": 0,
            "tone_preference": "supportive",
        }
        store.upsert_user_memory(session_id, memory)

    ctx = context_manager.build(history, summary, memory, query)
    yield _sse("status", {"step": "context", "message": "Building context"})

    rag_docs: List[Dict] = []
    cache_hit = False
    target_words = _requested_words(query)
    long_answer = target_words >= 400
    search_query = _search_text(_standalone_query(query, history)) or _search_text(query)
    if not search_query:
        # e.g. "give me 3000 words": use the topic of the last question, else the bot's core topic
        last_user = next((m.get("text") for m in reversed(history) if m.get("role") == "user"), "")
        search_query = _search_text(last_user) or "secondhand smoke health effects on children and how to protect them"
    cache_key = f"v6:{int(long_answer)}:" + retrieval_manager.make_cache_key("adult" if age_tier == 3 else "teen", search_query)
    cached = store.get_retrieval_cache(cache_key)
    if cached is not None:
        rag_docs = cached
        cache_hit = True
    else:
        found = pinecone_rag.search(search_query, "adult" if age_tier == 3 else "teen", top_k=16 if long_answer else 10)
        top = max((float(d.get("score", 0.0)) for d in found), default=0.0)
        found = [
            d for d in found
            if float(d.get("score", 0.0)) >= (
                max(MIN_RERANK_SCORE, RERANK_RELATIVE * top) if d.get("reranked") else MIN_RAG_SCORE)
        ]
        rag_docs = retrieval_manager.rerank_dedupe(search_query, found, keep=12 if long_answer else 6)
        if rag_docs:
            store.upsert_retrieval_cache(cache_key, rag_docs)
    print(f"[api_server] q={query!r} search={search_query!r} docs={[round(float(d.get('score', 0)), 2) for d in rag_docs]}")

    evidence = retrieval_manager.evidence_block(rag_docs, max_items=len(rag_docs)) or _fallback_evidence(query)

    sections = {
        "system_prompt": MEDICAL_PREFIX,
        "safety_rules": "No unsafe advice. No help for minors to obtain tobacco or vapes. Use grounded facts only.",
        "user_query": query,
        "recent_turns": ContextManager.recent_turns_text(ctx.recent_turns),
        "summary": ctx.summary_text,
        "memory": ctx.memory_text,
        "rag_evidence": evidence,
        "followup_link": ctx.linked_followup,
    }
    budget = (TokenBudgeter(max_input_tokens=10000) if long_answer else budgeter).fit(
        sections,
        priorities=[
            "system_prompt", "safety_rules", "user_query", "rag_evidence",
            "recent_turns", "memory", "summary", "followup_link",
        ],
    )

    outline: List[str] = []
    if long_answer:
        yield _sse("status", {"step": "planning", "message": "Planning a detailed answer"})
        outline = _plan_outline(search_query, ContextManager.recent_turns_text(ctx.recent_turns)[-1500:], target_words)
        print(f"[api_server] outline={outline}")

    messages = prompt_builder.build_messages(
        safety_rules=budget.sections["safety_rules"],
        user_query=budget.sections["user_query"],
        response_directive=_response_directive(query, outline),
        recent_turns_text=budget.sections["recent_turns"],
        summary_text=budget.sections["summary"],
        memory_text=budget.sections["memory"],
        rag_evidence=budget.sections["rag_evidence"],
        followup_link=budget.sections["followup_link"],
    )

    yield _sse("status", {"step": "generation", "message": "Generating response"})
    full = ""
    if long_answer and outline:
        # Long answers: write each planned section in its own call so every section gets real depth.
        sections_todo = outline + ["Key points"]
        per = max(200, int(target_words / len(outline)))
        for idx, sec in enumerate(sections_todo):
            yield _sse("status", {"step": "generation", "message": f"Writing section {idx + 1} of {len(sections_todo)}"})
            if sec == "Key points":
                instr = ("Write only the final section '## Key points': 4-6 short lines a parent can remember, "
                         "no citations, no new information.")
                max_out = 400
            else:
                instr = (f"Write only the section '## {sec}' of the guide, about {per} words. Go in depth: explain why "
                         "it matters for children, give concrete examples and specific steps, and cite passages as [n] "
                         "where they support a claim. Do not repeat points from earlier sections"
                         + (" (already written: " + "; ".join(sections_todo[:idx]) + ")" if idx else "")
                         + ". No introduction or conclusion. Start with the heading.")
                max_out = int(per * 1.7) + 200
            prior = [{"role": "assistant", "content": full}] if full else []
            stream = _create_with_retry(
                model=MODEL,
                messages=messages + prior + [{"role": "user", "content": instr}],
                stream=True,
                timeout=120,
                **_chat_kwargs(max_out),
            )
            first = True
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    if first:
                        delta = ("\n\n" if full else "") + delta.lstrip()
                        first = False
                    full += delta
                    yield _sse("token", {"text": delta})
                    await asyncio.sleep(0)
    else:
        stream = _create_with_retry(
            model=MODEL,
            messages=messages,
            stream=True,
            timeout=120,
            **_chat_kwargs(_max_tokens_for_query(query)),
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                full += delta
                yield _sse("token", {"text": delta})
                await asyncio.sleep(0)

    # gpt-4o-mini often stops before the end of a long outline: continue with the sections still missing.
    for _ in range(4):
        if not long_answer or outline:
            break
        written = {h.strip().lower() for h in re.findall(r"(?m)^#{1,4}\s+(.+)$", full)}
        def _covered(sec: str) -> bool:
            words_ = set(re.findall(r"[a-z]{3,}", sec.lower()))
            return any(len(words_ & set(re.findall(r"[a-z]{3,}", h))) >= max(1, int(0.6 * len(words_))) for h in written)
        missing = [sec for sec in outline if not _covered(sec)] if outline else []
        needs_key_points = not any("key point" in h for h in written)
        if outline and not missing and not needs_key_points:
            break
        if not outline and len(full.split()) >= 0.85 * target_words:
            break
        per = max(150, target_words // (len(outline) + 1)) if outline else 400
        todo = (("Write the remaining sections, in order, each as a ## heading of about "
                 f"{per} words: " + "; ".join(missing) + ". Then end with '## Key points' (4-6 short lines).")
                if missing else "Finish with '## Key points' (4-6 short lines) summarizing the guide.")
        if not outline:
            todo = (f"Continue with about {target_words - len(full.split())} more words in new, practical sections on "
                    "the same topic, then end with '## Key points' (4-6 short lines).")
        cont = _create_with_retry(
            model=MODEL,
            messages=messages + [
                {"role": "assistant", "content": full},
                {"role": "user", "content": (
                    f"Continue the same guide. {todo} Same evidence and [n] citation rules, same voice, no repetition "
                    "of earlier points, no new introduction. Start directly with the next ## heading.")},
            ],
            stream=True,
            timeout=120,
            **_chat_kwargs(min(12000, int(per * (len(missing) + 1) * 1.6) + 400)),
        )
        added = ""
        for chunk in cont:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                if not added:
                    delta = "\n\n" + delta.lstrip()
                added += delta
                full += delta
                yield _sse("token", {"text": delta})
                await asyncio.sleep(0)
        if len(added.split()) < 40:
            break

    cleaned = _tidy_answer(full)
    if not rag_docs:
        cleaned = re.sub(r"\s?\[\d+(?:\]\[\d+)*\]", "", cleaned)  # no sources -> no citation markers
    cleaned = _strip_uncitable_markers(cleaned, rag_docs)
    footer = _sources_footer(rag_docs, cleaned)
    if footer:
        cleaned = f"{cleaned}{footer}"
        yield _sse("token", {"text": footer})
    turn_index = len(history) + 1
    store.append_message(session_id, "user", query, turn_index)
    store.append_message(session_id, "assistant", cleaned, turn_index + 1)

    try:
        updated_summary = summarizer.update(summary, store.get_messages(session_id, limit=250))
        store.upsert_summary(session_id, updated_summary)
    except Exception as exc:  # noqa: BLE001  (a failed summary must not cut off the reply)
        print(f"[api_server] summary update failed: {type(exc).__name__}: {exc}")
    store.log_metric(
        session_id=session_id,
        tokens_in=budget.tokens_in,
        tokens_out=max(1, len(cleaned) // 4),
        latency_ms=int((time.time() - t0) * 1000),
        summary_used=bool(ctx.summary_text and ctx.summary_text != "{}"),
        rag_docs_used=len(rag_docs),
        trimmed_context=budget.trimmed_context,
        cache_hit=cache_hit,
    )
    yield _sse(
        "done",
        {
            "final": cleaned,
            "session_id": session_id,
            "rag_docs_used": len(rag_docs),
            "trimmed_context": budget.trimmed_context,
            "sources": [_source_name(d) for d in rag_docs],
            "search_query": search_query,
        },
    )


@app.get("/health")
def health():
    return {"ok": True, "model": MODEL}


@app.get("/chat/stream")
async def chat_stream(
    session_id: str = Query(..., min_length=3, max_length=64),
    user_age: int = Query(18, ge=14, le=100),
    query: str = Query(..., min_length=1, max_length=1500),
):
    return StreamingResponse(
        _generate_stream(session_id=session_id, user_age=user_age, query=query),
        media_type="text/event-stream",
    )


@app.post("/chat")
async def chat(payload: Dict):
    session_id = str(payload.get("session_id") or "").strip()
    query = str(payload.get("query") or "").strip()
    user_age = int(payload.get("user_age") or 18)
    if not session_id or not query:
        raise HTTPException(status_code=400, detail="session_id and query are required")
    if user_age < 14 or user_age > 100:
        raise HTTPException(status_code=400, detail="user_age must be between 14 and 100")

    collected = []
    async for line in _generate_stream(session_id, user_age, query):
        collected.append(line)
    final = ""
    for item in collected:
        if item.startswith("event: done"):
            try:
                data_line = item.split("data: ", 1)[1].strip()
                final = json.loads(data_line).get("final", "")
            except Exception:
                pass
    return JSONResponse({"response": final})
