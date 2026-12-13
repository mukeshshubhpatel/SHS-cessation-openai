import { FormEvent, KeyboardEvent, ReactNode, useEffect, useMemo, useRef, useState } from "react";

type MessageRole = "user" | "assistant" | "system" | "error";
type MessageStatus = "streaming" | "done" | "failed";

type Msg = {
  id: string;
  role: MessageRole;
  text: string;
  status?: MessageStatus;
  createdAt: number;
  meta?: {
    ragDocsUsed?: number;
  };
};

type ChatSession = {
  id: string;
  title: string;
  messages: Msg[];
  updatedAt: number;
};

type StreamState = {
  requestId: string;
  controller: AbortController;
  sessionId: string;
  prompt: string;
  age: number;
};

// Backend address. Set VITE_API_BASE at build time (e.g. on Render); falls back to the local API.
const API_BASE = (import.meta.env.VITE_API_BASE || "http://localhost:8000").replace(/\/+$/, "");
const AGE_STORAGE_KEY = "shs_user_age";
const CHAT_SESSIONS_KEY = "shs_chat_sessions";
const ACTIVE_SESSION_KEY = "shs_active_session";
const THEME_KEY = "shs_theme";
const DRAFTS_KEY = "shs_chat_drafts";
const MAX_INPUT_HEIGHT = 180;

const QUICK_REPLIES = [
  "How can I reduce smoke exposure for my baby at home?",
  "What should I do if I get a craving?",
  "Can you help me make a quit plan?"
];

const INITIAL_SESSIONS = loadSessions();
const INITIAL_DRAFTS = loadDrafts();

function newId(): string {
  return crypto.randomUUID();
}

function createEmptySession(title = "New chat"): ChatSession {
  return { id: newId(), title, messages: [], updatedAt: Date.now() };
}

function getInitialAge(): number {
  const stored = Number(localStorage.getItem(AGE_STORAGE_KEY));
  if (Number.isFinite(stored) && stored >= 14 && stored <= 100) return stored;
  return 18;
}

function getInitialTheme(): "dark" | "light" {
  const t = localStorage.getItem(THEME_KEY);
  return t === "light" ? "light" : "dark";
}

function loadSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(CHAT_SESSIONS_KEY);
    if (!raw) return [createEmptySession()];

    const parsed = JSON.parse(raw) as ChatSession[];
    if (!Array.isArray(parsed) || parsed.length === 0) return [createEmptySession()];
    // Every visit opens on a fresh, empty chat; earlier chats stay in the sidebar.
    const withMessages = parsed.filter((s) => Array.isArray(s.messages) && s.messages.length > 0);
    return [createEmptySession(), ...withMessages];
  } catch {
    return [createEmptySession()];
  }
}

function loadDrafts(): Record<string, string> {
  try {
    const raw = localStorage.getItem(DRAFTS_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, string>;
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function truncateTitle(text: string): string {
  const cleaned = text.trim().replace(/\s+/g, " ");
  if (!cleaned) return "New chat";
  return cleaned.length > 44 ? `${cleaned.slice(0, 44).trimEnd()}...` : cleaned;
}

function parseInline(text: string): ReactNode[] {
  const parts: ReactNode[] = [];
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|\*[^*]+\*)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index));
    }

    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      parts.push(<strong key={`${match.index}-b`}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith("`") && token.endsWith("`")) {
      parts.push(<code key={`${match.index}-c`}>{token.slice(1, -1)}</code>);
    } else if (token.startsWith("[") && token.includes("](") && token.endsWith(")")) {
      const close = token.indexOf("](");
      const label = token.slice(1, close);
      const href = token.slice(close + 2, -1);
      const safeHref = /^(https?:\/\/|\/|mailto:)/i.test(href) ? href : "#";
      parts.push(
        <a key={`${match.index}-a`} href={safeHref} target="_blank" rel="noreferrer">
          {label}
        </a>
      );
    } else if (token.startsWith("*") && token.endsWith("*")) {
      parts.push(<em key={`${match.index}-i`}>{token.slice(1, -1)}</em>);
    } else {
      parts.push(token);
    }

    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }

  return parts;
}

function renderMessageBody(text: string): ReactNode {
  const normalized = text.replace(/\r\n/g, "\n").trim();
  if (!normalized) return null;

  // Line-based Markdown: headings (# to ######) anywhere, bullet and numbered lists, paragraphs.
  const out: ReactNode[] = [];
  let para: string[] = [];
  let list: { ordered: boolean; start: number; items: string[] } | null = null;
  const flushPara = () => {
    if (para.length) {
      const lines = para;
      out.push(
        <p key={out.length} className="msg-paragraph">
          {lines.map((line, i) => (
            <span key={i}>
              {parseInline(line)}
              {i < lines.length - 1 ? <br /> : null}
            </span>
          ))}
        </p>
      );
      para = [];
    }
  };
  const flushList = () => {
    if (list) {
      const items = list.items.map((item, i) => <li key={i}>{parseInline(item)}</li>);
      out.push(list.ordered ? <ol key={out.length} className="msg-list" start={list.start}>{items}</ol> : <ul key={out.length} className="msg-list">{items}</ul>);
      list = null;
    }
  };

  for (const raw of normalized.split("\n")) {
    const line = raw.trim();
    const heading = line.match(/^#{1,6}\s+(.*?)\s*#*$/);
    const bullet = line.match(/^[-*\u2022]\s+(.*)$/);
    const numbered = line.match(/^(\d+)[.)]\s+(.*)$/);
    if (!line) {
      flushPara(); // keep an open list going across blank lines so numbering doesn't restart
    } else if (heading) {
      flushPara();
      flushList();
      out.push(<p key={out.length} className="msg-heading">{parseInline(heading[1])}</p>);
    } else if (bullet || numbered) {
      flushPara();
      const ordered = Boolean(numbered);
      if (list && list.ordered !== ordered) flushList();
      if (!list) list = { ordered, start: numbered ? Number(numbered[1]) : 1, items: [] };
      list.items.push((bullet ? bullet[1] : numbered![2]).trim());
    } else if (list && /^\s{2,}\S/.test(raw)) {
      list.items[list.items.length - 1] += " " + line; // continuation of a list item
    } else {
      flushList();
      para.push(line);
    }
  }
  flushPara();
  flushList();
  return out;
}

function ChatMessage({
  message,
  isLast,
  onRetry
}: {
  message: Msg;
  isLast: boolean;
  onRetry?: () => void;
}) {
  const isAssistant = message.role === "assistant";
  const isSystem = message.role === "system";
  const isError = message.role === "error" || message.status === "failed";

  return (
    <article
      className={`row ${message.role} ${message.status === "streaming" ? "streaming" : ""}`}
      role="article"
      aria-label={`${message.role} message`}
    >
      <div className="avatar" aria-hidden="true">
        {isAssistant ? "AI" : isSystem ? "!" : isError ? "x" : "You"}
      </div>

      <div className="msg-shell">
        <div className="msg-meta">
          <span className="msg-role">
            {isAssistant ? "Assistant" : isSystem ? "System" : isError ? "Error" : "You"}
          </span>
          {message.status === "streaming" ? <span className="msg-state">Streaming</span> : null}
          {typeof message.meta?.ragDocsUsed === "number" ? (
            <span className="msg-state">
              RAG {message.meta.ragDocsUsed > 0 ? `${message.meta.ragDocsUsed}` : "0"}
            </span>
          ) : null}
        </div>

        <div
          className={`msg-content ${isAssistant && isLast ? "latest" : ""} ${message.status === "streaming" ? "typing-shell" : ""}`}
        >
          {message.text ? renderMessageBody(message.text) : null}
          {!message.text && message.status === "streaming" ? (
            <span className="typing" aria-label="Assistant is typing">
              <span />
              <span />
              <span />
            </span>
          ) : null}
        </div>

        {isError && onRetry ? (
          <div className="msg-actions">
            <button type="button" className="retry-btn" onClick={onRetry}>
              Retry
            </button>
          </div>
        ) : null}
      </div>
    </article>
  );
}

export function App() {
  const [age, setAge] = useState<number>(getInitialAge);
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState("Ready");
  const [theme, setTheme] = useState<"dark" | "light">(getInitialTheme);
  const [sessions, setSessions] = useState<ChatSession[]>(() => INITIAL_SESSIONS);
  const [drafts, setDrafts] = useState<Record<string, string>>(() => INITIAL_DRAFTS);
  const [activeSessionId, setActiveSessionId] = useState<string>(() => INITIAL_SESSIONS[0]?.id || "");
  const [bannerError, setBannerError] = useState<string | null>(null);

  const chatRef = useRef<HTMLElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const streamRef = useRef<StreamState | null>(null);
  const shouldStickToBottomRef = useRef(true);
  const lastFailedRequestRef = useRef<StreamState | null>(null);
  const currentSessionRef = useRef(activeSessionId);

  const activeSession = useMemo(() => sessions.find((s) => s.id === activeSessionId), [sessions, activeSessionId]);
  const messages = activeSession?.messages ?? [];

  useEffect(() => {
    if (sessions.some((s) => s.id === activeSessionId)) return;
    setActiveSessionId(sessions[0]?.id || "");
  }, [sessions, activeSessionId]);

  useEffect(() => {
    currentSessionRef.current = activeSessionId;
    setQuery(drafts[activeSessionId] ?? "");
  }, [activeSessionId, drafts]);

  useEffect(() => {
    localStorage.setItem(AGE_STORAGE_KEY, String(age));
  }, [age]);

  useEffect(() => {
    localStorage.setItem(CHAT_SESSIONS_KEY, JSON.stringify(sessions));
  }, [sessions]);

  useEffect(() => {
    localStorage.setItem(DRAFTS_KEY, JSON.stringify(drafts));
  }, [drafts]);

  useEffect(() => {
    if (activeSessionId) localStorage.setItem(ACTIVE_SESSION_KEY, activeSessionId);
  }, [activeSessionId]);

  useEffect(() => {
    localStorage.setItem(THEME_KEY, theme);
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    const updateViewport = () => {
      const height = window.visualViewport?.height ?? window.innerHeight;
      document.documentElement.style.setProperty("--app-height", `${height}px`);
    };

    updateViewport();
    window.addEventListener("resize", updateViewport);
    window.visualViewport?.addEventListener("resize", updateViewport);
    window.visualViewport?.addEventListener("scroll", updateViewport);

    return () => {
      window.removeEventListener("resize", updateViewport);
      window.visualViewport?.removeEventListener("resize", updateViewport);
      window.visualViewport?.removeEventListener("scroll", updateViewport);
    };
  }, []);

  useEffect(() => {
    const chat = chatRef.current;
    if (!chat) return;

    function onScroll() {
      const distanceFromBottom = chat.scrollHeight - chat.scrollTop - chat.clientHeight;
      shouldStickToBottomRef.current = distanceFromBottom < 120;
    }

    chat.addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    return () => chat.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    if (!shouldStickToBottomRef.current) return;
    const chat = chatRef.current;
    if (!chat) return;

    requestAnimationFrame(() => {
      chat.scrollTo({
        top: chat.scrollHeight,
        behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"
      });
    });
  }, [messages.length, loading]);

  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;

    el.style.height = "0px";
    el.style.height = `${Math.min(el.scrollHeight, MAX_INPUT_HEIGHT)}px`;
  }, [query]);

  useEffect(() => {
    return () => {
      streamRef.current?.controller.abort();
    };
  }, [activeSessionId]);

  function updateSessionMessages(sessionId: string, nextMessages: Msg[]) {
    setSessions((prev) =>
      prev.map((s) => {
        if (s.id !== sessionId) return s;
        const firstUser = nextMessages.find((m) => m.role === "user" && m.text.trim());
        const title = firstUser ? truncateTitle(firstUser.text) : s.title;
        return { ...s, messages: nextMessages, title, updatedAt: Date.now() };
      })
    );
  }

  function createNewChat() {
    const next = createEmptySession();
    streamRef.current?.controller.abort();
    setSessions((prev) => [next, ...prev]);
    setActiveSessionId(next.id);
    setDrafts((prev) => ({ ...prev, [next.id]: "" }));
    setStatus("Ready");
    setBannerError(null);
    setQuery("");
  }

  function clearActiveChat() {
    if (!activeSessionId) return;
    streamRef.current?.controller.abort();
    setSessions((prev) =>
      prev.map((s) => (s.id === activeSessionId ? { ...s, messages: [], title: "New chat", updatedAt: Date.now() } : s))
    );
    setDrafts((prev) => ({ ...prev, [activeSessionId]: "" }));
    setStatus("Ready");
    setBannerError(null);
  }

  function deleteChat(sessionId: string) {
    streamRef.current?.controller.abort();
    setSessions((prev) => {
      const remaining = prev.filter((s) => s.id !== sessionId);
      if (remaining.length === 0) {
        const next = createEmptySession();
        setActiveSessionId(next.id);
        setDrafts((prev) => ({ ...prev, [next.id]: "" }));
        return [next];
      }

      if (sessionId === activeSessionId) {
        setActiveSessionId(remaining[0].id);
      }

      return remaining;
    });
    setStatus("Ready");
    setBannerError(null);
  }

  function deleteAllChats() {
    streamRef.current?.controller.abort();
    const next = createEmptySession();
    setSessions([next]);
    setActiveSessionId(next.id);
    setDrafts({ [next.id]: "" });
    setStatus("Ready");
    setBannerError(null);
  }

  async function sendPrompt(prompt: string, sessionId: string, ageValue: number) {
    const q = prompt.trim();
    if (!q || !sessionId) return;

    const controller = new AbortController();
    const requestId = newId();
    const assistantMsgId = newId();

    streamRef.current?.controller.abort();
    streamRef.current = { requestId, controller, sessionId, prompt: q, age: ageValue };
    lastFailedRequestRef.current = null;

    setLoading(true);
    setStatus("Connecting...");
    setBannerError(null);

    const userMsg: Msg = { id: newId(), role: "user", text: q, createdAt: Date.now() };
    const assistantMsg: Msg = {
      id: assistantMsgId,
      role: "assistant",
      text: "",
      status: "streaming",
      createdAt: Date.now()
    };

    const baseMessages = [...(sessions.find((s) => s.id === sessionId)?.messages ?? []), userMsg, assistantMsg];
    updateSessionMessages(sessionId, baseMessages);

    const url = `${API_BASE}/chat/stream?session_id=${encodeURIComponent(sessionId)}&user_age=${ageValue}&query=${encodeURIComponent(q)}`;

    let gotFirstEvent = false;
    const wakeTimer = window.setTimeout(() => {
      if (!gotFirstEvent) setStatus("Waking up the server. The first reply can take up to a minute...");
    }, 6000);

    try {
      const res = await fetch(url, {
        method: "GET",
        headers: { Accept: "text/event-stream" },
        signal: controller.signal
      });

      if (!res.ok || !res.body) {
        throw new Error("Unable to connect to the chat service.");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let assistantText = "";
      let ragDocsUsed = 0;
      let finished = false;

      while (true) {
        const chunk = await reader.read();
        if (controller.signal.aborted || streamRef.current?.requestId !== requestId) return;
        if (chunk.done) break;
        if (!chunk.value) continue;

        buffer += decoder.decode(chunk.value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() ?? "";

        for (const part of parts) {
          if (controller.signal.aborted || streamRef.current?.requestId !== requestId) return;

          const eventLine = part.split("\n").find((line) => line.startsWith("event:"));
          const dataLine = part.split("\n").find((line) => line.startsWith("data:"));
          const event = eventLine?.replace("event:", "").trim();
          const dataRaw = dataLine?.replace("data:", "").trim() || "{}";

          let data: any = {};
          try {
            data = JSON.parse(dataRaw);
          } catch {
            continue;
          }

          gotFirstEvent = true;
          if (event === "status") {
            setStatus(data.message || "Working...");
          } else if (event === "token") {
            assistantText += data.text || "";
            updateSessionMessages(sessionId, [
              ...baseMessages.slice(0, -1),
              { ...assistantMsg, text: assistantText, status: "streaming" }
            ]);
          } else if (event === "error") {
            const nextText = data.message || "Request failed.";
            setStatus("Error");
            setBannerError(nextText);
            updateSessionMessages(sessionId, [
              ...baseMessages.slice(0, -1),
              { ...assistantMsg, text: nextText, status: "failed", role: "error", meta: { ragDocsUsed: 0 } }
            ]);
            lastFailedRequestRef.current = { requestId, controller, sessionId, prompt: q, age: ageValue };
            finished = true;
            return;
          } else if (event === "done") {
            finished = true;
            ragDocsUsed = Number(data.rag_docs_used ?? ragDocsUsed ?? 0);
            // The server's final text has stock chatbot phrases trimmed; prefer it over the raw stream.
            if (typeof data.final === "string" && data.final.trim()) assistantText = data.final;
            setStatus("Complete");
            setDrafts((prev) => ({ ...prev, [sessionId]: "" }));
            if (currentSessionRef.current === sessionId) {
              setQuery("");
            }
            updateSessionMessages(sessionId, [
              ...baseMessages.slice(0, -1),
              { ...assistantMsg, text: assistantText, status: "done", meta: { ragDocsUsed } }
            ]);
          }
        }
      }

      if (!finished) {
        // Stream closed without a "done" event: the server dropped the connection.
        throw new Error(
          assistantText
            ? "The reply was cut off because the connection dropped. Please tap Retry."
            : "The chat service did not respond. Please tap Retry."
        );
      }
      updateSessionMessages(sessionId, [
        ...baseMessages.slice(0, -1),
        { ...assistantMsg, text: assistantText, status: "done", meta: { ragDocsUsed } }
      ]);
      setDrafts((prev) => ({ ...prev, [sessionId]: "" }));
      if (currentSessionRef.current === sessionId) {
        setQuery("");
      }
      setStatus("Complete");
    } catch (error) {
      if (controller.signal.aborted) return;

      const message = error instanceof Error ? error.message : "Network error while contacting the API.";
      setStatus("Error");
      setBannerError(message);
      setDrafts((prev) => ({ ...prev, [sessionId]: q }));
      if (currentSessionRef.current === sessionId) {
        setQuery(q);
      }
      updateSessionMessages(sessionId, [
        ...baseMessages.slice(0, -1),
        { ...assistantMsg, text: message, status: "failed", role: "error", meta: { ragDocsUsed: 0 } }
      ]);
      lastFailedRequestRef.current = { requestId, controller, sessionId, prompt: q, age: ageValue };
    } finally {
      window.clearTimeout(wakeTimer);
      if (streamRef.current?.requestId === requestId) {
        streamRef.current = null;
        setLoading(false);
      }
    }
  }

  async function onSend(e: FormEvent) {
    e.preventDefault();
    const q = query.trim();
    if (!q || loading || !activeSessionId) return;

    await sendPrompt(q, activeSessionId, age);
  }

  function onInputKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (loading || !query.trim() || !activeSessionId) return;
      const q = query.trim();
      void sendPrompt(q, activeSessionId, age);
    }
  }

  function retryLastRequest() {
    const last = lastFailedRequestRef.current;
    if (!last) return;
    void sendPrompt(last.prompt, last.sessionId, last.age);
  }

  function insertQuickReply(value: string) {
    setQuery(value);
    if (activeSessionId) {
      setDrafts((prev) => ({ ...prev, [activeSessionId]: value }));
    }
    inputRef.current?.focus();
  }

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="sidebar-top">
          <div className="sidebar-card">
            <button type="button" className="new-chat-btn" onClick={createNewChat}>
              + New chat
            </button>
            <div className="sidebar-actions">
              <button type="button" className="theme-btn" onClick={deleteAllChats}>
                Delete all chats
              </button>
              <button type="button" className="theme-btn" onClick={clearActiveChat}>
                Clear chat
              </button>
              <button type="button" className="theme-btn" onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}>
                Theme: {theme === "dark" ? "Dark" : "Light"}
              </button>
            </div>
          </div>

          <div className="history" aria-label="Conversation history">
            {sessions
              .slice()
              .sort((a, b) => b.updatedAt - a.updatedAt)
              .map((s) => (
                <div key={s.id} className={`history-row ${s.id === activeSessionId ? "active" : ""}`}>
                  <button
                    type="button"
                    className={`history-item ${s.id === activeSessionId ? "active" : ""}`}
                    onClick={() => setActiveSessionId(s.id)}
                  >
                    {s.title || "New chat"}
                  </button>
                  <button
                    type="button"
                    className="history-delete-btn"
                    aria-label={`Delete chat ${s.title || "New chat"}`}
                    onClick={() => deleteChat(s.id)}
                  >
                    x
                  </button>
                </div>
              ))}
          </div>
        </div>

        <div className="sidebar-bottom">
          <span>Status: {status}</span>
          <span>Age: {age}+</span>
        </div>
      </aside>

      <section className="chat-panel">
        <header className="chat-header">
          <div>
            <p className="eyebrow">Smoking cessation support</p>
            <h1>SHS Cessation Assistant</h1>
          </div>
          <div className="header-status" role="status" aria-live="polite">
            {status}
          </div>
        </header>

        {bannerError ? (
          <div className="banner error" role="alert">
            <div>
              <strong>Connection issue.</strong> {bannerError}
            </div>
            {lastFailedRequestRef.current ? (
              <button type="button" className="retry-btn" onClick={retryLastRequest}>
                Retry
              </button>
            ) : null}
          </div>
        ) : null}

        <main className="chat" ref={chatRef} role="log" aria-live="polite" aria-relevant="additions text" aria-atomic="false">
          {messages.length === 0 ? (
            <div className="empty-state">
              <p className="empty-title">Start with a simple prompt. The assistant will keep the response compact.</p>
              <p className="empty-copy">Try one of these or ask your own question.</p>
              <div className="quick-replies" aria-label="Suggested prompts">
                {QUICK_REPLIES.map((item) => (
                  <button key={item} type="button" className="chip" onClick={() => insertQuickReply(item)}>
                    {item}
                  </button>
                ))}
              </div>
            </div>
          ) : null}

          {messages.map((m, i) => (
            <ChatMessage key={m.id} message={m} isLast={i === messages.length - 1} onRetry={m.status === "failed" ? retryLastRequest : undefined} />
          ))}
        </main>

        <form className="composer" onSubmit={onSend}>
          <label className="sr-only" htmlFor="chat-input">
            Message SHS Cessation Assistant
          </label>
          <textarea
            id="chat-input"
            ref={inputRef}
            className="input"
            value={query}
            onChange={(e) => {
              const next = e.target.value;
              setQuery(next);
              if (activeSessionId) {
                setDrafts((prev) => ({ ...prev, [activeSessionId]: next }));
              }
            }}
            onKeyDown={onInputKeyDown}
            placeholder="Message SHS Cessation Assistant..."
            maxLength={1500}
            rows={1}
            aria-label="Message SHS Cessation Assistant"
            aria-describedby="composer-help"
          />
          <button aria-label="Send message" disabled={loading || !query.trim()} type="submit" className="send-icon-btn">
            {loading ? (
              <span className="spinner" aria-hidden="true" />
            ) : (
              <svg viewBox="0 0 24 24" className="send-icon" aria-hidden="true">
                <path d="M3 20L22 12L3 4V10L15 12L3 14V20Z" />
              </svg>
            )}
          </button>
          <div className="composer-meta" id="composer-help">
            <span>Enter to send, Shift+Enter for a new line.</span>
            <span>Age filter: {age}+</span>
          </div>
        </form>
      </section>
    </div>
  );
}
