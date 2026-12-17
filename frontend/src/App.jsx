import React, { useCallback, useEffect, useRef, useState } from "react";
import { api, getStoredToken, setStoredToken } from "./api/client";
import AuthPanel from "./components/AuthPanel";
import ChatWorkspace from "./components/ChatWorkspace";
import DocumentManager from "./components/DocumentManager";

function createQuestionId() {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return globalThis.crypto.randomUUID();
  }
  return `q_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

export default function App() {
  const [user, setUser] = useState(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [documents, setDocuments] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [conversations, setConversations] = useState([]);
  const [activeConversation, setActiveConversation] = useState(null);
  const [asking, setAsking] = useState(false);
  const [stopped, setStopped] = useState(false);
  const [globalError, setGlobalError] = useState("");
  const activeConvIdRef = useRef(null);
  const activeAskRef = useRef(null);
  const askSeqRef = useRef(0);
  const stoppedReqSeqsRef = useRef(new Set());

  useEffect(() => {
    activeConvIdRef.current = activeConversation?.id || null;
  }, [activeConversation]);

  const refreshDocuments = useCallback(async () => {
    const docs = await api.listDocuments();
    setDocuments(docs);
    setSelectedDocIds((prev) => prev.filter((id) => docs.some((d) => d.id === id)));
  }, []);

  const refreshConversations = useCallback(async () => {
    const convs = await api.listConversations();
    setConversations(convs);
    return convs;
  }, []);

  useEffect(() => {
    async function bootstrap() {
      const token = getStoredToken();
      if (!token) {
        setAuthChecked(true);
        return;
      }
      try {
        const me = await api.me();
        setUser(me);
      } catch {
        setStoredToken("");
      } finally {
        setAuthChecked(true);
      }
    }
    bootstrap();
  }, []);

  useEffect(() => {
    if (!user) return;
    refreshDocuments().catch((err) => setGlobalError(err.message));
    refreshConversations()
      .then((convs) => {
        if (convs.length > 0) {
          return api.getConversation(convs[0].id).then(setActiveConversation);
        }
        return null;
      })
      .catch((err) => setGlobalError(err.message));
  }, [user, refreshDocuments, refreshConversations]);

  // Poll document status while any document is pending or processing.
  useEffect(() => {
    if (!user) return;
    const hasActiveJob = documents.some(
      (d) => d.latest_status === "pending" || d.latest_status === "processing"
    );
    if (!hasActiveJob) return;
    const timer = setInterval(() => {
      refreshDocuments().catch(() => {});
    }, 2000);
    return () => clearInterval(timer);
  }, [user, documents, refreshDocuments]);

  function handleAuthenticated(token, authedUser) {
    setStoredToken(token);
    setUser(authedUser);
    setGlobalError("");
  }

  async function handleLogout() {
    if (activeAskRef.current) {
      stoppedReqSeqsRef.current.add(activeAskRef.current.reqSeq);
      activeAskRef.current.controller.abort();
      activeAskRef.current = null;
    }
    setAsking(false);
    setStopped(false);
    activeConvIdRef.current = null;
    try {
      await api.logout();
    } catch {
      // Clear local session even if token already expired.
    }
    setStoredToken("");
    setUser(null);
    setDocuments([]);
    setConversations([]);
    setActiveConversation(null);
    setSelectedDocIds([]);
  }

  function handleToggleSelectDoc(docId) {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  }

  async function handleNewConversation() {
    setGlobalError("");
    setStopped(false);
    try {
      const conv = await api.createConversation();
      activeConvIdRef.current = conv.id;
      await refreshConversations();
      setActiveConversation(conv);
    } catch (err) {
      setGlobalError(err.message || "Failed to create conversation.");
    }
  }

  async function handleSelectConversation(convId) {
    setGlobalError("");
    setStopped(false);
    activeConvIdRef.current = convId;
    try {
      const conv = await api.getConversation(convId);
      if (activeConvIdRef.current === convId) {
        setActiveConversation(conv);
      }
    } catch (err) {
      setGlobalError(err.message || "Failed to load conversation.");
    }
  }

  async function handleDeleteConversation(convId) {
    setGlobalError("");
    setStopped(false);
    if (activeAskRef.current?.conversationId === convId) {
      stoppedReqSeqsRef.current.add(activeAskRef.current.reqSeq);
      activeAskRef.current.controller.abort();
      activeAskRef.current = null;
      setAsking(false);
    }
    try {
      await api.deleteConversation(convId);
      const convs = await refreshConversations();
      if (activeConversation?.id === convId) {
        if (convs.length > 0) {
          activeConvIdRef.current = convs[0].id;
          const next = await api.getConversation(convs[0].id);
          setActiveConversation(next);
        } else {
          activeConvIdRef.current = null;
          setActiveConversation(null);
        }
      }
    } catch (err) {
      setGlobalError(err.message || "Failed to delete conversation.");
    }
  }

  function handleStop() {
    const active = activeAskRef.current;
    if (!active) return;
    stoppedReqSeqsRef.current.add(active.reqSeq);
    activeAskRef.current = null;
    active.controller.abort();
    setAsking(false);
    setStopped(true);
    setGlobalError("");
    if (active.conversationId && active.questionId) {
      api.cancelQuestion(active.conversationId, active.questionId).catch(() => {});
    }
  }

  async function handleAsk(question) {
    const reqSeq = ++askSeqRef.current;
    const questionId = createQuestionId();
    const controller = new AbortController();
    setGlobalError("");
    setStopped(false);
    setAsking(true);
    activeAskRef.current = {
      reqSeq,
      conversationId: activeConvIdRef.current,
      questionId,
      controller,
    };

    try {
      let targetConv = activeConversation;
      if (!targetConv) {
        targetConv = await api.createConversation();
        if (
          stoppedReqSeqsRef.current.has(reqSeq) ||
          controller.signal.aborted ||
          activeAskRef.current?.reqSeq !== reqSeq
        ) {
          return;
        }
        activeConvIdRef.current = targetConv.id;
        activeAskRef.current = {
          reqSeq,
          conversationId: targetConv.id,
          questionId,
          controller,
        };
        setActiveConversation(targetConv);
      }

      const res = await api.askQuestion(
        targetConv.id,
        question,
        selectedDocIds.length > 0 ? selectedDocIds : null,
        { questionId, signal: controller.signal }
      );

      // Ignore late or stopped responses so they never appear in current or another chat.
      if (
        stoppedReqSeqsRef.current.has(reqSeq) ||
        controller.signal.aborted ||
        activeAskRef.current?.reqSeq !== reqSeq
      ) {
        return;
      }

      const targetConvId = res.conversation_id;
      if (activeConvIdRef.current === targetConvId) {
        const updated = await api.getConversation(targetConvId);
        if (
          !stoppedReqSeqsRef.current.has(reqSeq) &&
          !controller.signal.aborted &&
          activeConvIdRef.current === targetConvId
        ) {
          setActiveConversation(updated);
        }
      }
      if (!stoppedReqSeqsRef.current.has(reqSeq) && !controller.signal.aborted) {
        await refreshConversations();
      }
    } catch (err) {
      if (
        err?.name === "AbortError" ||
        err?.status === 499 ||
        controller.signal.aborted ||
        stoppedReqSeqsRef.current.has(reqSeq)
      ) {
        return;
      }
      if (activeAskRef.current?.reqSeq === reqSeq) {
        setGlobalError(err.message || "Failed to answer question.");
      }
    } finally {
      if (activeAskRef.current?.reqSeq === reqSeq) {
        activeAskRef.current = null;
        setAsking(false);
      }
    }
  }

  if (!authChecked) {
    return <div className="auth-wrapper">Loading...</div>;
  }

  if (!user) {
    return <AuthPanel onAuthenticated={handleAuthenticated} />;
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-badge">K</div>
          <span>Klarixa Intelligent Document Query</span>
        </div>
        <div className="user-bar">
          <span>
            Signed in as <strong>{user.full_name}</strong> ({user.email})
          </span>
          <button type="button" className="btn btn-secondary btn-sm" onClick={handleLogout}>
            Sign Out
          </button>
        </div>
      </header>

      {globalError && (
        <div className="error-banner" style={{ margin: "10px 16px 0" }}>
          {globalError}
        </div>
      )}

      <div className="workspace-grid">
        <DocumentManager
          documents={documents}
          selectedDocIds={selectedDocIds}
          onToggleSelectDoc={handleToggleSelectDoc}
          onRefresh={refreshDocuments}
        />
        <ChatWorkspace
          conversations={conversations}
          activeConversation={activeConversation}
          selectedDocIds={selectedDocIds}
          onSelectConversation={handleSelectConversation}
          onNewConversation={handleNewConversation}
          onDeleteConversation={handleDeleteConversation}
          onAsk={handleAsk}
          onStop={handleStop}
          asking={asking}
          stopped={stopped}
        />
      </div>
    </div>
  );
}
