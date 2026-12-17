import React, { useState } from "react";
import AnswerCard from "./AnswerCard";

export default function ChatWorkspace({
  conversations,
  activeConversation,
  selectedDocIds,
  onSelectConversation,
  onNewConversation,
  onDeleteConversation,
  onAsk,
  onStop,
  asking,
  stopped = false,
}) {
  const [question, setQuestion] = useState("");

  async function handleSubmit(e) {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || asking) return;
    setQuestion("");
    await onAsk(trimmed);
  }

  return (
    <main className="chat-area">
      <div className="chat-header">
        <div className="conv-tabs">
          <button type="button" className="btn btn-primary btn-sm" onClick={onNewConversation}>
            + New Chat
          </button>
          {conversations.map((conv) => (
            <div
              key={conv.id}
              className={`conv-pill ${activeConversation?.id === conv.id ? "active" : ""}`}
            >
              <span
                style={{ cursor: "pointer" }}
                onClick={() => onSelectConversation(conv.id)}
              >
                {conv.title}
              </span>
              <button
                type="button"
                style={{
                  border: "none",
                  background: "transparent",
                  color: "inherit",
                  padding: 0,
                  fontWeight: 700,
                }}
                title="Delete conversation"
                onClick={() => onDeleteConversation(conv.id)}
              >
                ×
              </button>
            </div>
          ))}
        </div>
        <div className="doc-meta">
          {selectedDocIds.length > 0
            ? `Filtering ${selectedDocIds.length} doc(s)`
            : "Searching all ready docs"}
        </div>
      </div>

      <div className="messages-scroll">
        {!activeConversation || activeConversation.messages.length === 0 ? (
          <div className="empty-state">
            <h3>Ask questions across your PDFs</h3>
            <p>
              Upload operational policies, financial tables, or multi-period reports on the left,
              then ask questions requiring lookup, table reasoning, cross-document comparison,
              calculations, or follow-ups.
            </p>
          </div>
        ) : (
          activeConversation.messages.map((msg) =>
            msg.role === "user" ? (
              <div key={msg.id} className="msg-user">
                {msg.content}
              </div>
            ) : (
              <AnswerCard key={msg.id} message={msg} />
            )
          )
        )}
        {asking && (
          <div className="answer-card">
            <div className="doc-meta">Retrieving evidence and computing grounded answer...</div>
          </div>
        )}
        {!asking && stopped && (
          <div className="answer-card" role="status">
            <div className="doc-meta">Stopped</div>
          </div>
        )}
      </div>

      <form className="chat-input-bar" onSubmit={handleSubmit}>
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question or follow-up across your documents..."
          disabled={asking}
        />
        {asking ? (
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => onStop?.()}
          >
            Stop
          </button>
        ) : (
          <button type="submit" className="btn btn-primary" disabled={!question.trim()}>
            Send
          </button>
        )}
      </form>
    </main>
  );
}
