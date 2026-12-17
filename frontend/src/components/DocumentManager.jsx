import React, { useRef, useState } from "react";
import { api } from "../api/client";
import VersionModal from "./VersionModal";

export default function DocumentManager({
  documents,
  selectedDocIds,
  onToggleSelectDoc,
  onRefresh,
}) {
  const fileInputRef = useRef(null);
  const revisionInputRef = useRef(null);
  const [revisionTargetId, setRevisionTargetId] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [historyDocId, setHistoryDocId] = useState(null);
  const historyDoc = documents.find((d) => d.id === historyDocId) || null;

  async function handleMultiUpload(e) {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;
    setError("");
    setUploading(true);
    try {
      await api.uploadDocuments(files);
      await onRefresh();
    } catch (err) {
      setError(err.message || "Upload failed.");
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  }

  async function handleRevisionFile(e) {
    const file = e.target.files?.[0];
    if (!file || !revisionTargetId) return;
    setError("");
    setUploading(true);
    try {
      await api.uploadRevision(revisionTargetId, file);
      await onRefresh();
    } catch (err) {
      setError(err.message || "Revision upload failed.");
    } finally {
      setUploading(false);
      setRevisionTargetId(null);
      e.target.value = "";
    }
  }

  async function handleDelete(docId) {
    setError("");
    try {
      await api.deleteDocument(docId);
      await onRefresh();
    } catch (err) {
      setError(err.message || "Delete failed.");
    }
  }

  return (
    <aside className="sidebar">
      <div className="sidebar-section">
        <h2>Documents ({documents.length})</h2>
        {error && <div className="error-banner">{error}</div>}
        <div className="upload-box">
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            multiple
            hidden
            onChange={handleMultiUpload}
          />
          <input
            ref={revisionInputRef}
            type="file"
            accept=".pdf,application/pdf"
            hidden
            onChange={handleRevisionFile}
          />
          <button
            type="button"
            className="btn btn-primary"
            style={{ width: "100%" }}
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
          >
            {uploading ? "Uploading..." : "+ Upload PDF(s)"}
          </button>
          <div className="doc-meta">Supports multiple PDFs with tables & footnotes</div>
        </div>
      </div>

      <div className="doc-list">
        {documents.length === 0 ? (
          <div className="doc-meta" style={{ textAlign: "center", marginTop: 24 }}>
            No documents uploaded yet. Upload one or more PDFs to begin.
          </div>
        ) : (
          documents.map((doc) => {
            const isSelected = selectedDocIds.includes(doc.id);
            return (
              <div key={doc.id} className="doc-card">
                <div className="doc-header">
                  <label style={{ display: "flex", gap: 7, alignItems: "flex-start", cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={isSelected}
                      onChange={() => onToggleSelectDoc(doc.id)}
                      title="Filter queries to selected documents (leave all unchecked to search all)"
                    />
                    <span className="doc-title">{doc.title}</span>
                  </label>
                  <span className={`status-pill status-${doc.latest_status}`}>
                    {doc.latest_status}
                  </span>
                </div>

                <div className="doc-meta">
                  v{doc.current_version_number} • {doc.latest_stage} • {doc.page_count}p /{" "}
                  {doc.chunk_count} chunks
                </div>
                {doc.error_message && (
                  <div className="error-banner" style={{ marginTop: 6, marginBottom: 0 }}>
                    {doc.error_message}
                  </div>
                )}

                <div className="doc-actions">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => {
                      setRevisionTargetId(doc.id);
                      revisionInputRef.current?.click();
                    }}
                  >
                    Upload Revision
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => setHistoryDocId(doc.id)}
                  >
                    Versions ({doc.versions.length})
                  </button>
                  <button
                    type="button"
                    className="btn btn-danger btn-sm"
                    onClick={() => handleDelete(doc.id)}
                  >
                    Delete
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>

      <VersionModal doc={historyDoc} onClose={() => setHistoryDocId(null)} />
    </aside>
  );
}
