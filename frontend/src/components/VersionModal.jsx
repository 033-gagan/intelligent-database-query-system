import React, { useEffect, useState } from "react";
import { api } from "../api/client";

export default function VersionModal({ doc, onClose }) {
  const [downloadError, setDownloadError] = useState("");
  const [downloadingVersion, setDownloadingVersion] = useState(null);

  useEffect(() => {
    setDownloadError("");
    setDownloadingVersion(null);
  }, [doc?.id]);

  if (!doc) return null;

  async function handleDownload(version) {
    setDownloadError("");
    setDownloadingVersion(version.version_number);
    try {
      await api.downloadVersion(doc.id, version.version_number, version.filename);
    } catch (err) {
      setDownloadError(err.message || "Failed to download PDF version.");
    } finally {
      setDownloadingVersion(null);
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="doc-header" style={{ marginBottom: 14 }}>
          <div>
            <h3 style={{ margin: 0 }}>{doc.title} — Version History</h3>
            <div className="doc-meta">Active Version: v{doc.current_version_number}</div>
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={onClose}>
            Close
          </button>
        </div>

        {downloadError && <div className="error-banner">{downloadError}</div>}

        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          {doc.versions.map((v) => (
            <div key={v.id} className="doc-card">
              <div className="doc-header">
                <div className="doc-title">
                  v{v.version_number} — {v.filename}{" "}
                  {v.is_current && (
                    <span className="status-pill status-ready" style={{ marginLeft: 6 }}>
                      Active
                    </span>
                  )}
                </div>
                <span className={`status-pill status-${v.status}`}>{v.status}</span>
              </div>
              <div className="doc-meta" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, marginTop: 6 }}>
                <span>
                  Stage: {v.processing_stage} | Pages: {v.page_count} | Chunks: {v.chunk_count} |{" "}
                  {(v.file_size_bytes / 1024).toFixed(1)} KB
                </span>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={downloadingVersion === v.version_number}
                  onClick={() => handleDownload(v)}
                >
                  {downloadingVersion === v.version_number ? "Downloading..." : "Download PDF"}
                </button>
              </div>
              {v.error_message && (
                <div className="error-banner" style={{ marginTop: 8, marginBottom: 0 }}>
                  {v.error_message}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
