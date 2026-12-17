const API_BASE = "";

export function getStoredToken() {
  return localStorage.getItem("klarixa_token") || "";
}

export function setStoredToken(token) {
  if (token) {
    localStorage.setItem("klarixa_token", token);
  } else {
    localStorage.removeItem("klarixa_token");
  }
}

async function request(path, options = {}) {
  const token = getStoredToken();
  const headers = { ...(options.headers || {}) };
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  if (!(options.body instanceof FormData) && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }

  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  });

  if (res.status === 204) {
    return null;
  }

  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }

  if (!res.ok) {
    const message =
      data?.detail?.message ||
      (typeof data?.detail === "string" ? data.detail : null) ||
      `Request failed (${res.status})`;
    const err = new Error(message);
    err.status = res.status;
    throw err;
  }
  return data;
}

export const api = {
  register: (payload) =>
    request("/api/auth/register", { method: "POST", body: JSON.stringify(payload) }),
  login: (payload) =>
    request("/api/auth/login", { method: "POST", body: JSON.stringify(payload) }),
  logout: () => request("/api/auth/logout", { method: "POST" }),
  me: () => request("/api/auth/me"),

  listDocuments: () => request("/api/documents"),
  uploadDocuments: (files) => {
    const form = new FormData();
    for (const file of files) {
      form.append("files", file);
    }
    return request("/api/documents/upload", { method: "POST", body: form });
  },
  uploadRevision: (documentId, file) => {
    const form = new FormData();
    form.append("file", file);
    return request(`/api/documents/${documentId}/versions`, { method: "POST", body: form });
  },
  deleteDocument: (documentId) =>
    request(`/api/documents/${documentId}`, { method: "DELETE" }),
  downloadVersion: async (documentId, versionNumber, filename) => {
    const token = getStoredToken();
    const headers = token ? { Authorization: `Bearer ${token}` } : {};
    const res = await fetch(
      `${API_BASE}/api/documents/${documentId}/versions/${versionNumber}/download`,
      { headers }
    );
    if (!res.ok) {
      throw new Error(`Download failed (${res.status})`);
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename || `document_v${versionNumber}.pdf`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  },

  listConversations: () => request("/api/conversations"),
  createConversation: (title) =>
    request("/api/conversations", {
      method: "POST",
      body: JSON.stringify({ title: title || null }),
    }),
  getConversation: (conversationId) => request(`/api/conversations/${conversationId}`),
  deleteConversation: (conversationId) =>
    request(`/api/conversations/${conversationId}`, { method: "DELETE" }),
  askQuestion: (
    conversationId,
    question,
    documentIds = null,
    { questionId = null, signal = undefined } = {}
  ) =>
    request(`/api/conversations/${conversationId}/ask`, {
      method: "POST",
      signal,
      body: JSON.stringify({
        question,
        document_ids: documentIds,
        question_id: questionId,
      }),
    }),
  cancelQuestion: (conversationId, questionId) =>
    request(
      `/api/conversations/${conversationId}/questions/${encodeURIComponent(questionId)}/cancel`,
      {
        method: "POST",
        keepalive: true,
      }
    ),
};
