from tests.conftest import register_and_get_headers
from tests.fixtures_pdf import make_policy_v1_pdf, make_policy_v2_pdf


def test_full_api_lifecycle_and_revision_updates_answers(client):
    # Health check
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Register & login
    headers = register_and_get_headers(client, "e2e@klarixa.ai", "E2E User")
    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == "e2e@klarixa.ai"

    # Upload policy v1
    up = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[("files", ("travel_policy.pdf", make_policy_v1_pdf(), "application/pdf"))],
    )
    assert up.status_code == 202
    doc_id = up.json()["uploaded"][0]["id"]

    conv = client.post("/api/conversations", headers=headers, json={"title": "Policy QA"}).json()
    q1 = client.post(
        f"/api/conversations/{conv['id']}/ask",
        headers=headers,
        json={"question": "What is the travel meal allowance?"},
    )
    assert q1.status_code == 200
    assert "100" in q1.json()["assistant_message"]["content"]

    # Upload v2 revision ($150 allowance)
    rev = client.post(
        f"/api/documents/{doc_id}/versions",
        headers=headers,
        files={"file": ("travel_policy_v2.pdf", make_policy_v2_pdf(), "application/pdf")},
    )
    assert rev.status_code == 202

    q2 = client.post(
        f"/api/conversations/{conv['id']}/ask",
        headers=headers,
        json={"question": "What is the travel meal allowance now?"},
    )
    assert q2.status_code == 200
    ans2 = q2.json()["assistant_message"]["structured_response"]
    assert "150" in ans2["answer"]
    assert all(c["version_number"] == 2 for c in ans2["citations"])

    # Conversation history persists both turns
    history = client.get(f"/api/conversations/{conv['id']}", headers=headers).json()
    assert len(history["messages"]) == 4
