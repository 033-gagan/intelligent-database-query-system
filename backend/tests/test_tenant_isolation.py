from tests.conftest import register_and_get_headers
from tests.fixtures_pdf import make_policy_v2_pdf, make_q1_report_pdf


def test_multi_tenant_isolation_across_documents_search_and_conversations(client):
    alice_headers = register_and_get_headers(client, "alice@tenant.ai", "Alice")
    bob_headers = register_and_get_headers(client, "bob@tenant.ai", "Bob")

    # Alice uploads q1_report.pdf
    up = client.post(
        "/api/documents/upload",
        headers=alice_headers,
        files=[("files", ("q1_report.pdf", make_q1_report_pdf(), "application/pdf"))],
    )
    assert up.status_code == 202
    alice_doc_id = up.json()["uploaded"][0]["id"]

    # Bob cannot see Alice's document in list, detail, download, revision, or delete
    assert client.get("/api/documents", headers=bob_headers).json() == []
    assert client.get(f"/api/documents/{alice_doc_id}", headers=bob_headers).status_code == 404
    assert (
        client.get(f"/api/documents/{alice_doc_id}/versions/1/download", headers=bob_headers).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/documents/{alice_doc_id}/versions",
            headers=bob_headers,
            files={"file": ("hijack.pdf", make_policy_v2_pdf(), "application/pdf")},
        ).status_code
        == 404
    )
    assert client.delete(f"/api/documents/{alice_doc_id}", headers=bob_headers).status_code == 404

    # Bob's query cannot retrieve Alice's document content
    bob_conv = client.post("/api/conversations", headers=bob_headers).json()
    bob_ask = client.post(
        f"/api/conversations/{bob_conv['id']}/ask",
        headers=bob_headers,
        json={"question": "What was the Q1 2026 revenue in North America?"},
    )
    assert bob_ask.status_code == 200
    structured = bob_ask.json()["assistant_message"]["structured_response"]
    assert structured["insufficient_information"] is True
    assert structured["citations"] == []

    # Alice cannot read or delete Bob's conversation
    assert (
        client.get(f"/api/conversations/{bob_conv['id']}", headers=alice_headers).status_code == 404
    )
    assert (
        client.delete(f"/api/conversations/{bob_conv['id']}", headers=alice_headers).status_code == 404
    )
