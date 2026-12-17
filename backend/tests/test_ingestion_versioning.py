from tests.conftest import register_and_get_headers
from tests.fixtures_pdf import (
    make_policy_v1_pdf,
    make_policy_v2_pdf,
    make_q1_report_pdf,
)


def test_incremental_indexing_versioning_and_deletion(client, repo, storage):
    headers = register_and_get_headers(client, "alice@klarixa.ai", "Alice")

    # 1. Multi-PDF upload
    upload_res = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[
            ("files", ("policy.pdf", make_policy_v1_pdf(), "application/pdf")),
            ("files", ("q1_report.pdf", make_q1_report_pdf(), "application/pdf")),
        ],
    )
    assert upload_res.status_code == 202, upload_res.text
    uploaded = upload_res.json()["uploaded"]
    assert len(uploaded) == 2

    policy_doc = next(d for d in uploaded if d["original_filename"] == "policy.pdf")
    q1_doc = next(d for d in uploaded if d["original_filename"] == "q1_report.pdf")
    assert policy_doc["latest_status"] == "ready"
    assert q1_doc["latest_status"] == "ready"

    q1_chunk_ids_before = {
        cid for cid, ch in repo.chunks.items() if ch.document_id == q1_doc["id"] and ch.is_active
    }
    assert len(q1_chunk_ids_before) > 0

    # 2. Upload revised version of policy.pdf without touching q1_report.pdf
    rev_res = client.post(
        f"/api/documents/{policy_doc['id']}/versions",
        headers=headers,
        files={"file": ("policy_v2.pdf", make_policy_v2_pdf(), "application/pdf")},
    )
    assert rev_res.status_code == 202, rev_res.text
    rev_doc = rev_res.json()
    assert rev_doc["current_version_number"] == 2
    assert len(rev_doc["versions"]) == 2
    assert rev_doc["versions"][0]["is_current"] is True
    assert rev_doc["versions"][1]["is_current"] is False

    # Verify v1 chunks are deactivated and v2 chunks are active; q1 chunks untouched.
    v1_active = [
        ch
        for ch in repo.chunks.values()
        if ch.document_id == policy_doc["id"] and ch.version_number == 1 and ch.is_active
    ]
    v2_active = [
        ch
        for ch in repo.chunks.values()
        if ch.document_id == policy_doc["id"] and ch.version_number == 2 and ch.is_active
    ]
    assert len(v1_active) == 0
    assert len(v2_active) > 0
    assert any("45 days" in ch.content for ch in v2_active)

    q1_chunk_ids_after = {
        cid for cid, ch in repo.chunks.items() if ch.document_id == q1_doc["id"] and ch.is_active
    }
    assert q1_chunk_ids_after == q1_chunk_ids_before

    # 3. Delete policy_doc and verify chunks + storage objects are removed
    del_res = client.delete(f"/api/documents/{policy_doc['id']}", headers=headers)
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
    assert not any(ch.document_id == policy_doc["id"] for ch in repo.chunks.values())
    assert not any(policy_doc["id"] in k for k in storage._objects)
    # q1_report remains intact
    assert any(ch.document_id == q1_doc["id"] for ch in repo.chunks.values())


def test_corrupt_pdf_marks_version_failed_without_crashing_api(client):
    headers = register_and_get_headers(client, "bob@klarixa.ai", "Bob")
    res = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[("files", ("broken.pdf", b"%PDF-1.4\nnot-valid-pdf", "application/pdf"))],
    )
    assert res.status_code == 202
    doc = res.json()["uploaded"][0]
    assert doc["latest_status"] == "failed"
    assert doc["error_message"] is not None
