from tests.conftest import register_and_get_headers
from tests.fixtures_pdf import (
    make_conflicting_sla_pdf,
    make_policy_v1_pdf,
    make_q1_report_pdf,
    make_q2_report_pdf,
)


def test_qa_citations_calculations_conflicts_followups_and_insufficient_info(client):
    headers = register_and_get_headers(client, "analyst@klarixa.ai", "Analyst")

    up = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[
            ("files", ("q1_report.pdf", make_q1_report_pdf(), "application/pdf")),
            ("files", ("q2_report.pdf", make_q2_report_pdf(), "application/pdf")),
            ("files", ("policy_v1.pdf", make_policy_v1_pdf(), "application/pdf")),
            ("files", ("legacy_sla.pdf", make_conflicting_sla_pdf(), "application/pdf")),
        ],
    )
    assert up.status_code == 202

    conv_id = client.post("/api/conversations", headers=headers).json()["id"]

    # 1. Cross-document numerical comparison & calculation
    res1 = client.post(
        f"/api/conversations/{conv_id}/ask",
        headers=headers,
        json={"question": "Compare Q1 and Q2 revenue and calculate the percentage growth change."},
    )
    assert res1.status_code == 200
    ans1 = res1.json()["assistant_message"]["structured_response"]
    assert ans1["insufficient_information"] is False
    assert len(ans1["citations"]) >= 1
    assert all(c["page_number"] >= 1 for c in ans1["citations"])
    assert len(ans1["direct_facts"]) >= 1
    assert len(ans1["calculations"]) >= 1

    # 2. Follow-up question inside same conversation
    res2 = client.post(
        f"/api/conversations/{conv_id}/ask",
        headers=headers,
        json={"question": "What about the footnote or onboarding credit for it?"},
    )
    assert res2.status_code == 200
    ans2 = res2.json()["assistant_message"]["structured_response"]
    assert ans2["insufficient_information"] is False
    assert len(ans2["citations"]) >= 1

    # 3. Conflict detection across policy_v1 (30 days) and legacy_sla (60 days)
    res3 = client.post(
        f"/api/conversations/{conv_id}/ask",
        headers=headers,
        json={"question": "What is the standard audit log retention period?"},
    )
    assert res3.status_code == 200
    ans3 = res3.json()["assistant_message"]["structured_response"]
    assert len(ans3["conflicts"]) >= 1
    assert "retention" in ans3["conflicts"][0]["description"].lower()

    # 4. Explicit insufficient information for absent topic
    res4 = client.post(
        f"/api/conversations/{conv_id}/ask",
        headers=headers,
        json={"question": "What is the CEO salary in Antarctica?"},
    )
    assert res4.status_code == 200
    ans4 = res4.json()["assistant_message"]["structured_response"]
    assert ans4["insufficient_information"] is True
