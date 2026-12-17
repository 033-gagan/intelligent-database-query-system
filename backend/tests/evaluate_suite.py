"""Offline evaluation script executing core assignment scenarios and reporting results."""

from fastapi.testclient import TestClient

from app.api.deps import (
    get_llm_provider,
    get_rate_limiter,
    get_repository,
    get_storage,
    get_task_dispatcher,
    get_token_revocation_store,
)
from app.config import get_settings
from app.core.rate_limit import InMemoryRateLimiter
from app.core.security import InMemoryTokenRevocationStore
from app.main import create_app
from app.services.llm_provider import MockLLMProvider
from app.services.repository import InMemoryDocumentRepository
from app.services.storage import InMemoryStorage
from tests.conftest import InlineTaskDispatcher, register_and_get_headers
from tests.fixtures_pdf import (
    make_conflicting_sla_pdf,
    make_policy_v1_pdf,
    make_policy_v2_pdf,
    make_q1_report_pdf,
    make_q2_report_pdf,
)


def run_evaluation() -> list[tuple[str, bool, str]]:
    repo = InMemoryDocumentRepository()
    storage = InMemoryStorage()
    llm = MockLLMProvider(embedding_dim=get_settings().embedding_dim)
    dispatcher = InlineTaskDispatcher(repo=repo, storage=storage, llm=llm)

    app = create_app(init_infrastructure=False)
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_llm_provider] = lambda: llm
    app.dependency_overrides[get_task_dispatcher] = lambda: dispatcher
    app.dependency_overrides[get_rate_limiter] = lambda: InMemoryRateLimiter()
    app.dependency_overrides[get_token_revocation_store] = lambda: InMemoryTokenRevocationStore()
    client = TestClient(app)

    headers = register_and_get_headers(client, "eval@klarixa.ai", "Eval Runner")
    up = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[
            ("files", ("q1_report.pdf", make_q1_report_pdf(), "application/pdf")),
            ("files", ("q2_report.pdf", make_q2_report_pdf(), "application/pdf")),
            ("files", ("policy.pdf", make_policy_v1_pdf(), "application/pdf")),
            ("files", ("legacy_sla.pdf", make_conflicting_sla_pdf(), "application/pdf")),
        ],
    )
    assert up.status_code == 202
    policy_id = next(d["id"] for d in up.json()["uploaded"] if d["original_filename"] == "policy.pdf")

    conv_id = client.post("/api/conversations", headers=headers).json()["id"]
    results: list[tuple[str, bool, str]] = []

    def ask(q: str):
        r = client.post(f"/api/conversations/{conv_id}/ask", headers=headers, json={"question": q})
        return r.json()["assistant_message"]["structured_response"]

    # Case 1: Specific fact + table + footnote retrieval
    a1 = ask("What was Q1 North America revenue and onboarding credit footnote?")
    ok1 = (not a1["insufficient_information"]) and any(c["page_number"] == 1 for c in a1["citations"])
    results.append(("Table + Footnote Retrieval", ok1, f"Citations={len(a1['citations'])}"))

    # Case 2: Cross-document numerical calculation
    a2 = ask("Compare Q1 and Q2 quarterly revenue and calculate percentage change.")
    ok2 = len(a2["calculations"]) >= 1 and len(a2["direct_facts"]) >= 1
    results.append(("Cross-Period Calculation", ok2, f"Calcs={len(a2['calculations'])}"))

    # Case 3: Conflict detection
    a3 = ask("What is the standard audit log retention period?")
    ok3 = len(a3["conflicts"]) >= 1
    results.append(("Conflict Detection", ok3, f"Conflicts={len(a3['conflicts'])}"))

    # Case 4: Insufficient info refusal
    a4 = ask("What is the Mars warehouse inventory count?")
    ok4 = a4["insufficient_information"] is True
    results.append(("Insufficient Info Guard", ok4, f"Insufficient={a4['insufficient_information']}"))

    # Case 5: Document revision update
    client.post(
        f"/api/documents/{policy_id}/versions",
        headers=headers,
        files={"file": ("policy_v2.pdf", make_policy_v2_pdf(), "application/pdf")},
    )
    a5 = ask("What is the updated travel meal allowance?")
    has_v2 = any(
        c["document_name"] == "policy_v2.pdf" and c["version_number"] == 2
        for c in a5["citations"]
    )
    has_old_v1 = any(
        c["document_name"] == "policy.pdf" and c["version_number"] == 1
        for c in a5["citations"]
    )
    ok5 = "150" in a5["answer"] and has_v2 and not has_old_v1
    results.append(("Document Revision Swap", ok5, f"v2_cited={has_v2}, old_v1_present={has_old_v1}"))

    return results


if __name__ == "__main__":
    summary = run_evaluation()
    for name, passed, detail in summary:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")
    assert all(p for _, p, _ in summary)
