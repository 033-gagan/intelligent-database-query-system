import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.config import Settings, get_settings
from app.core.exceptions import ValidationAppError
from app.main import create_app
from app.services.chunker import ChunkDraft
from app.services.llm_provider import (
    GeminiEmbeddingProvider,
    MockEmbeddingProvider,
    MockLLMProvider,
)
from app.services.reembed import ReembedService
from app.services.repository import InMemoryDocumentRepository
from tests.conftest import register_and_get_headers
from tests.fixtures_pdf import make_q1_report_pdf


@pytest.mark.parametrize(
    ("env_overrides", "expected_fragment"),
    [
        ({"GEMINI_MODEL": ""}, "Invalid GEMINI_MODEL"),
        ({"GEMINI_MODEL": "gpt-4o"}, "Invalid GEMINI_MODEL"),
        ({"GEMINI_MODEL": "gemini-embedding-001"}, "Invalid GEMINI_MODEL"),
        ({"GEMINI_EMBEDDING_MODEL": "bad-embed-model"}, "Invalid GEMINI_EMBEDDING_MODEL"),
        ({"EMBEDDING_DIM": "0"}, "Invalid EMBEDDING_DIM"),
        ({"EMBEDDING_DIM": "4096"}, "Invalid EMBEDDING_DIM"),
    ],
)
def test_startup_fails_with_clear_message_on_invalid_env_models(
    monkeypatch, env_overrides, expected_fragment
):
    for key, val in env_overrides.items():
        monkeypatch.setenv(key, val)
    get_settings.cache_clear()
    try:
        app = create_app(init_infrastructure=False)
        with pytest.raises(RuntimeError, match=expected_fragment):
            with TestClient(app):
                pass
    finally:
        for key in env_overrides:
            monkeypatch.delenv(key, raising=False)
        get_settings.cache_clear()


def test_gemini_embedding_provider_batches_normalizes_and_retries_timeouts(monkeypatch):
    cfg = Settings(
        _env_file=None,
        gemini_api_key="fake-offline-key",
        gemini_embedding_model="gemini-embedding-001",
        embedding_dim=1536,
        gemini_embed_batch_size=2,
        gemini_max_retries=2,
        gemini_retry_base_seconds=0.01,
    )

    mock_client = MagicMock()
    calls: list[dict] = []
    attempts = {"count": 0}

    def fake_embed_content(*, model, contents, config):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise TimeoutError("Read timed out")
        if attempts["count"] == 2:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        calls.append(
            {
                "model": model,
                "contents": list(contents),
                "task_type": config.task_type,
                "output_dimensionality": config.output_dimensionality,
            }
        )
        # Return unnormalized vectors of length 1536
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[float(i + 1)] * 1536)
                for i in range(len(contents))
            ]
        )

    mock_client.models.embed_content.side_effect = fake_embed_content
    monkeypatch.setattr("app.services.llm_provider.time.sleep", lambda _s: None)

    provider = GeminiEmbeddingProvider(settings=cfg, client=mock_client)
    vectors = provider.embed_texts(
        ["chunk 1", "chunk 2", "chunk 3", "chunk 4", "chunk 5"],
        task_type="RETRIEVAL_DOCUMENT",
    )

    assert len(vectors) == 5
    # 5 texts with batch_size=2 -> 3 successful batched calls (after 2 transient retries)
    assert len(calls) == 3
    assert [len(c["contents"]) for c in calls] == [2, 2, 1]
    assert all(c["model"] == "gemini-embedding-001" for c in calls)
    assert all(c["task_type"] == "RETRIEVAL_DOCUMENT" for c in calls)
    assert all(c["output_dimensionality"] == 1536 for c in calls)

    # Every vector is 1536-dim and L2-normalized (unit length)
    for vec in vectors:
        assert len(vec) == 1536
        assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)

    with pytest.raises(ValidationAppError):
        provider.embed_texts(["x"], task_type="INVALID_TASK")


def test_task_types_are_enforced_for_ingestion_query_and_reembed(client, llm, repo):
    headers = register_and_get_headers(client, "tasktype@klarixa.ai", "Task User")

    llm.recorded_embed_calls.clear()
    up = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[("files", ("q1_report.pdf", make_q1_report_pdf(), "application/pdf"))],
    )
    assert up.status_code == 202
    doc = up.json()["uploaded"][0]
    assert doc["versions"][0]["embedding_model"] == "gemini-embedding-001"
    assert doc["versions"][0]["embedding_dim"] == 1536

    ingest_calls = [c for c in llm.recorded_embed_calls]
    assert len(ingest_calls) >= 1
    assert all(c["task_type"] == "RETRIEVAL_DOCUMENT" for c in ingest_calls)

    llm.recorded_embed_calls.clear()
    conv_id = client.post("/api/conversations", headers=headers).json()["id"]
    ask = client.post(
        f"/api/conversations/{conv_id}/ask",
        headers=headers,
        json={"question": "What was Q1 North America revenue?"},
    )
    assert ask.status_code == 200
    query_calls = [c for c in llm.recorded_embed_calls]
    assert len(query_calls) == 1
    assert query_calls[0]["task_type"] == "RETRIEVAL_QUERY"


def test_search_never_mixes_old_and_new_vectors_and_reembed_is_idempotent():
    repo = InMemoryDocumentRepository()
    cfg = Settings(_env_file=None, gemini_embedding_model="gemini-embedding-001", embedding_dim=1536)
    embedder = MockEmbeddingProvider(embedding_dim=1536)

    user = repo.create_user("mig@klarixa.ai", "Migration User", "hash")

    # 1. Seed a legacy 768-dim document version (as left by pre-1536 schema migration)
    old_doc, old_ver = repo.create_document_with_version(
        user_id=user.id,
        title="legacy_doc",
        filename="legacy.pdf",
        storage_key="users/u/documents/d/v1/legacy.pdf",
        file_size_bytes=500,
        sha256="a" * 64,
    )
    legacy_vec_768 = [0.1] * 768
    repo.activate_version_chunks(
        user_id=user.id,
        document_id=old_doc.id,
        version_id=old_ver.id,
        document_name="legacy.pdf",
        version_number=1,
        page_count=1,
        chunks=[
            ChunkDraft(
                page_number=1,
                chunk_index=0,
                chunk_type="paragraph",
                section_title="Legacy",
                content="Legacy reimbursement cap is 250 USD.",
            )
        ],
        embeddings=[legacy_vec_768],
        embedding_model="legacy",
        embedding_dim=768,
    )

    # 2. Seed an already-current 1536-dim document version
    new_doc, new_ver = repo.create_document_with_version(
        user_id=user.id,
        title="current_doc",
        filename="current.pdf",
        storage_key="users/u/documents/d2/v1/current.pdf",
        file_size_bytes=500,
        sha256="b" * 64,
    )
    new_text = "Current reimbursement cap is 300 USD."
    new_vec = embedder.embed_texts([new_text], task_type="RETRIEVAL_DOCUMENT")[0]
    repo.activate_version_chunks(
        user_id=user.id,
        document_id=new_doc.id,
        version_id=new_ver.id,
        document_name="current.pdf",
        version_number=1,
        page_count=1,
        chunks=[
            ChunkDraft(
                page_number=1,
                chunk_index=0,
                chunk_type="paragraph",
                section_title="Current",
                content=new_text,
            )
        ],
        embeddings=[new_vec],
        embedding_model="gemini-embedding-001",
        embedding_dim=1536,
    )

    # Search in 1536-dim space must NEVER mix in the 768-dim legacy chunk
    q_vec = embedder.embed_texts(["reimbursement cap"], task_type="RETRIEVAL_QUERY")[0]
    pre_hits = repo.hybrid_search(
        user_id=user.id,
        query_text="reimbursement cap",
        query_embedding=q_vec,
        embedding_model="gemini-embedding-001",
        embedding_dim=1536,
    )
    assert [h.document_name for h in pre_hits] == ["current.pdf"]

    # Run idempotent re-embedding job: should re-embed ONLY legacy.pdf using RETRIEVAL_DOCUMENT
    embedder.recorded_calls.clear()
    summary1 = ReembedService(repo=repo, embedder=embedder, settings=cfg).run()
    assert summary1.stale_versions_found == 1
    assert summary1.reembedded_versions == 1
    assert summary1.reembedded_chunks == 1
    assert summary1.failed_versions == 0
    assert len(embedder.recorded_calls) == 1
    assert embedder.recorded_calls[0]["task_type"] == "RETRIEVAL_DOCUMENT"

    refreshed_old_ver = repo.get_version(user.id, old_ver.id)
    assert refreshed_old_ver.embedding_model == "gemini-embedding-001"
    assert refreshed_old_ver.embedding_dim == 1536

    # Now search retrieves both 1536-dim documents cleanly
    post_hits = repo.hybrid_search(
        user_id=user.id,
        query_text="reimbursement cap",
        query_embedding=q_vec,
        embedding_model="gemini-embedding-001",
        embedding_dim=1536,
    )
    assert {h.document_name for h in post_hits} == {"current.pdf", "legacy.pdf"}

    # Second run is a strict no-op (idempotent)
    embedder.recorded_calls.clear()
    summary2 = ReembedService(repo=repo, embedder=embedder, settings=cfg).run()
    assert summary2.stale_versions_found == 0
    assert summary2.reembedded_versions == 0
    assert embedder.recorded_calls == []


def test_alembic_0002_offline_sql_upgrades_768_to_1536_and_rebuilds_hnsw():
    backend_dir = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(backend_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_dir / "alembic"))

    sql_buf = io.StringIO()
    alembic_cfg.output_buffer = sql_buf
    command.upgrade(alembic_cfg, "0001_initial_schema:0002_vector_1536_meta", sql=True)
    ddl = sql_buf.getvalue()

    assert "ADD COLUMN embedding_model VARCHAR(128)" in ddl
    assert "ADD COLUMN embedding_dim INTEGER" in ddl
    assert "ALTER TABLE document_chunks ALTER COLUMN embedding TYPE vector(1536) USING NULL" in ddl
    assert "DROP INDEX IF EXISTS ix_chunks_embedding_hnsw" in ddl
    assert "CREATE INDEX ix_chunks_embedding_hnsw ON document_chunks USING hnsw (embedding vector_cosine_ops)" in ddl
    assert "ix_chunks_embed_space" in ddl
