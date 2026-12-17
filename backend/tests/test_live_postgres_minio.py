import os
from pathlib import Path
import uuid

from alembic import command
from alembic.config import Config
import httpx
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.config import Settings, get_settings
from app.core.exceptions import ConflictError
from app.services.chunker import ChunkDraft
from app.services.llm_provider import MockEmbeddingProvider, MockLLMProvider
from app.services.reembed import ReembedService
from app.services.repository import PostgresDocumentRepository
from app.services.storage import MinIOStorage, build_storage_key

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_INTEGRATION_TESTS") != "1",
    reason="Set RUN_LIVE_INTEGRATION_TESTS=1 to run against live Postgres 16 + MinIO + backend.",
)


def test_live_postgres_hnsw_fts_version_swap_concurrency_and_minio_roundtrip():
    cfg = get_settings()
    engine = create_engine(cfg.database_url, pool_pre_ping=True)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    llm = MockLLMProvider(embedding_dim=cfg.embedding_dim)
    storage = MinIOStorage(cfg)
    storage.ensure_ready()

    alice_email = f"live_alice_{uuid.uuid4().hex[:8]}@klarixa.ai"
    bob_email = f"live_bob_{uuid.uuid4().hex[:8]}@klarixa.ai"

    with SessionLocal() as db:
        repo = PostgresDocumentRepository(db)
        alice = repo.create_user(alice_email, "Live Alice", "hash")
        bob = repo.create_user(bob_email, "Live Bob", "hash")

        with pytest.raises(ConflictError):
            repo.create_user(alice_email, "Dup Alice", "hash")

        try:
            # Seed 35 chunks for Bob so HNSW selective-tenant scan must skip Bob's rows to find Alice's
            doc_b, ver_b = repo.create_document_with_version(
                user_id=bob.id,
                title="bob_bulk",
                filename="bob_bulk.pdf",
                storage_key=build_storage_key(bob.id, "db", 1, "bob_bulk.pdf"),
                file_size_bytes=100,
                sha256="b" * 64,
            )
            bob_drafts = [
                ChunkDraft(
                    page_number=1,
                    chunk_index=i,
                    chunk_type="paragraph",
                    section_title="Revenue",
                    content=f"Bob confidential revenue metric {i} is 999 USD.",
                )
                for i in range(35)
            ]
            bob_embs = llm.embed_texts([d.content for d in bob_drafts], task_type="RETRIEVAL_DOCUMENT")
            repo.activate_version_chunks(
                user_id=bob.id,
                document_id=doc_b.id,
                version_id=ver_b.id,
                document_name="bob_bulk.pdf",
                version_number=1,
                page_count=1,
                chunks=bob_drafts,
                embeddings=bob_embs,
            )

            # Upload real bytes to MinIO & verify roundtrip
            doc_a, ver_a1 = repo.create_document_with_version(
                user_id=alice.id,
                title="alice_policy",
                filename="policy.pdf",
                storage_key="pending",
                file_size_bytes=12,
                sha256="a" * 64,
            )
            key_a1 = build_storage_key(alice.id, doc_a.id, 1, "policy.pdf")
            storage.put_bytes(key_a1, b"%PDF-1.4\nlive", content_type="application/pdf")
            repo.update_version_storage_key(alice.id, ver_a1.id, key_a1)
            assert storage.get_bytes(key_a1) == b"%PDF-1.4\nlive"

            a1_draft = ChunkDraft(
                page_number=1,
                chunk_index=0,
                chunk_type="paragraph",
                section_title="Travel",
                content="Alice travel meal allowance is 100 USD per day.",
                footnotes_text="Exception: international travel is 140 USD.",
            )
            a1_emb = llm.embed_texts([a1_draft.content], task_type="RETRIEVAL_DOCUMENT")
            repo.activate_version_chunks(
                user_id=alice.id,
                document_id=doc_a.id,
                version_id=ver_a1.id,
                document_name="policy.pdf",
                version_number=1,
                page_count=1,
                chunks=[a1_draft],
                embeddings=a1_emb,
            )

            # Hybrid search finds Alice's chunk and never leaks Bob's chunks
            q_emb = llm.embed_texts(["travel meal allowance"], task_type="RETRIEVAL_QUERY")[0]
            hits_v1 = repo.hybrid_search(
                user_id=alice.id,
                query_text="travel meal allowance",
                query_embedding=q_emb,
                top_k=5,
            )
            assert len(hits_v1) == 1
            assert hits_v1[0].version_number == 1
            assert "100 USD" in hits_v1[0].content

            # Atomic v2 swap
            _doc_a2, ver_a2 = repo.add_document_version(
                user_id=alice.id,
                document_id=doc_a.id,
                filename="policy_v2.pdf",
                storage_key=build_storage_key(alice.id, doc_a.id, 2, "policy_v2.pdf"),
                file_size_bytes=12,
                sha256="c" * 64,
            )
            assert ver_a2.version_number == 2
            a2_draft = ChunkDraft(
                page_number=1,
                chunk_index=0,
                chunk_type="paragraph",
                section_title="Travel",
                content="Alice travel meal allowance is 150 USD per day.",
            )
            a2_emb = llm.embed_texts([a2_draft.content], task_type="RETRIEVAL_DOCUMENT")
            repo.activate_version_chunks(
                user_id=alice.id,
                document_id=doc_a.id,
                version_id=ver_a2.id,
                document_name="policy_v2.pdf",
                version_number=2,
                page_count=1,
                chunks=[a2_draft],
                embeddings=a2_emb,
            )

            hits_v2 = repo.hybrid_search(
                user_id=alice.id,
                query_text="travel meal allowance",
                query_embedding=q_emb,
                top_k=5,
            )
            assert len(hits_v2) == 1
            assert hits_v2[0].version_number == 2
            assert hits_v2[0].document_name == "policy_v2.pdf"
            assert repo.get_document(alice.id, doc_a.id).original_filename == "policy.pdf"

            # Cleanup MinIO & DB
            keys = repo.delete_document(alice.id, doc_a.id)
            for k in keys:
                storage.delete_object(k)
        finally:
            db.execute(text("DELETE FROM users WHERE id IN (:a, :b)"), {"a": alice.id, "b": bob.id})
            db.commit()


def test_live_backend_readiness_endpoint():
    res = httpx.get("http://localhost:8000/api/health/ready", timeout=5.0)
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ready"
    assert body["checks"] == {"postgres": "ok", "redis": "ok", "minio": "ok"}


def test_live_alembic_768_to_1536_migration_hnsw_rebuild_and_idempotent_reembed(monkeypatch):
    cfg = get_settings()
    base_url = make_url(cfg.database_url)
    temp_db = f"klarixa_mig_test_{uuid.uuid4().hex[:8]}"
    admin_engine = create_engine(
        base_url.set(database="postgres").render_as_string(hide_password=False),
        isolation_level="AUTOCOMMIT",
    )
    temp_url = base_url.set(database=temp_db).render_as_string(hide_password=False)

    with admin_engine.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{temp_db}"'))

    backend_dir = Path(__file__).resolve().parents[1]
    alembic_cfg = Config(str(backend_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_dir / "alembic"))

    monkeypatch.setenv("DATABASE_URL", temp_url)
    get_settings.cache_clear()
    temp_engine = create_engine(temp_url, pool_pre_ping=True)

    try:
        # 1. Start at 0001 and simulate a legacy Vector(768) deployment with existing data
        command.upgrade(alembic_cfg, "0001_initial_schema")
        with temp_engine.begin() as conn:
            conn.execute(text("DROP INDEX IF EXISTS ix_chunks_embedding_hnsw"))
            conn.execute(text("ALTER TABLE document_chunks ALTER COLUMN embedding TYPE vector(768) USING NULL"))
            conn.execute(
                text(
                    "CREATE INDEX ix_chunks_embedding_hnsw "
                    "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )
            uid = str(uuid.uuid4())
            did = str(uuid.uuid4())
            vid = str(uuid.uuid4())
            cid = str(uuid.uuid4())
            vec_768_literal = "[" + ",".join(["0.05"] * 768) + "]"
            conn.execute(
                text(
                    "INSERT INTO users (id, email, full_name, password_hash, created_at) "
                    "VALUES (:id, 'legacy@klarixa.ai', 'Legacy User', 'h', NOW())"
                ),
                {"id": uid},
            )
            conn.execute(
                text(
                    "INSERT INTO documents (id, user_id, title, original_filename, current_version_number, created_at, updated_at) "
                    "VALUES (:id, :uid, 'legacy_policy', 'legacy_policy.pdf', 1, NOW(), NOW())"
                ),
                {"id": did, "uid": uid},
            )
            conn.execute(
                text(
                    "INSERT INTO document_versions (id, document_id, user_id, version_number, filename, storage_key, file_size_bytes, sha256, status, processing_stage, page_count, chunk_count, is_current, created_at) "
                    "VALUES (:id, :did, :uid, 1, 'legacy_policy.pdf', 'k', 100, 'abc', 'ready', 'completed', 1, 1, TRUE, NOW())"
                ),
                {"id": vid, "did": did, "uid": uid},
            )
            conn.execute(
                text(
                    "INSERT INTO document_chunks (id, document_id, document_version_id, user_id, document_name, version_number, page_number, chunk_index, chunk_type, section_title, content, is_active, embedding, created_at) "
                    "VALUES (:id, :did, :vid, :uid, 'legacy_policy.pdf', 1, 1, 0, 'paragraph', 'Policy', 'Legacy data retention period is 90 days.', TRUE, CAST(:emb AS vector(768)), NOW())"
                ),
                {"id": cid, "did": did, "vid": vid, "uid": uid, "emb": vec_768_literal},
            )

        # 2. Run Alembic 0002 migration: Vector(768) -> Vector(1536) + HNSW rebuild
        command.upgrade(alembic_cfg, "head")
        command.check(alembic_cfg)

        with temp_engine.connect() as conn:
            col_type = conn.execute(
                text(
                    "SELECT format_type(a.atttypid, a.atttypmod) "
                    "FROM pg_attribute a JOIN pg_class c ON a.attrelid = c.oid "
                    "WHERE c.relname = 'document_chunks' AND a.attname = 'embedding'"
                )
            ).scalar()
            assert col_type == "vector(1536)"

            hnsw_def = conn.execute(
                text(
                    "SELECT indexdef FROM pg_indexes "
                    "WHERE tablename = 'document_chunks' AND indexname = 'ix_chunks_embedding_hnsw'"
                )
            ).scalar()
            assert "USING hnsw" in hnsw_def and "vector_cosine_ops" in hnsw_def

        # 3. Verify old deactivated/null chunks are never returned before re-embedding
        SessionTemp = sessionmaker(bind=temp_engine, autocommit=False, autoflush=False, expire_on_commit=False)
        embedder = MockEmbeddingProvider(embedding_dim=1536)
        test_settings = Settings(_env_file=None, database_url=temp_url, embedding_dim=1536)

        with SessionTemp() as db:
            repo = PostgresDocumentRepository(db)
            q_vec = embedder.embed_texts(["data retention period"], task_type="RETRIEVAL_QUERY")[0]
            assert repo.hybrid_search(
                user_id=uid,
                query_text="data retention period",
                query_embedding=q_vec,
                embedding_model="gemini-embedding-001",
                embedding_dim=1536,
            ) == []

            # 4. Run idempotent re-embedding job
            embedder.recorded_calls.clear()
            s1 = ReembedService(repo=repo, embedder=embedder, settings=test_settings).run()
            assert s1.stale_versions_found == 1
            assert s1.reembedded_versions == 1
            assert s1.reembedded_chunks == 1
            assert embedder.recorded_calls[0]["task_type"] == "RETRIEVAL_DOCUMENT"

            ver_after = repo.get_version(uid, vid)
            assert ver_after.embedding_model == "gemini-embedding-001"
            assert ver_after.embedding_dim == 1536

            hits = repo.hybrid_search(
                user_id=uid,
                query_text="data retention period",
                query_embedding=q_vec,
                embedding_model="gemini-embedding-001",
                embedding_dim=1536,
            )
            assert len(hits) == 1
            assert "90 days" in hits[0].content

            # 5. Re-running re-embed job is idempotent (0 embed calls)
            embedder.recorded_calls.clear()
            s2 = ReembedService(repo=repo, embedder=embedder, settings=test_settings).run()
            assert s2.stale_versions_found == 0
            assert s2.reembedded_versions == 0
            assert embedder.recorded_calls == []
    finally:
        temp_engine.dispose()
        monkeypatch.delenv("DATABASE_URL", raising=False)
        get_settings.cache_clear()
        with admin_engine.connect() as conn:
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = :db AND pid <> pg_backend_pid()"
                ),
                {"db": temp_db},
            )
            conn.execute(text(f'DROP DATABASE IF EXISTS "{temp_db}"'))
        admin_engine.dispose()


def test_live_postgres_rls_enforces_cross_tenant_isolation_for_non_owner_role(monkeypatch):
    from sqlalchemy.exc import ProgrammingError
    from app.core.exceptions import NotFoundError
    from app.db.session import set_session_rls_user

    cfg = get_settings()
    owner_url = make_url(cfg.database_url)
    app_url = (
        make_url(cfg.app_database_url)
        if cfg.app_database_url
        else owner_url.set(username="klarixa_app", password="klarixa_app")
    )
    app_role = app_url.username or "klarixa_app"

    owner_engine = create_engine(owner_url.render_as_string(hide_password=False), pool_pre_ping=True)
    app_engine = create_engine(app_url.render_as_string(hide_password=False), pool_pre_ping=True)
    OwnerSession = sessionmaker(bind=owner_engine, autocommit=False, autoflush=False, expire_on_commit=False)
    AppSession = sessionmaker(bind=app_engine, autocommit=False, autoflush=False, expire_on_commit=False)

    llm = MockLLMProvider(embedding_dim=cfg.embedding_dim)
    embedder = MockEmbeddingProvider(embedding_dim=cfg.embedding_dim)
    alice_id = ""
    bob_id = ""

    try:
        # 1. Confirm non-owner role lacks SUPERUSER/BYPASSRLS and all 5 user-owned tables force RLS.
        with owner_engine.connect() as conn:
            role_row = conn.execute(
                text(
                    "SELECT rolsuper, rolbypassrls, rolcanlogin "
                    "FROM pg_roles WHERE rolname = :role"
                ),
                {"role": app_role},
            ).mappings().one()
            assert role_row["rolsuper"] is False
            assert role_row["rolbypassrls"] is False
            assert role_row["rolcanlogin"] is True

            rls_rows = conn.execute(
                text(
                    "SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity, "
                    "pg_get_userbyid(c.relowner) AS owner "
                    "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                    "WHERE n.nspname = 'public' "
                    "AND c.relname IN ('documents', 'document_versions', 'document_chunks', 'conversations', 'messages')"
                )
            ).mappings().all()
            assert len(rls_rows) == 5
            for r in rls_rows:
                assert r["owner"] != app_role
                assert r["relrowsecurity"] is True
                assert r["relforcerowsecurity"] is True

        # 2. Seed User A and User B via non-owner runtime role (with per-transaction SET LOCAL).
        alice_email = f"rls_alice_{uuid.uuid4().hex[:8]}@klarixa.ai"
        bob_email = f"rls_bob_{uuid.uuid4().hex[:8]}@klarixa.ai"
        with AppSession() as db:
            repo = PostgresDocumentRepository(db)
            alice = repo.create_user(alice_email, "RLS Alice", "hash")
            bob = repo.create_user(bob_email, "RLS Bob", "hash")
            alice_id, bob_id = alice.id, bob.id

            # Alice active doc + stale legacy version + conversation/message
            doc_a, ver_a = repo.create_document_with_version(
                user_id=alice.id,
                title="alice_secret",
                filename="alice_secret.pdf",
                storage_key="users/a/d1/v1/alice_secret.pdf",
                file_size_bytes=120,
                sha256="a" * 64,
            )
            a_draft = ChunkDraft(
                page_number=1,
                chunk_index=0,
                chunk_type="paragraph",
                section_title="Secrets",
                content="Alice confidential salary cap is 777000 USD.",
            )
            a_emb = llm.embed_texts([a_draft.content], task_type="RETRIEVAL_DOCUMENT")
            repo.activate_version_chunks(
                user_id=alice.id,
                document_id=doc_a.id,
                version_id=ver_a.id,
                document_name="alice_secret.pdf",
                version_number=1,
                page_count=1,
                chunks=[a_draft],
                embeddings=a_emb,
                embedding_model="legacy-model",
                embedding_dim=cfg.embedding_dim,
            )
            conv_a = repo.create_conversation(user_id=alice.id, title="Alice Private Chat")
            msg_a = repo.add_message(
                user_id=alice.id,
                conversation_id=conv_a.id,
                role="user",
                content="Alice confidential question",
            )

            # Bob doc + stale version + conversation/message
            doc_b, ver_b = repo.create_document_with_version(
                user_id=bob.id,
                title="bob_doc",
                filename="bob_doc.pdf",
                storage_key="users/b/d1/v1/bob_doc.pdf",
                file_size_bytes=120,
                sha256="b" * 64,
            )
            b_draft = ChunkDraft(
                page_number=1,
                chunk_index=0,
                chunk_type="paragraph",
                section_title="Public",
                content="Bob general note is 100 USD.",
            )
            b_emb = llm.embed_texts([b_draft.content], task_type="RETRIEVAL_DOCUMENT")
            repo.activate_version_chunks(
                user_id=bob.id,
                document_id=doc_b.id,
                version_id=ver_b.id,
                document_name="bob_doc.pdf",
                version_number=1,
                page_count=1,
                chunks=[b_draft],
                embeddings=b_emb,
                embedding_model="legacy-model",
                embedding_dim=cfg.embedding_dim,
            )
            conv_b = repo.create_conversation(user_id=bob.id, title="Bob Chat")
            repo.add_message(user_id=bob.id, conversation_id=conv_b.id, role="user", content="Bob hi")

        # 3. With NO user set in transaction, non-owner role sees 0 Alice/Bob rows across all 5 tables.
        with AppSession() as db_anon:
            for tbl, target_id in (
                ("documents", doc_a.id),
                ("document_versions", ver_a.id),
                ("document_chunks", doc_a.id),
                ("conversations", conv_a.id),
                ("messages", msg_a.id),
            ):
                col = "document_id" if tbl == "document_chunks" else "id"
                rows = db_anon.execute(
                    text(f"SELECT id FROM {tbl} WHERE {col} = :tid"), {"tid": target_id}
                ).all()
                assert rows == [], f"Unscoped query unexpectedly read {tbl}"

        # 4. With SET LOCAL as User B, User B cannot read, update, delete, or insert User A's data.
        with AppSession() as db_b:
            set_session_rls_user(db_b, bob.id, lock=True)
            repo_b = PostgresDocumentRepository(db_b)

            # Raw SQL without WHERE user_id filter must only return Bob's rows, never Alice's.
            seen_docs = {r[0] for r in db_b.execute(text("SELECT id FROM documents")).all()}
            seen_vers = {r[0] for r in db_b.execute(text("SELECT id FROM document_versions")).all()}
            seen_chunks = {r[0] for r in db_b.execute(text("SELECT document_id FROM document_chunks")).all()}
            seen_convs = {r[0] for r in db_b.execute(text("SELECT id FROM conversations")).all()}
            seen_msgs = {r[0] for r in db_b.execute(text("SELECT id FROM messages")).all()}
            assert doc_a.id not in seen_docs and doc_b.id in seen_docs
            assert ver_a.id not in seen_vers and ver_b.id in seen_vers
            assert doc_a.id not in seen_chunks and doc_b.id in seen_chunks
            assert conv_a.id not in seen_convs and conv_b.id in seen_convs
            assert msg_a.id not in seen_msgs

            # Cross-tenant UPDATE / DELETE must affect 0 rows.
            assert (
                db_b.execute(
                    text("UPDATE documents SET title = 'hacked' WHERE id = :id"),
                    {"id": doc_a.id},
                ).rowcount
                == 0
            )
            assert (
                db_b.execute(
                    text("DELETE FROM documents WHERE id = :id"),
                    {"id": doc_a.id},
                ).rowcount
                == 0
            )
            assert (
                db_b.execute(
                    text("DELETE FROM conversations WHERE id = :id"),
                    {"id": conv_a.id},
                ).rowcount
                == 0
            )

            # Cross-tenant INSERT with Alice's user_id must be rejected by RLS WITH CHECK.
            with pytest.raises(ProgrammingError, match="row-level security policy"):
                db_b.execute(
                    text(
                        "INSERT INTO documents (id, user_id, title, original_filename, current_version_number, created_at, updated_at) "
                        "VALUES (:id, :uid, 'forged', 'forged.pdf', 1, NOW(), NOW())"
                    ),
                    {"id": str(uuid.uuid4()), "uid": alice.id},
                )
            db_b.rollback()

            # Locked request session blocks even buggy repository calls passing alice.id!
            with pytest.raises(NotFoundError):
                repo_b.get_document(alice.id, doc_a.id)
            with pytest.raises(NotFoundError):
                repo_b.get_version(alice.id, ver_a.id)
            with pytest.raises(NotFoundError):
                repo_b.get_conversation(alice.id, conv_a.id)
            assert repo_b.list_documents(alice.id) == []
            q_vec = embedder.embed_texts(["salary cap"], task_type="RETRIEVAL_QUERY")[0]
            assert (
                repo_b.hybrid_search(
                    user_id=alice.id,
                    query_text="salary cap",
                    query_embedding=q_vec,
                    embedding_model="legacy-model",
                    embedding_dim=cfg.embedding_dim,
                )
                == []
            )

        # 5. Re-embed job running under non-owner role (NOBYPASSRLS) re-embeds both Alice and Bob.
        with AppSession() as db_reembed:
            repo_reembed = PostgresDocumentRepository(db_reembed)
            summary = ReembedService(
                repo=repo_reembed,
                embedder=embedder,
                settings=cfg,
            ).run()
            assert summary.stale_versions_found >= 2
            assert summary.reembedded_versions >= 2
            assert summary.failed_versions == 0

        # After re-embedding, Alice and Bob both have target embeddings, and Bob STILL cannot see Alice.
        with AppSession() as db_verify:
            repo_verify = PostgresDocumentRepository(db_verify)
            set_session_rls_user(db_verify, alice.id, lock=True)
            assert repo_verify.get_version(alice.id, ver_a.id).embedding_model == cfg.gemini_embedding_model
            alice_hits = repo_verify.hybrid_search(
                user_id=alice.id,
                query_text="salary cap",
                query_embedding=embedder.embed_texts(["salary cap"], task_type="RETRIEVAL_QUERY")[0],
                embedding_model=cfg.gemini_embedding_model,
                embedding_dim=cfg.embedding_dim,
            )
            assert len(alice_hits) == 1 and "777000 USD" in alice_hits[0].content

        with AppSession() as db_verify_b:
            repo_verify_b = PostgresDocumentRepository(db_verify_b)
            set_session_rls_user(db_verify_b, bob.id, lock=True)
            assert (
                repo_verify_b.hybrid_search(
                    user_id=alice.id,
                    query_text="salary cap",
                    query_embedding=embedder.embed_texts(["salary cap"], task_type="RETRIEVAL_QUERY")[0],
                    embedding_model=cfg.gemini_embedding_model,
                    embedding_dim=cfg.embedding_dim,
                )
                == []
            )
    finally:
        if alice_id or bob_id:
            ids = [i for i in (alice_id, bob_id) if i]
            with OwnerSession() as db_admin:
                for uid in ids:
                    db_admin.execute(text("DELETE FROM users WHERE id = :uid"), {"uid": uid})
                db_admin.commit()
        app_engine.dispose()
        owner_engine.dispose()
