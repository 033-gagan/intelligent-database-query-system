from fastapi.testclient import TestClient
import pytest

from app.api.deps import (
    TaskDispatcher,
    get_llm_provider,
    get_question_cancel_store,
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
from app.services.ingestion import IngestionService
from app.services.llm_provider import MockLLMProvider
from app.services.qa_engine import InMemoryQuestionCancellationStore
from app.services.repository import InMemoryDocumentRepository
from app.services.storage import InMemoryStorage


class InlineTaskDispatcher(TaskDispatcher):
    """Executes ingestion synchronously inside offline tests."""

    def __init__(
        self,
        repo: InMemoryDocumentRepository,
        storage: InMemoryStorage,
        llm: MockLLMProvider,
    ) -> None:
        self.service = IngestionService(repo=repo, storage=storage, llm=llm, settings=get_settings())
        self.fail_silently = True

    def enqueue_document_processing(self, version_id: str, user_id: str) -> None:
        try:
            self.service.process_version(user_id=user_id, version_id=version_id)
        except Exception:
            if not self.fail_silently:
                raise


@pytest.fixture
def repo() -> InMemoryDocumentRepository:
    return InMemoryDocumentRepository()


@pytest.fixture
def storage() -> InMemoryStorage:
    return InMemoryStorage()


@pytest.fixture
def llm() -> MockLLMProvider:
    return MockLLMProvider(embedding_dim=get_settings().embedding_dim)


@pytest.fixture
def dispatcher(
    repo: InMemoryDocumentRepository,
    storage: InMemoryStorage,
    llm: MockLLMProvider,
) -> InlineTaskDispatcher:
    return InlineTaskDispatcher(repo=repo, storage=storage, llm=llm)


@pytest.fixture
def client(
    repo: InMemoryDocumentRepository,
    storage: InMemoryStorage,
    llm: MockLLMProvider,
    dispatcher: InlineTaskDispatcher,
) -> TestClient:
    limiter = InMemoryRateLimiter()
    revocation_store = InMemoryTokenRevocationStore()
    cancel_store = InMemoryQuestionCancellationStore()
    app = create_app(init_infrastructure=False)
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_llm_provider] = lambda: llm
    app.dependency_overrides[get_task_dispatcher] = lambda: dispatcher
    app.dependency_overrides[get_rate_limiter] = lambda: limiter
    app.dependency_overrides[get_token_revocation_store] = lambda: revocation_store
    app.dependency_overrides[get_question_cancel_store] = lambda: cancel_store
    return TestClient(app)


def register_and_get_headers(client: TestClient, email: str, full_name: str = "Test User") -> dict[str, str]:
    res = client.post(
        "/api/auth/register",
        json={"email": email, "full_name": full_name, "password": "secretPassword123"},
    )
    assert res.status_code == 201, res.text
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
