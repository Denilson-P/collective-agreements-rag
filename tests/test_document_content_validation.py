"""Domain validation regression tests for collective agreement uploads."""

from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.adapters.minio_storage import MinIOStorageAdapter
from app.adapters.qdrant_vector_store import QdrantVectorStoreAdapter
from app.main import app
from app.rag.document_validator import CollectiveAgreementValidator
from app.routes.document_router.controller import DocumentUploadController
from app.routes.document_router.route import get_document_controller
from app.routes.document_router.service import DocumentUploadService

VALID_AGREEMENT = (
    "CONVENÇÃO COLETIVA DE TRABALHO 2025/2026\n"
    "O sindicato dos trabalhadores e o sindicato patronal acordam.\n"
    "CLÁUSULA PRIMEIRA - VIGÊNCIA: de janeiro a dezembro.\n"
    "CLÁUSULA SEGUNDA - Seguro de vida para empregados."
)
VALID_AMENDMENT = (
    "TERMO ADITIVO À CONVENÇÃO COLETIVA DE TRABALHO\n"
    "SINDICATO dos trabalhadores e sindicato patronal.\n"
    "CLÁUSULA PRIMEIRA - VIGÊNCIA e reajuste salarial."
)


@pytest.mark.parametrize(
    "document", [VALID_AGREEMENT, VALID_AMENDMENT, VALID_AGREEMENT.lower()]
)
def test_validator_accepts_collective_instruments(document: str) -> None:
    """Accept meaningful conventions and amendments despite accents/case."""
    CollectiveAgreementValidator().validate(document)


@pytest.mark.parametrize(
    "document",
    [
        "pnputil /add-driver Intel chipset. Powershell install.exe DISM.",
        "Currículo profissional: experiência com sindicato e empresa.",
        "Uma convenção coletiva de trabalho foi discutida na notícia.",
        "A empresa oferece salário e benefícios aos trabalhadores.",
    ],
)
def test_validator_rejects_non_documentary_content(document: str) -> None:
    """Reject technical scripts, résumés, and superficial keyword matches."""
    with pytest.raises(ValueError):
        CollectiveAgreementValidator().validate(document)


@pytest.fixture
def uploaded_client(tmp_path: Path):
    """Create an HTTP client with the real validator and mocked infrastructure."""
    storage = MagicMock(spec=MinIOStorageAdapter)
    storage.file_exists.return_value = False
    vectors = MagicMock(spec=QdrantVectorStoreAdapter)
    vectors.has_content_hash.return_value = False
    service = DocumentUploadService(
        documents_dir=tmp_path / "uploads",
        storage=storage,
        vector_store=vectors,
    )
    app.dependency_overrides[get_document_controller] = lambda: (
        DocumentUploadController(service)
    )
    try:
        with TestClient(app) as client:
            yield client, storage, vectors, tmp_path / "uploads"
    finally:
        app.dependency_overrides.clear()


def test_invalid_single_upload_is_rejected_before_storage(uploaded_client) -> None:
    """Do not retain unrelated files in MinIO, Qdrant, or local storage."""
    client, storage, vectors, directory = uploaded_client
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "Install.txt",
                BytesIO(b"DISM and pnputil driver installation"),
                "text/plain",
            ),
        },
    )
    assert response.status_code == 400
    assert not (directory / "Install.txt").exists()
    storage.upload_file.assert_not_called()
    vectors.add_documents.assert_not_called()


def test_valid_single_upload_is_indexed(uploaded_client) -> None:
    """Preserve indexing of legitimate conventions."""
    client, storage, vectors, directory = uploaded_client
    response = client.post(
        "/documents/upload",
        files={
            "file": ("convencao.txt", BytesIO(VALID_AGREEMENT.encode()), "text/plain"),
        },
    )
    assert response.status_code == 201
    assert response.json()["status"] == "indexed"
    assert (directory / "convencao.txt").exists()
    storage.upload_file.assert_called_once()
    vectors.add_documents.assert_called_once()


def test_batch_reports_invalid_without_blocking_valid(uploaded_client) -> None:
    """A rejected résumé must not prevent a valid agreement from indexing."""
    client, storage, vectors, directory = uploaded_client
    response = client.post(
        "/documents/upload/batch",
        files=[
            (
                "files",
                (
                    "Curriculo.txt",
                    BytesIO(b"Curriculo profissional e experiencia"),
                    "text/plain",
                ),
            ),
            ("files", ("Install.txt", BytesIO(b"pnputil /add-driver"), "text/plain")),
            (
                "files",
                ("convencao.txt", BytesIO(VALID_AGREEMENT.encode()), "text/plain"),
            ),
        ],
    )
    assert response.status_code == 200
    result = response.json()
    assert (result["indexed"], result["failed"]) == (1, 2)
    assert [item["status"] for item in result["results"]] == [
        "failed",
        "failed",
        "indexed",
    ]
    assert not (directory / "Curriculo.txt").exists()
    assert not (directory / "Install.txt").exists()
    assert (directory / "convencao.txt").exists()
    vectors.add_documents.assert_called_once()
    storage.upload_file.assert_called_once()
