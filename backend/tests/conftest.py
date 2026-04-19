import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture(autouse=True)
def mock_settings_globally():
    """
    Automatically mock get_settings() for every test in the suite.
    Tests must never call real Settings() — that creates environment
    coupling and breaks on any machine without the exact .env file.
    """
    mock = MagicMock()
    mock.openai_api_key = "test-openai-key"
    mock.anthropic_api_key = "test-anthropic-key"
    mock.cohere_api_key = "test-cohere-key"
    mock.jwt_secret_key = "test-jwt-secret"
    mock.embedding_model = "text-embedding-3-large"

    with patch("app.ingestion.embedder.get_settings", return_value=mock):
        yield mock