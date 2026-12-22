import json
import pytest

from unittest.mock import patch, MagicMock
from urllib.error import URLError

from src.generation.ollama_client import OllamaClient


def test_generate_success():

    mock_response = MagicMock()

    mock_response.read.return_value = json.dumps({
        "response": "OPC UA enables interoperability."
    }).encode("utf-8")

    with patch(
        "src.generation.ollama_client.urlopen"
    ) as mock_urlopen:

        mock_urlopen.return_value.__enter__.return_value = (
            mock_response
        )

        client = OllamaClient()

        answer = client.generate("What is OPC UA?")

        assert answer == "OPC UA enables interoperability."


def test_empty_prompt():

    client = OllamaClient()

    with pytest.raises(ValueError):

        client.generate("   ")


def test_connection_error():

    with patch(
        "src.generation.ollama_client.urlopen",
        side_effect=URLError("Connection refused")
    ):

        client = OllamaClient()

        with pytest.raises(
            RuntimeError,
            match="Ollama request failed"
        ):

            client.generate("Test prompt")


def test_request_payload():

    mock_response = MagicMock()

    mock_response.read.return_value = json.dumps({
        "response": "Test answer"
    }).encode("utf-8")

    with patch(
        "src.generation.ollama_client.urlopen"
    ) as mock_urlopen:

        mock_urlopen.return_value.__enter__.return_value = (
            mock_response
        )

        client = OllamaClient(model="qwen3:8b")

        client.generate("Test prompt")

        request = mock_urlopen.call_args.args[0]

        payload = json.loads(
            request.data.decode("utf-8")
        )

        assert payload["model"] == "qwen3:8b"
        assert payload["prompt"] == "Test prompt"
        assert payload["stream"] is False
        assert payload["options"]["temperature"] == 0.1
        assert request.full_url == (
            "http://127.0.0.1:11434/api/generate"
        )
        assert request.get_method() == "POST"