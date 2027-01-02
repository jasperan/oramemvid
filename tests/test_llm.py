import json
from unittest.mock import patch, MagicMock
import httpx
import pytest
from oramemvid.errors import LLMReplyError, ServiceUnavailableError
from oramemvid.llm import MuseLLM, OllamaLLM, get_llm_provider
from oramemvid.config import Settings

MOCK_EXTRACTION_RESPONSE = json.dumps([
    {"entity": "Python", "slot": "created_by", "value": "Guido van Rossum", "kind": "Fact", "confidence": 0.95},
    {"entity": "Python", "slot": "first_release", "value": "1991", "kind": "Event", "confidence": 0.90},
])


@patch("httpx.post")
def test_ollama_complete(mock_post):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"response": "Hello world"}
    mock_resp.raise_for_status = MagicMock()
    mock_post.return_value = mock_resp
    llm = OllamaLLM(ollama_url="http://localhost:11434", model="qwen3.5:9b")
    result = llm.complete("Say hello")
    assert result == "Hello world"


@patch("httpx.post")
def test_ollama_extract_memories(mock_post):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"response": MOCK_EXTRACTION_RESPONSE}
    mock_resp.raise_for_status = MagicMock()
    mock_post.return_value = mock_resp
    llm = OllamaLLM(ollama_url="http://localhost:11434", model="qwen3.5:9b")
    cards = llm.extract_memories("Python was created by Guido van Rossum in 1991.")
    assert len(cards) == 2
    assert cards[0]["entity"] == "Python"
    assert cards[0]["slot"] == "created_by"
    assert cards[0]["kind"] == "Fact"
    assert cards[1]["kind"] == "Event"


@patch("httpx.post")
def test_ollama_extract_memories_bad_json_returns_empty(mock_post):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"response": "not valid json ["}
    mock_resp.raise_for_status = MagicMock()
    mock_post.return_value = mock_resp
    llm = OllamaLLM(ollama_url="http://localhost:11434", model="qwen3.5:9b")
    cards = llm.extract_memories("some content")
    assert cards == []


def test_get_llm_provider():
    settings = Settings(oracle_password="test")
    provider = get_llm_provider(settings)
    assert isinstance(provider, OllamaLLM)


def _muse_response(content, reasoning="thinking it through", finish_reason="stop"):
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {
        "choices": [{
            "message": {"content": content, "reasoning_content": reasoning},
            "finish_reason": finish_reason,
        }],
    }
    return response


@patch("httpx.post")
def test_muse_complete_uses_the_configured_endpoint_and_settings(mock_post):
    mock_post.return_value = _muse_response("42")
    llm = MuseLLM(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer")
    assert llm.complete("What is 13+29?") == "42"
    args, kwargs = mock_post.call_args
    assert args[0] == "http://127.0.0.1:8020/v1/chat/completions"
    assert kwargs["timeout"] == 600.0
    assert kwargs["json"] == {
        "model": "muse-glimmer",
        "messages": [{"role": "user", "content": "What is 13+29?"}],
        "max_tokens": 4096,
        "reasoning_effort": "low",
        "stream": False,
    }


@patch("httpx.post")
def test_muse_extract_memories_reads_the_answer_not_the_reasoning(mock_post):
    mock_post.return_value = _muse_response(MOCK_EXTRACTION_RESPONSE)
    llm = MuseLLM(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer")
    cards = llm.extract_memories("Python was created by Guido van Rossum in 1991.")
    assert len(cards) == 2
    assert cards[0]["entity"] == "Python"
    assert cards[1]["kind"] == "Event"


@patch("httpx.post")
def test_muse_extract_memories_bad_json_returns_empty(mock_post):
    mock_post.return_value = _muse_response("not valid json [")
    llm = MuseLLM(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer")
    assert llm.extract_memories("some content") == []


@patch("httpx.post")
def test_muse_reply_cut_off_by_max_tokens_is_a_clear_error(mock_post):
    mock_post.return_value = _muse_response(None, finish_reason="length")
    llm = MuseLLM(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer", max_tokens=256)
    with pytest.raises(LLMReplyError, match="ORAMEMVID_MUSE_MAX_TOKENS"):
        llm.complete("a hard question")
    with pytest.raises(LLMReplyError, match="256"):
        llm.complete("a hard question")


@patch("httpx.post")
def test_muse_empty_answer_is_a_clear_error(mock_post):
    mock_post.return_value = _muse_response("")
    llm = MuseLLM(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer")
    with pytest.raises(LLMReplyError, match="empty answer"):
        llm.complete("hello")


@patch("httpx.post", side_effect=httpx.ConnectError("[Errno 111] Connection refused"))
def test_muse_unreachable_is_service_unavailable(mock_post):
    llm = MuseLLM(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer")
    with pytest.raises(ServiceUnavailableError, match="ORAMEMVID_MUSE_BASE_URL"):
        llm.complete("hello")


@patch("httpx.post")
def test_muse_http_error_names_the_status_and_body(mock_post):
    response = MagicMock()
    response.status_code = 400
    response.text = '{"error": {"code": "context_length_exceeded"}}'
    mock_post.return_value = response
    llm = MuseLLM(base_url="http://127.0.0.1:8020/v1", model="muse-glimmer")
    with pytest.raises(ServiceUnavailableError, match="context_length_exceeded"):
        llm.complete("too long")


def test_get_llm_provider_muse():
    settings = Settings(oracle_password="test", llm_provider="muse")
    provider = get_llm_provider(settings)
    assert isinstance(provider, MuseLLM)
    assert provider.base_url == "http://127.0.0.1:8020/v1"
    assert provider.model == "muse-glimmer"
    assert provider.max_tokens == 4096
