from oramemvid.config import Settings
import pytest


def test_default_settings():
    s = Settings(oracle_password="test")
    assert s.oracle_dsn == "localhost:1523/FREEPDB1"
    assert s.oracle_user == "oramemvid"
    assert s.ollama_url == "http://localhost:11434"
    assert s.ollama_model == "qwen3.5:9b"
    assert s.embedding_provider in ("oracle_onnx", "ollama")
    assert s.onnx_model_name == "all_minilm_l6_v2"
    assert s.chunk_size == 512
    assert s.chunk_overlap == 50


def test_env_prefix(monkeypatch):
    monkeypatch.setenv("ORAMEMVID_ORACLE_DSN", "remotehost:1521/ORCLPDB1")
    monkeypatch.setenv("ORAMEMVID_ORACLE_PASSWORD", "secret")
    s = Settings()
    assert s.oracle_dsn == "remotehost:1521/ORCLPDB1"
    assert s.oracle_password == "secret"


def test_embedding_provider_validation():
    s = Settings(oracle_password="test", embedding_provider="ollama")
    assert s.embedding_provider == "ollama"


def test_chunk_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError, match="chunk_overlap"):
        Settings(oracle_password="test", chunk_size=10, chunk_overlap=10)


def test_upload_extension_set_normalizes_values():
    settings = Settings(
        oracle_password="test",
        allowed_upload_extensions=".TXT, .pdf",
    )
    assert settings.upload_extension_set == {".txt", ".pdf"}


def test_llm_provider_defaults_and_muse_settings():
    s = Settings(oracle_password="test")
    assert s.llm_provider == "ollama"
    assert s.muse_base_url == "http://127.0.0.1:8020/v1"
    assert s.muse_model == "muse-glimmer"
    assert s.muse_max_tokens == 4096
    muse = Settings(
        oracle_password="test",
        llm_provider="muse",
        muse_base_url="http://127.0.0.1:9000/v1",
        muse_model="other-name",
        muse_max_tokens=8192,
    )
    assert muse.llm_provider == "muse"
    assert muse.muse_base_url == "http://127.0.0.1:9000/v1"
    assert muse.muse_model == "other-name"
    assert muse.muse_max_tokens == 8192


def test_llm_provider_rejects_unknown_names():
    with pytest.raises(ValueError):
        Settings(oracle_password="test", llm_provider="unknown")


def test_muse_max_tokens_must_be_positive():
    with pytest.raises(ValueError, match="greater than 0"):
        Settings(oracle_password="test", muse_max_tokens=0)
