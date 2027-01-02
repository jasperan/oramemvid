"""Failures a caller can act on, told apart from bugs. Shared by the REST API and MCP server."""

import httpx
import oracledb

_CONNECTION_CODES = ("DPY-6", "DPY-1001", "DPY-1002", "DPY-4005", "DPY-4011")


class ServiceUnavailableError(RuntimeError):
    """The database or the configured LLM server cannot be reached."""


class LLMReplyError(RuntimeError):
    """The LLM answered without a usable reply."""


class TextTooLongError(ValueError):
    """A text does not fit the embedding model."""


def explain(exc: Exception) -> ServiceUnavailableError | LLMReplyError | TextTooLongError | None:
    """Translate a client library's error into one that says what to do, or None for a bug."""
    if isinstance(exc, (ServiceUnavailableError, LLMReplyError)):
        return exc
    if isinstance(exc, httpx.HTTPError):
        return ServiceUnavailableError(
            f"Ollama request failed: {exc}. "
            "Check that Ollama is running and that ORAMEMVID_OLLAMA_URL points to it."
        )
    error = exc.args[0] if exc.args else None
    code = getattr(error, "full_code", "")
    if getattr(error, "isrecoverable", False) or code.startswith(_CONNECTION_CODES):
        return ServiceUnavailableError(
            f"Oracle Database is unavailable: {str(error).splitlines()[0]} "
            "Check that it is running and that ORAMEMVID_ORACLE_DSN points to it."
        )
    if code == "ORA-54401" and "broadcast" in str(error):
        return TextTooLongError(
            "The text is longer than the embedding model accepts (512 tokens for all_minilm_l6_v2, "
            "often reached by 200 to 400 words). Lower ORAMEMVID_CHUNK_SIZE, or shorten the query."
        )
    return None
