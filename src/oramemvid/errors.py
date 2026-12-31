"""Driver errors that mean the database is down, told apart from a statement that failed."""

import oracledb

_CONNECTION_CODES = ("DPY-6", "DPY-1001", "DPY-1002", "DPY-4005", "DPY-4011")


def database_unavailable(exc: BaseException) -> str | None:
    """Return a message when ``exc`` means the database cannot be reached, else None."""
    if not isinstance(exc, oracledb.Error) or not exc.args:
        return None
    error = exc.args[0]
    code = getattr(error, "full_code", "")
    if not (getattr(error, "isrecoverable", False) or code.startswith(_CONNECTION_CODES)):
        return None
    reason = str(error).splitlines()[0]
    return (
        f"Oracle Database is unavailable: {reason} "
        "Check that it is running and that ORAMEMVID_ORACLE_DSN points to it."
    )
