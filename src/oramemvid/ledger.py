"""The commit chain: who writes next, what gets checksummed, and what is visible when.

Every change to memory is one commit. A writer locks the single row of ``timeline_head``, so
``commit_seq`` follows the real commit order, and each commit's checksum covers the one before it.
"""

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal

import oracledb

GENESIS_CHECKSUM = "0" * 64
UTC_NOW = "CAST(SYS_EXTRACT_UTC(SYSTIMESTAMP) AS TIMESTAMP)"
_TICK = timedelta(microseconds=1)
_BEGINNING = datetime(1, 1, 1)
_INSERT_BATCH = 500

FRAME_COLUMNS = (
    "frame_id", "commit_seq", "uri", "title", "tags", "source_uri", "chunk_index", "doc_id",
    "payload_id", "content_hash", "supersedes", "op", "created_at",
)
CARD_COLUMNS = (
    "card_id", "commit_seq", "entity", "slot", "kind", "value_hash", "source_frame_id",
    "confidence", "expires_at", "supersedes", "op", "created_at",
)
COMMIT_COLUMNS = (
    "commit_seq", "committed_at", "kind", "frame_count", "card_count", "subject", "prev_checksum",
    "checksum",
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _as_text(cursor, metadata):
    if metadata.type_code is oracledb.DB_TYPE_CLOB:
        return cursor.var(oracledb.DB_TYPE_LONG, arraysize=cursor.arraysize)
    return None


def _as_timestamp(cursor, value, arraysize):
    if isinstance(value, datetime):
        return cursor.var(oracledb.DB_TYPE_TIMESTAMP, arraysize=arraysize)
    return None


def open_cursor(conn: oracledb.Connection) -> oracledb.Cursor:
    """A cursor that reads CLOBs as strings and binds datetimes whole.

    By default the driver binds a datetime as DATE, which drops the fraction of a second.
    """
    cursor = conn.cursor()
    cursor.outputtypehandler = _as_text
    cursor.inputtypehandler = _as_timestamp
    return cursor


# --- Checksums ---


def _checksum(label: str, values) -> str:
    def plain(value):
        if isinstance(value, datetime):
            return value.isoformat(timespec="microseconds")
        if isinstance(value, float | Decimal):
            return str(Decimal(str(value)).normalize())
        return value

    return sha256_text(json.dumps([label, *(plain(v) for v in values)], separators=(",", ":")))


def frame_checksum(frame: dict) -> str:
    return _checksum("frame/1", (frame[name] for name in FRAME_COLUMNS))


def card_checksum(card: dict) -> str:
    return _checksum("card/1", (card[name] for name in CARD_COLUMNS))


def commit_checksum(commit: dict, frame_checksums: list[str], card_checksums: list[str]) -> str:
    header = (commit[name] for name in COMMIT_COLUMNS if name != "checksum")
    return _checksum("commit/1", (*header, frame_checksums, card_checksums))


# --- Writing ---


@contextmanager
def transaction(conn: oracledb.Connection, commit: bool = True):
    """Commit at the end and roll back on error, so a failed writer never keeps the head locked.

    With ``commit`` False the caller owns the transaction and does both.
    """
    try:
        yield
    except BaseException:
        if commit:
            conn.rollback()
        raise
    if commit:
        conn.commit()


@dataclass(frozen=True)
class Head:
    """The newest commit, and the time a commit following it gets."""

    commit_seq: int
    checksum: str
    next_at: datetime


def lock_head(cursor: oracledb.Cursor) -> Head:
    """Wait for the turn to write. The lock is held until the transaction ends.

    Commit times always move forward, even when the clock does not, so a time names one commit.
    """
    cursor.execute(
        f"SELECT commit_seq, checksum, committed_at, {UTC_NOW} FROM timeline_head FOR UPDATE"
    )
    seq, checksum, last_at, now = cursor.fetchone()
    return Head(int(seq), checksum, max(now, last_at + _TICK) if last_at else now)


def next_ids(cursor: oracledb.Cursor, sequence: str, count: int) -> list[int]:
    if count == 0:
        return []
    cursor.execute(
        f"SELECT {sequence}.NEXTVAL FROM dual CONNECT BY LEVEL <= :count", {"count": count},
    )
    return sorted(int(row[0]) for row in cursor.fetchall())


def seal_commit(
    head: Head, kind: str, frames: list[dict] = (), cards: list[dict] = (),
    subject: str | None = None, at: datetime | None = None,
) -> dict:
    """Number and checksum the rows of one commit. Fills ``commit_seq`` and ``checksum`` in place."""
    commit = {
        "commit_seq": head.commit_seq + 1, "committed_at": at or head.next_at, "kind": kind,
        "frame_count": len(frames), "card_count": len(cards), "subject": subject,
        "prev_checksum": head.checksum,
    }
    for rows, checksum in ((frames, frame_checksum), (cards, card_checksum)):
        for row in rows:
            row["commit_seq"] = commit["commit_seq"]
            row["checksum"] = checksum(row)
    commit["checksum"] = commit_checksum(
        commit, [f["checksum"] for f in frames], [c["checksum"] for c in cards],
    )
    return commit


def insert_rows(
    cursor: oracledb.Cursor, table: str, columns: tuple[str, ...], rows: list[dict],
) -> None:
    for start in range(0, len(rows), _INSERT_BATCH):
        cursor.setinputsizes(**{
            name: oracledb.DB_TYPE_TIMESTAMP for name in columns if name.endswith("_at")
        })
        cursor.executemany(
            f"INSERT INTO {table} ({', '.join(columns)}) "
            f"VALUES ({', '.join(f':{name}' for name in columns)})",
            [{name: row[name] for name in columns} for row in rows[start:start + _INSERT_BATCH]],
        )


def store_commits(
    cursor: oracledb.Cursor, commits: list[dict], frames: list[dict] = (), cards: list[dict] = (),
) -> None:
    """Insert sealed commits with their rows and move the head to the last one."""
    insert_rows(cursor, "commits", COMMIT_COLUMNS, commits)
    insert_rows(cursor, "frames", (*FRAME_COLUMNS, "checksum"), frames)
    insert_rows(cursor, "memory_cards", (*CARD_COLUMNS, "card_value", "checksum"), cards)
    last = commits[-1]
    cursor.execute(
        "UPDATE timeline_head SET commit_seq = :seq, checksum = :checksum, committed_at = :at",
        {"seq": last["commit_seq"], "checksum": last["checksum"], "at": last["committed_at"]},
    )


def write_commit(
    cursor: oracledb.Cursor, head: Head, kind: str, frames: list[dict] = (),
    cards: list[dict] = (), subject: str | None = None,
) -> int:
    commit = seal_commit(head, kind, frames, cards, subject)
    store_commits(cursor, [commit], frames, cards)
    return commit["commit_seq"]


# --- Reading at a point in time ---


@dataclass(frozen=True)
class Point:
    """A place on the timeline. ``commit_seq`` None is the present."""

    commit_seq: int | None = None
    at: datetime | None = None

    @property
    def binds(self) -> dict:
        return {} if self.commit_seq is None else {"as_of": self.commit_seq}

    @property
    def clock(self) -> tuple[str, dict]:
        """SQL for the time at which expiry is judged, and its bind variables."""
        return (UTC_NOW, {}) if self.at is None else (":at_time", {"at_time": self.at})


def parse_time_bound(value: str, *, is_end: bool) -> tuple[str, datetime]:
    raw = value.strip()
    try:
        parsed_date = date.fromisoformat(raw)
        if is_end:
            return "<", datetime.combine(parsed_date + timedelta(days=1), time.min)
        return ">=", datetime.combine(parsed_date, time.min)
    except OverflowError as exc:
        raise ValueError(f"{value!r} is out of range") from exc
    except ValueError:
        pass

    try:
        parsed_dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed_dt.tzinfo is not None:
            parsed_dt = parsed_dt.astimezone(timezone.utc).replace(tzinfo=None)
    except (ValueError, OverflowError) as exc:
        raise ValueError(
            f"{value!r} is not a valid time: use an ISO date or datetime, such as "
            "2026-05-03 or 2026-05-03T12:30:00Z"
        ) from exc
    return ("<=" if is_end else ">="), parsed_dt


def parse_commit_seq(value: int | str) -> int | None:
    """The commit number that ``value`` names, or None when it has to be read as a time."""
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        return int(value) if len(value) <= 38 else 10**38
    if isinstance(value, str):
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{value!r} is not a commit number")
    return value


def resolve_point(conn: oracledb.Connection, as_of: int | str | None) -> Point:
    if as_of is None:
        return Point()
    cursor = open_cursor(conn)
    seq = parse_commit_seq(as_of)
    if seq is None:
        try:
            op, until = parse_time_bound(as_of, is_end=True)
        except ValueError as exc:
            raise ValueError(
                f"as_of {as_of!r} is not a commit number, an ISO date or an ISO datetime"
            ) from exc
        cursor.execute(
            f"SELECT NVL(MAX(commit_seq), 0), {UTC_NOW} FROM commits WHERE committed_at {op} :until",
            {"until": until},
        )
        found, now = cursor.fetchone()
        return Point(int(found), min(until, now))
    if seq == 0:
        return Point(0, _BEGINNING)
    cursor.execute("SELECT commit_seq FROM timeline_head")
    if seq > cursor.fetchone()[0]:
        raise ValueError(f"Commit {as_of} does not exist")
    cursor.execute("SELECT committed_at FROM commits WHERE commit_seq = :seq", {"seq": seq})
    return Point(seq, cursor.fetchone()[0])


def _open_at(table: str, key: str, alias: str, point: Point) -> str:
    successor = f"SELECT 1 FROM {table} nx WHERE nx.supersedes = {alias}.{key}"
    if point.commit_seq is None:
        return f"{alias}.op = 'put' AND NOT EXISTS ({successor})"
    return (
        f"{alias}.op = 'put' AND {alias}.commit_seq <= :as_of "
        f"AND NOT EXISTS ({successor} AND nx.commit_seq <= :as_of)"
    )


def frame_visible(alias: str, point: Point) -> str:
    """SQL condition: the frame was current at the point. Needs ``point.binds``."""
    return _open_at("frames", "frame_id", alias, point)


def card_visible(alias: str, point: Point) -> str:
    """SQL condition: the card was known at the point. Needs ``point.binds``.

    A card taken from a frame lasts as long as the frame's text is current somewhere, so a
    revised document takes its outdated facts with it and an unchanged chunk keeps them.
    """
    return (
        f"{_open_at('memory_cards', 'card_id', alias, point)} "
        f"AND ({alias}.source_frame_id IS NULL OR EXISTS ("
        "SELECT 1 FROM frames src JOIN frames holder ON holder.payload_id = src.payload_id "
        f"WHERE src.frame_id = {alias}.source_frame_id AND {frame_visible('holder', point)}))"
    )
