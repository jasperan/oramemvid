"""Reading history: what happened, what one URI held, what changed, and whether it is intact."""

from itertools import groupby

import oracledb

from oramemvid.frames import refresh_document_totals
from oramemvid.ledger import (
    CARD_COLUMNS,
    COMMIT_COLUMNS,
    FRAME_COLUMNS,
    GENESIS_CHECKSUM,
    card_checksum,
    commit_checksum,
    frame_checksum,
    lock_head,
    open_cursor,
    parse_commit_seq,
    parse_time_bound,
    resolve_point,
    sha256_text,
    transaction,
    write_commit,
)
from oramemvid.versions import AT_URI, current_frames, tombstones

_PREVIEW = "DBMS_LOB.SUBSTR(p.content, 200, 1)"


def resolve_as_of(conn: oracledb.Connection, as_of: int | str | None) -> int | None:
    """The commit_seq that ``as_of`` means, or None for the present.

    Digits are a commit number, anything else an ISO date or datetime. A time without a zone is
    UTC, and a plain date includes that whole day. 0, or a time before the first commit, is the
    empty memory. Raises ValueError for anything else.
    """
    return resolve_point(conn, as_of).commit_seq


def _commit_bound(value: int | str | None, name: str, *, is_end: bool) -> tuple[str, dict]:
    if value is None:
        return "", {}
    seq = parse_commit_seq(value)
    if seq is not None:
        return f" AND c.commit_seq {'<=' if is_end else '>='} :{name}", {name: seq}
    op, at = parse_time_bound(value, is_end=is_end)
    return f" AND c.committed_at {op} :{name}", {name: at}


def get_timeline(
    conn: oracledb.Connection,
    since: int | str | None = None,
    until: int | str | None = None,
    uri: str | None = None,
    limit: int = 50,
    reverse: bool = False,
) -> list[dict]:
    """List commits in order with the frames and cards they wrote.

    ``since`` and ``until`` are inclusive and take a commit number or an ISO time. With ``uri``,
    only commits that touched it are listed, with only its frames. The preview of a tombstone is
    the text it removed.
    """
    since_sql, since_binds = _commit_bound(since, "since", is_end=False)
    until_sql, until_binds = _commit_bound(until, "until", is_end=True)
    uri_binds = {"uri": uri} if uri is not None else {}
    uri_sql = f" AND EXISTS (SELECT 1 FROM frames f WHERE f.commit_seq = c.commit_seq AND {AT_URI})"
    cursor = open_cursor(conn)
    cursor.execute(
        f"""
        SELECT c.commit_seq, c.committed_at, c.kind, c.checksum FROM commits c
        WHERE 1 = 1{since_sql}{until_sql}{uri_sql if uri_binds else ''}
        ORDER BY c.commit_seq {'DESC' if reverse else 'ASC'}
        FETCH FIRST :lim ROWS ONLY
        """,
        {**since_binds, **until_binds, **uri_binds, "lim": limit},
    )
    commits = {
        seq: {
            "commit_seq": seq, "committed_at": at.isoformat(), "kind": kind, "checksum": checksum,
            "frames": [], "cards": [],
        }
        for seq, at, kind, checksum in cursor.fetchall()
    }
    if not commits:
        return []

    span = {"low": min(commits), "high": max(commits)}
    cursor.execute(
        f"""
        SELECT f.commit_seq, f.frame_id, f.uri, f.title, f.op, f.supersedes, {_PREVIEW}
        FROM frames f
        LEFT JOIN frames old ON old.frame_id = f.supersedes
        LEFT JOIN payloads p ON p.payload_id = NVL(f.payload_id, old.payload_id)
        WHERE f.commit_seq BETWEEN :low AND :high{f' AND {AT_URI}' if uri_binds else ''}
        ORDER BY f.frame_id
        """,
        {**span, **uri_binds},
    )
    for seq, *frame in cursor:
        if seq in commits:
            names = ("frame_id", "uri", "title", "op", "supersedes", "preview")
            commits[seq]["frames"].append(dict(zip(names, frame)))
    cursor.execute(
        """
        SELECT m.commit_seq, m.card_id, m.entity, m.slot, m.kind, m.op, m.supersedes,
               DBMS_LOB.SUBSTR(NVL(m.card_value, old.card_value), 200, 1)
        FROM memory_cards m LEFT JOIN memory_cards old ON old.card_id = m.supersedes
        WHERE m.commit_seq BETWEEN :low AND :high ORDER BY m.card_id
        """,
        span,
    )
    for seq, *card in cursor:
        if seq in commits:
            names = ("card_id", "entity", "slot", "kind", "op", "supersedes", "preview")
            commits[seq]["cards"].append(dict(zip(names, card)))
    return list(commits.values())


def get_history(conn: oracledb.Connection, uri: str) -> list[dict]:
    """The versions of one URI, oldest first, ending with a tombstone when it was deleted.

    ``content_hash`` is that of the text for a single chunk, and of the chunk hashes for more, so
    two versions with the same text have the same hash.
    """
    cursor = open_cursor(conn)
    cursor.execute(
        f"""
        SELECT f.commit_seq, c.committed_at, f.op, f.frame_id, f.title, f.content_hash, {_PREVIEW},
               p.purge_seq
        FROM frames f
        JOIN commits c ON c.commit_seq = f.commit_seq
        LEFT JOIN frames old ON old.frame_id = f.supersedes
        LEFT JOIN payloads p ON p.payload_id = NVL(f.payload_id, old.payload_id)
        WHERE {AT_URI}
        ORDER BY f.commit_seq, f.op, f.frame_id
        """,
        {"uri": uri},
    )
    versions = []
    for _, rows in groupby(cursor.fetchall(), key=lambda row: row[0]):
        # 'put' sorts before 'tombstone': surplus chunks of a shrunk document are not a version.
        rows = list(rows)
        seq, committed_at, op, _, title, _, preview, _ = rows[0]
        rows = [row for row in rows if row[2] == op]
        hashes = [row[5] for row in rows if row[5]]
        versions.append({
            "commit_seq": seq, "committed_at": committed_at.isoformat(), "op": op, "title": title,
            "frame_ids": [row[3] for row in rows],
            "content_hash": hashes[0] if len(hashes) == 1 else sha256_text("\n".join(hashes)) if hashes else None,
            "preview": preview, "purged": any(row[7] is not None for row in rows),
        })
    return versions


def diff(conn: oracledb.Connection, from_seq: int | str, to_seq: int | str) -> dict:
    """Compare memory at two points. What came and went in between is not a difference."""
    old, new = resolve_as_of(conn, from_seq), resolve_as_of(conn, to_seq)
    if old is None or new is None:
        raise ValueError("diff needs two points in time")
    cursor = open_cursor(conn)
    cursor.execute(
        """
        SELECT source_uri, title, frame_id, was_there FROM (
            SELECT f.source_uri, f.title, f.frame_id, f.chunk_index,
                   CASE WHEN f.commit_seq <= :old AND NVL(nx.commit_seq, :old + 1) > :old THEN 1 ELSE 0 END was_there,
                   CASE WHEN f.commit_seq <= :new AND NVL(nx.commit_seq, :new + 1) > :new THEN 1 ELSE 0 END is_there
            FROM frames f LEFT JOIN frames nx ON nx.supersedes = f.frame_id
            WHERE f.op = 'put'
        )
        WHERE was_there <> is_there
        ORDER BY source_uri, chunk_index, frame_id
        """,
        {"old": old, "new": new},
    )
    result = {"from": old, "to": new, "added": [], "superseded": [], "removed": []}
    for uri, rows in groupby(cursor.fetchall(), key=lambda row: row[0]):
        rows = list(rows)
        gone = [row[2] for row in rows if row[3]]
        come = [row[2] for row in rows if not row[3]]
        if gone and come:
            result["superseded"].append({"uri": uri, "old_frame_ids": gone, "new_frame_ids": come})
        else:
            result["added" if come else "removed"].append(
                {"uri": uri, "title": rows[0][1], "frame_ids": come or gone},
            )
    return result


# --- Integrity ---


def _check_payloads(cursor: oracledb.Cursor) -> tuple[int, int, dict[int, str]]:
    cursor.execute("SELECT payload_id, content_hash, content, purge_seq FROM payloads ORDER BY payload_id")
    checked, purged, broken = 0, 0, {}
    for payload_id, content_hash, content, purge_seq in cursor:
        if purge_seq is not None:
            purged += 1
            if content is not None:
                broken[payload_id] = "is marked as purged but still has text"
            continue
        checked += 1
        if content is None or sha256_text(content) != content_hash:
            broken[payload_id] = "does not match its content hash"
    return checked, purged, broken


def _rows_by_commit(cursor: oracledb.Cursor, query: str, names: tuple[str, ...], until: int):
    """Group rows ordered by commit. Returns a function that gives the rows of the next commit."""
    cursor.execute(query, {"until": until})
    groups = groupby((dict(zip(names, row)) for row in cursor), key=lambda row: row["commit_seq"])
    pending = next(groups, None)

    def take(commit_seq: int) -> list[dict]:
        nonlocal pending
        if pending is None or pending[0] > commit_seq:
            return []
        rows = list(pending[1])
        pending = next(groups, None)
        return rows

    return take


def verify(conn: oracledb.Connection) -> dict:
    """Recompute every payload hash, row checksum and commit checksum.

    ``first_error`` names the first broken link in commit order. Purged payloads are counted, not
    errors, as long as a purge commit accounts for them. ``head`` is the newest commit: keep its
    checksum elsewhere to prove later that history was not rewritten whole.

    This covers the content, metadata and order of memory. It does not cover what is derived from
    the text: the embedding, and the number of parts it was computed from.
    """
    head_cursor = open_cursor(conn)
    head_cursor.execute("""
        SELECT commit_seq, checksum, GREATEST(
            commit_seq, (SELECT NVL(MAX(commit_seq), 0) FROM commits),
            (SELECT NVL(MAX(commit_seq), 0) FROM frames),
            (SELECT NVL(MAX(commit_seq), 0) FROM memory_cards)
        ) FROM timeline_head
    """)
    head_seq, head_checksum, last_seq = head_cursor.fetchone()
    payloads_checked, purged, broken = _check_payloads(open_cursor(conn))
    result = {
        "ok": False, "commits_checked": 0, "frames_checked": 0, "cards_checked": 0,
        "payloads_checked": payloads_checked, "purged": purged, "first_error": None,
        "head": {"commit_seq": head_seq, "checksum": head_checksum},
    }

    def fail(reason: str, **where) -> dict:
        result["first_error"] = {**where, "reason": reason}
        return result

    frame_names = (*FRAME_COLUMNS, "checksum", "payload_hash")
    take_frames = _rows_by_commit(open_cursor(conn), f"""
        SELECT {', '.join(f'f.{name}' for name in frame_names[:-1])}, p.content_hash
        FROM frames f LEFT JOIN payloads p ON p.payload_id = f.payload_id
        WHERE f.commit_seq <= :until ORDER BY f.commit_seq, f.frame_id
    """, frame_names, head_seq)
    card_names = (*CARD_COLUMNS, "checksum", "card_value", "purge_seq")
    take_cards = _rows_by_commit(open_cursor(conn), f"""
        SELECT {', '.join(f'c.{name}' for name in card_names[:-1])}, p.purge_seq
        FROM memory_cards c
        LEFT JOIN frames f ON f.frame_id = c.source_frame_id
        LEFT JOIN payloads p ON p.payload_id = f.payload_id
        WHERE c.commit_seq <= :until ORDER BY c.commit_seq, c.card_id
    """, card_names, head_seq)

    commit_cursor = open_cursor(conn)
    commit_cursor.execute(
        f"SELECT {', '.join(COMMIT_COLUMNS)} FROM commits WHERE commit_seq <= :until ORDER BY commit_seq",
        {"until": head_seq},
    )
    previous = {"commit_seq": 0, "checksum": GENESIS_CHECKSUM}
    for row in commit_cursor:
        commit = dict(zip(COMMIT_COLUMNS, row))
        seq = commit["commit_seq"]
        if seq != previous["commit_seq"] + 1:
            return fail("commit is missing", commit_seq=previous["commit_seq"] + 1)
        if commit["prev_checksum"] != previous["checksum"]:
            return fail("does not follow the commit before it", commit_seq=seq)
        frames, cards = take_frames(seq), take_cards(seq)
        for frame in frames:
            where = {"commit_seq": seq, "frame_id": frame["frame_id"]}
            if frame_checksum(frame) != frame["checksum"]:
                return fail("frame does not match its checksum", **where)
            if frame["payload_hash"] != frame["content_hash"]:
                return fail("frame does not match its payload", **where)
            if frame["payload_id"] in broken:
                return fail(f"payload {frame['payload_id']} {broken[frame['payload_id']]}", **where)
        for card in cards:
            where = {"commit_seq": seq, "card_id": card["card_id"]}
            if card_checksum(card) != card["checksum"]:
                return fail("card does not match its checksum", **where)
            erased = card["card_value"] is None and card["purge_seq"] is not None
            value_hash = sha256_text(card["card_value"]) if card["card_value"] else None
            if value_hash != card["value_hash"] and not erased:
                return fail("card does not match its value hash", **where)
        checksum = commit_checksum(
            commit, [f["checksum"] for f in frames], [c["checksum"] for c in cards],
        )
        if checksum != commit["checksum"]:
            return fail("commit does not match its checksum", commit_seq=seq)
        result["commits_checked"] += 1
        result["frames_checked"] += len(frames)
        result["cards_checked"] += len(cards)
        previous = commit

    if (previous["commit_seq"], previous["checksum"]) != (head_seq, head_checksum):
        return fail("the newest commit is not the head of the timeline", commit_seq=head_seq)
    if last_seq != head_seq:
        return fail("rows were added past the head of the timeline", commit_seq=last_seq)
    for payload_id, reason in broken.items():
        return fail(f"payload {payload_id} {reason}", payload_id=payload_id)
    head_cursor.execute("""
        SELECT MIN(p.payload_id) FROM payloads p
        LEFT JOIN commits c
            ON c.commit_seq = p.purge_seq AND c.kind = 'purge' AND c.subject = p.content_hash
        WHERE p.purge_seq IS NOT NULL AND c.commit_seq IS NULL
    """)
    (unexplained,) = head_cursor.fetchone()
    if unexplained is not None:
        return fail(f"payload {unexplained} was erased without a purge commit", payload_id=unexplained)
    result["ok"] = True
    return result


def purge_frame(conn: oracledb.Connection, frame_id: int) -> bool:
    """Erase a frame's text and embedding for good, at every point in time.

    A text is stored once, so every frame that holds it is purged; the ones still current get a
    tombstone. The values of memory cards extracted from it go too. Headers, titles, URIs and
    checksums stay. Returns False when there is nothing to erase.
    """
    cursor = open_cursor(conn)
    with transaction(conn):
        head = lock_head(cursor)
        cursor.execute(
            "SELECT p.payload_id, p.content_hash FROM frames f "
            "JOIN payloads p ON p.payload_id = f.payload_id "
            "WHERE f.frame_id = :id AND p.purge_seq IS NULL",
            {"id": frame_id},
        )
        row = cursor.fetchone()
        if row is None:
            return False
        payload_id, content_hash = row
        closed = current_frames(cursor, "f.payload_id = :payload_id", payload_id=payload_id)
        seq = write_commit(
            cursor, head, "purge", tombstones(cursor, head, closed), subject=content_hash,
        )
        refresh_document_totals(cursor, closed)
        cursor.execute(
            "UPDATE payloads SET content = NULL, embedding = NULL, purge_seq = :seq "
            "WHERE payload_id = :id",
            {"seq": seq, "id": payload_id},
        )
        cursor.execute(
            "UPDATE memory_cards SET card_value = NULL WHERE card_value IS NOT NULL "
            "AND source_frame_id IN (SELECT frame_id FROM frames WHERE payload_id = :id)",
            {"id": payload_id},
        )
    _erase_index_words(cursor)
    return True


def _erase_index_words(cursor: oracledb.Cursor) -> None:
    """Oracle Text keeps the words of an erased row in its token table until a full optimize."""
    cursor.execute("SELECT COUNT(*) FROM user_indexes WHERE index_name = 'PAYLOADS_CONTENT_IDX'")
    if cursor.fetchone()[0]:
        cursor.execute("BEGIN CTX_DDL.OPTIMIZE_INDEX('PAYLOADS_CONTENT_IDX', 'FULL'); END;")
