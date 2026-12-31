from datetime import UTC
from decimal import ROUND_HALF_UP, Decimal

import oracledb

from oramemvid.ledger import (
    Head,
    Point,
    card_visible,
    frame_visible,
    lock_head,
    next_ids,
    open_cursor,
    resolve_point,
    sha256_text,
    transaction,
    write_commit,
)

VALID_KINDS = {"Fact", "Preference", "Event", "Profile", "Relationship", "Goal"}


def _new_card(
    entity: str, slot: str, value: str, kind: str, confidence: float | None = 1.0, expires_at=None,
) -> dict:
    """Validate a card and give its values the form in which Oracle will return them."""
    if kind not in VALID_KINDS:
        raise ValueError(f"Invalid kind '{kind}'. Must be one of: {VALID_KINDS}")
    value = str(value)
    if not value:
        raise ValueError("A memory card needs a value")
    if expires_at is not None and expires_at.tzinfo is not None:
        expires_at = expires_at.astimezone(UTC).replace(tzinfo=None)
    if confidence is not None:
        confidence = Decimal(str(confidence)).quantize(Decimal("0.01"), ROUND_HALF_UP)
    return {
        "entity": entity, "slot": slot, "card_value": value, "value_hash": sha256_text(value),
        "kind": kind, "confidence": confidence, "expires_at": expires_at, "supersedes": None,
        "op": "put", "source_frame_id": None,
    }


def cards_from_llm(llm, content: str) -> list[dict]:
    """Extract memory cards from text via the LLM, without storing them.

    Applies the defaulting policy for untrusted LLM output in one place.
    """
    if llm is None:
        return []
    return [
        _new_card(
            entity=card.get("entity", "unknown"),
            slot=card.get("slot", "unknown"),
            value=card["value"],
            kind=card.get("kind", "Fact"),
            confidence=card.get("confidence", 1.0),
        )
        for card in llm.extract_memories(content)
        if card.get("value") not in (None, "")
    ]


def number_cards(cursor: oracledb.Cursor, head: Head, cards: list[dict]) -> list[dict]:
    """Give new cards their ids and date, ready to be written in the commit after ``head``."""
    ids = next_ids(cursor, "memory_cards_seq", len(cards))
    return [{**card, "card_id": i, "created_at": head.next_at} for i, card in zip(ids, cards)]


def _remember(
    conn: oracledb.Connection, cards: list[dict], source_frame_id: int | None, commit: bool,
) -> list[int]:
    if not cards:
        return []
    cursor = open_cursor(conn)
    with transaction(conn, commit):
        head = lock_head(cursor)
        if source_frame_id is not None:
            cursor.execute(
                f"SELECT COUNT(*) FROM frames f WHERE f.frame_id = :id AND {frame_visible('f', Point())}",
                {"id": source_frame_id},
            )
            if not cursor.fetchone()[0]:
                raise ValueError(f"Frame {source_frame_id} is not current, so it cannot back a new card")
        cards = number_cards(
            cursor, head, [{**card, "source_frame_id": source_frame_id} for card in cards],
        )
        write_commit(cursor, head, "remember", cards=cards)
    return [card["card_id"] for card in cards]


def create_memory_card(
    conn: oracledb.Connection,
    entity: str, slot: str, value: str, kind: str,
    source_frame_id: int | None = None,
    confidence: float = 1.0, expires_at=None,
    commit: bool = True,
) -> int:
    card = _new_card(entity, slot, value, kind, confidence, expires_at)
    return _remember(conn, [card], source_frame_id, commit)[0]


def create_cards_from_llm(
    conn: oracledb.Connection,
    llm,
    content: str,
    frame_id: int | None,
    *,
    commit: bool = True,
) -> list[int]:
    """Extract memory cards from text via the LLM and store them as one commit.

    Returns the ids of the created cards. When ``commit`` is False the caller
    owns the transaction.
    """
    return _remember(conn, cards_from_llm(llm, content), frame_id, commit)


_CARD_SQL = """
    c.card_id, c.entity, c.slot, c.card_value, c.kind, c.source_frame_id, c.confidence,
    c.created_at, c.expires_at, c.commit_seq
"""


def _card(row) -> dict:
    return {
        "card_id": row[0], "entity": row[1], "slot": row[2], "value": row[3],
        "kind": row[4], "source_frame_id": row[5],
        "confidence": float(row[6]) if row[6] is not None else None,
        "created_at": row[7].isoformat() if row[7] else None,
        "expires_at": row[8].isoformat() if row[8] else None,
        "commit_seq": row[9],
    }


def get_memory_card(
    conn: oracledb.Connection, card_id: int, as_of: int | str | None = None,
) -> dict | None:
    point = resolve_point(conn, as_of)
    cursor = open_cursor(conn)
    cursor.execute(
        f"SELECT {_CARD_SQL} FROM memory_cards c WHERE c.card_id = :id AND {card_visible('c', point)}",
        {"id": card_id, **point.binds},
    )
    row = cursor.fetchone()
    return _card(row) if row else None


def _card_filter_sql(
    point: Point,
    entity: str | None,
    kind: str | None,
    source_frame_id: int | None,
    include_expired: bool,
) -> tuple[str, dict]:
    """Build the WHERE clause shared by card queries."""
    conditions = [card_visible("c", point)]
    params: dict = dict(point.binds)
    if entity is not None:
        conditions.append("c.entity = :entity")
        params["entity"] = entity
    if kind is not None:
        conditions.append("c.kind = :kind")
        params["kind"] = kind
    if source_frame_id is not None:
        conditions.append("c.source_frame_id = :frame_id")
        params["frame_id"] = source_frame_id
    if not include_expired:
        clock, clock_binds = point.clock
        conditions.append(f"(c.expires_at IS NULL OR c.expires_at > {clock})")
        params.update(clock_binds)
    return " AND ".join(conditions), params


def list_memory_cards(
    conn: oracledb.Connection, entity: str | None = None,
    kind: str | None = None, source_frame_id: int | None = None,
    limit: int = 50, offset: int = 0,
    include_expired: bool = True,
    as_of: int | str | None = None,
) -> list[dict]:
    """List the cards known now, or at ``as_of``. Expiry is judged at that time."""
    where, params = _card_filter_sql(
        resolve_point(conn, as_of), entity, kind, source_frame_id, include_expired,
    )
    cursor = open_cursor(conn)
    cursor.execute(f"""
        SELECT {_CARD_SQL}
        FROM memory_cards c WHERE {where}
        ORDER BY c.card_id
        OFFSET :off ROWS FETCH NEXT :lim ROWS ONLY
    """, {**params, "off": offset, "lim": limit})
    return [_card(row) for row in cursor.fetchall()]


def count_memory_cards(
    conn: oracledb.Connection,
    entity: str | None = None,
    include_expired: bool = True,
    as_of: int | str | None = None,
) -> int:
    """Count memory cards, optionally excluding expired ones."""
    where, params = _card_filter_sql(resolve_point(conn, as_of), entity, None, None, include_expired)
    cursor = open_cursor(conn)
    cursor.execute(f"SELECT COUNT(*) FROM memory_cards c WHERE {where}", params)
    return int(cursor.fetchone()[0])


def _forget(conn: oracledb.Connection, kind: str, condition: str, binds_at) -> int:
    """Close the current cards that match with tombstones, in one commit. Returns how many."""
    cursor = open_cursor(conn)
    with transaction(conn):
        head = lock_head(cursor)
        cursor.execute(
            f"SELECT c.card_id, c.entity, c.slot, c.kind FROM memory_cards c "
            f"WHERE {condition} AND {card_visible('c', Point())} ORDER BY c.card_id",
            binds_at(head),
        )
        closed = cursor.fetchall()
        if closed:
            write_commit(cursor, head, kind, cards=number_cards(cursor, head, [
                {
                    "entity": entity, "slot": slot, "kind": card_kind, "card_value": None,
                    "value_hash": None, "confidence": None, "expires_at": None,
                    "source_frame_id": None, "supersedes": card_id, "op": "tombstone",
                }
                for card_id, entity, slot, card_kind in closed
            ]))
    return len(closed)


def delete_expired_cards(conn: oracledb.Connection) -> int:
    """Take all expired memory cards out of current memory, returning the number removed."""
    return _forget(conn, "expire", "c.expires_at <= :now", lambda head: {"now": head.next_at})


def delete_memory_card(conn: oracledb.Connection, card_id: int) -> bool:
    return _forget(conn, "forget", "c.card_id = :id", lambda _head: {"id": card_id}) > 0
