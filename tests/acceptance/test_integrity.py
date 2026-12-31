"""What stops history from being changed, what notices when it is, and what purge erases.

Table and column names are read from the data dictionary, so these tests cover whatever the
schema stores and do not depend on how it is laid out.
"""

import oracledb
import pytest

from oramemvid.frames import create_frame, delete_frame, get_frame
from oramemvid.ingest import ingest_text
from oramemvid.memory_cards import create_memory_card, delete_memory_card
from oramemvid.timeline import get_timeline, purge_frame, verify

from .support import (
    MODES, BracketLLM, WordEmbedding, commits, expected, found, frames, head, stored,
)

pytestmark = pytest.mark.oracle

_NOT_HISTORY = {"SCHEMA_VERSION", "DOCUMENTS"}
_DERIVED = ("EMBEDDING", "EMBEDDING_PARTS")


def _tables(conn) -> list[str]:
    cursor = conn.cursor()
    cursor.execute("""
        SELECT table_name FROM user_tables
        WHERE secondary = 'N' AND nested = 'NO' AND temporary = 'N' AND iot_name IS NULL
          AND table_name NOT LIKE 'DR$%' AND table_name NOT LIKE 'VECTOR$%'
        ORDER BY table_name
    """)
    return [name for (name,) in cursor.fetchall() if name not in _NOT_HISTORY]


def _history_tables(conn) -> list[str]:
    """Tables with more than one row. A single-row head pointer has to move."""
    cursor = conn.cursor()
    return [
        name for name in _tables(conn)
        if cursor.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0] > 1
    ]


def _columns(conn, table: str) -> list[tuple[str, str]]:
    cursor = conn.cursor()
    cursor.execute(
        "SELECT column_name, data_type FROM user_tab_cols WHERE table_name = :name "
        "AND virtual_column = 'NO' AND hidden_column = 'NO' ORDER BY column_id",
        {"name": table},
    )
    return cursor.fetchall()


def _populate(conn) -> None:
    provider, llm = WordEmbedding(), BracketLLM()
    ingest_text(conn, "[ada city Lisbon]", "t://ada", provider, llm=llm, title="Ada")
    ingest_text(conn, "one two three four five six", "t://long", provider, chunk_size=2, chunk_overlap=0)
    ingest_text(conn, "[ada city Porto]", "t://ada", provider, llm=llm, title="Ada again")
    gone = create_frame(conn, "t://gone", "soon gone", provider, title="Gone", tags={"team": "red"})
    create_frame(conn, "t://tagged", "tagged text", provider, title="Tagged", tags={"team": "blue"})
    delete_frame(conn, gone)
    keep = create_memory_card(conn, "bob", "city", "Madrid", "Fact", confidence=0.5)
    delete_memory_card(conn, keep)
    create_memory_card(conn, "bob", "city", "Seville", "Goal", confidence=0.7)
    ingest_text(conn, "the last word", "t://last", provider)


@pytest.fixture
def history(private_schema):
    with private_schema.connect() as conn:
        _populate(conn)
        assert verify(conn)["ok"]
        yield conn


@pytest.fixture
def unguarded(private_schema, history):
    """The same history for an owner who disabled the triggers and rebuilt immutable tables as plain ones."""
    cursor = history.cursor()
    for table in _tables(history):
        cursor.execute(f'ALTER TABLE "{table}" DISABLE ALL TRIGGERS')
    cursor.execute(
        "SELECT table_name, constraint_name FROM user_constraints "
        "WHERE constraint_type = 'R' AND status = 'ENABLED'"
    )
    own = set(_tables(history))
    for table, constraint in [row for row in cursor.fetchall() if row[0] in own]:
        cursor.execute(f'ALTER TABLE "{table}" DISABLE CONSTRAINT "{constraint}"')
    for view in ("user_immutable_tables", "user_blockchain_tables"):
        cursor.execute(f"SELECT table_name FROM {view}")
        for (table,) in cursor.fetchall():
            cursor.execute(f'CREATE TABLE plain_copy AS SELECT * FROM "{table}"')
            cursor.execute(f'DROP TABLE "{table}" CASCADE CONSTRAINTS PURGE')
            cursor.execute(f'ALTER TABLE plain_copy RENAME TO "{table}"')
    with private_schema.new_session() as conn:
        assert verify(conn)["ok"], verify(conn)
        yield conn


def _accepted(conn, statement: str, **binds) -> bool:
    cursor = conn.cursor()
    try:
        cursor.execute(statement, binds)
    except oracledb.DatabaseError:
        return False
    return cursor.rowcount > 0


def _forgeries(column: str, data_type: str, table: str) -> list[str]:
    another = f'(SELECT MAX(o."{column}") FROM "{table}" o WHERE o."{column}" <> t."{column}")'
    if data_type == "NUMBER":
        return [f'NVL("{column}", 0) + 0.25', f'NVL("{column}", 0) + 1000000', another, "NULL"]
    if data_type.startswith("TIMESTAMP") or data_type == "DATE":
        return [f"NVL(\"{column}\", SYSTIMESTAMP) + INTERVAL '1' HOUR"]
    if data_type in ("CLOB", "NCLOB"):
        return ["'forged'"]
    if data_type == "JSON":
        return ["""JSON('{"forged": "yes"}')"""]
    if data_type in ("RAW", "BLOB"):
        return ["HEXTORAW('00')"]
    return [another, "'forged'", "'f'", "NULL"]


def test_verify_counts_what_it_checked(history):
    result = verify(history)
    assert result["commits_checked"] == len(commits(history))
    assert result["frames_checked"] == sum(len(c["frames"]) for c in commits(history))
    assert result["payloads_checked"] >= 8
    assert result["purged"] == 0
    assert result["first_error"] is None


def test_open_sessions_read_the_same_after_routine_maintenance(private_schema, history):
    """Oracle gathers statistics by itself, which makes open sessions parse their queries again."""
    def read():
        listed = frames(history, "t://")
        return listed, [get_frame(history, f["frame_id"]) for f in listed], verify(history)

    before = read()
    assert read() == before
    with private_schema.new_session() as other:
        other.cursor().execute(
            "BEGIN DBMS_STATS.GATHER_SCHEMA_STATS(user, no_invalidate => FALSE); END;"
        )
    assert read() == before


def test_the_database_refuses_direct_changes(history):
    tables = _history_tables(history)
    assert len(tables) >= 4, f"commits, frames, payloads and cards expected, found {tables}"
    allowed = []
    for table in tables:
        for column, _ in _columns(history, table):
            if _accepted(history, f'UPDATE "{table}" SET "{column}" = "{column}" WHERE ROWNUM = 1'):
                allowed.append(f"UPDATE {table}.{column}")
            history.rollback()
        if _accepted(history, f'DELETE FROM "{table}" WHERE ROWNUM = 1'):
            allowed.append(f"DELETE {table}")
        history.rollback()
    assert not allowed


def test_verify_notices_every_changed_value(unguarded):
    """Verify covers what was remembered: content, metadata and order. Derived data has its own test."""
    missed = []
    for table in _history_tables(unguarded):
        for column, data_type in _columns(unguarded, table):
            if column in _DERIVED:
                continue
            for end in ("MIN", "MAX"):
                for forged in _forgeries(column, data_type, table):
                    changed = _accepted(
                        unguarded,
                        f'UPDATE "{table}" t SET "{column}" = {forged} '
                        f'WHERE ROWID = (SELECT {end}(ROWID) FROM "{table}" WHERE "{column}" IS NOT NULL)',
                    )
                    result = verify(unguarded) if changed else None
                    unguarded.rollback()
                    if result:
                        if result["ok"] or not result["first_error"]:
                            missed.append(f"{table}.{column} = {forged} ({end})")
                        break
    assert not missed
    assert verify(unguarded)["ok"]


def test_changing_derived_data_changes_nothing_that_was_remembered(unguarded):
    """Embeddings can be computed again from the content, so they are outside what verify covers."""
    def remembered():
        ids = [f["frame_id"] for c in commits(unguarded) for f in c["frames"]]
        return commits(unguarded), [get_frame(unguarded, frame_id) for frame_id in ids], verify(unguarded)

    before = remembered()
    assert before[-1]["ok"]
    for change in (
        "embedding = (SELECT o.embedding FROM payloads o ORDER BY o.payload_id DESC FETCH FIRST 1 ROW ONLY)",
        "embedding_parts = embedding_parts + 1",
    ):
        assert _accepted(
            unguarded,
            f"UPDATE payloads SET {change} WHERE payload_id = (SELECT MIN(payload_id) FROM payloads)",
        ), change
        assert remembered() == before, change
        unguarded.rollback()


def test_verify_notices_removed_rows(unguarded):
    missed = []
    for table in _history_tables(unguarded):
        for end in ("MIN", "MAX"):
            if _accepted(
                unguarded, f'DELETE FROM "{table}" WHERE ROWID = (SELECT {end}(ROWID) FROM "{table}")',
            ) and verify(unguarded)["ok"]:
                missed.append(f"{table} ({end})")
            unguarded.rollback()
    assert not missed


def test_verify_notices_a_cut_off_tail(unguarded):
    """Removing the newest commit whole leaves a chain that is valid but too short."""
    latest = head(unguarded)
    removed = 0
    for table in _history_tables(unguarded):
        if "COMMIT_SEQ" in dict(_columns(unguarded, table)):
            removed += _accepted(unguarded, f'DELETE FROM "{table}" WHERE commit_seq = :seq', seq=latest)
    result = verify(unguarded) if removed else {"ok": False}
    unguarded.rollback()
    assert not result["ok"]


def test_verify_notices_a_row_slipped_into_an_old_commit(unguarded):
    cursor = unguarded.cursor()
    missed, tried = [], 0
    for table in _history_tables(unguarded):
        columns = dict(_columns(unguarded, table))
        if "COMMIT_SEQ" not in columns:
            continue
        cursor.execute(
            "SELECT cc.column_name FROM user_constraints c JOIN user_cons_columns cc "
            "ON cc.constraint_name = c.constraint_name "
            "WHERE c.constraint_type = 'P' AND c.table_name = :name", {"name": table},
        )
        key = {name for (name,) in cursor.fetchall()} or {next(iter(columns))}
        cursor.execute(
            "SELECT column_name FROM user_tab_identity_cols WHERE table_name = :name "
            "AND generation_type = 'ALWAYS'", {"name": table},
        )
        generated = {name for (name,) in cursor.fetchall()}
        names = [name for name in columns if name not in generated]
        values = [f'"{n}" + 1000000' if n in key and columns[n] == "NUMBER" else f'"{n}"' for n in names]
        quoted = ", ".join(f'"{n}"' for n in names)
        if _accepted(
            unguarded,
            f'INSERT INTO "{table}" ({quoted}) SELECT {", ".join(values)} FROM "{table}" '
            f'WHERE ROWID = (SELECT MIN(ROWID) FROM "{table}")',
        ):
            tried += 1
            if verify(unguarded)["ok"]:
                missed.append(table)
        unguarded.rollback()
    assert not missed


def test_verify_notices_a_commit_inserted_past_the_head(history):
    """No guard has to be turned off for this one: append-only tables accept an INSERT."""
    def copy(table: str, where: str, **changes) -> bool:
        names = [name for name, _ in _columns(history, table)]
        values = [changes.get(name, f'"{name}"') for name in names]
        quoted = ", ".join(f'"{name}"' for name in names)
        return _accepted(
            history, f'INSERT INTO "{table}" ({quoted}) SELECT {", ".join(values)} FROM "{table}" WHERE {where}',
        )

    latest, last = head(history), frames(history, "t://last")[0]["frame_id"]
    copied = copy(
        "COMMITS", f"commit_seq = {latest}",
        COMMIT_SEQ=str(latest + 1), COMMITTED_AT="committed_at + INTERVAL '1' SECOND",
    ) and copy(
        "FRAMES", f"frame_id = {last}", FRAME_ID="1000000", COMMIT_SEQ=str(latest + 1),
        URI="'t://forged'", SOURCE_URI="'t://forged'", SUPERSEDES="NULL",
    )
    assert copied, "the forged rows no longer fit the schema, so this test proves nothing"
    visible = [f["uri"] for f in frames(history, "t://forged")]
    result = verify(history)
    history.rollback()
    assert not result["ok"], f"forged and visible now: {visible}"


def test_verify_reports_the_first_broken_link(unguarded):
    """With two broken places the report names the earlier one."""
    def break_commit(commit_seq: int) -> bool:
        return _accepted(
            unguarded, "UPDATE frames SET title = 'forged' WHERE commit_seq = :seq", seq=commit_seq,
        )

    seqs = [c["commit_seq"] for c in commits(unguarded) if any(f["op"] == "put" for f in c["frames"])]
    errors = []
    for broken in ([seqs[1]], [seqs[-1]], [seqs[-1], seqs[1]]):
        assert all(break_commit(seq) for seq in broken)
        errors.append(verify(unguarded)["first_error"])
        unguarded.rollback()
    early, late, both = errors
    assert early and late and early != late
    assert both == early


def _places_holding(conn, word: str) -> list[str]:
    """Every stored column, Oracle Text index tables included, that still holds the word."""
    cursor = conn.cursor()
    cursor.execute("""
        SELECT c.table_name, c.column_name, c.data_type
        FROM user_tab_cols c JOIN user_tables t ON t.table_name = c.table_name
        WHERE c.data_type IN ('VARCHAR2', 'CHAR', 'CLOB', 'JSON') AND c.hidden_column = 'NO'
          AND c.virtual_column = 'NO' AND t.temporary = 'N'
    """)
    places = []
    for table, column, data_type in cursor.fetchall():
        value = f'JSON_SERIALIZE("{column}")' if data_type == "JSON" else f'"{column}"'
        cursor.execute(f'SELECT COUNT(*) FROM "{table}" WHERE INSTR(LOWER({value}), :word) > 0', {"word": word})
        if cursor.fetchone()[0]:
            places.append(f"{table}.{column}")
    return places


def test_purge_erases_the_text_and_keeps_the_proof(private_schema):
    provider, word = WordEmbedding(), "xylophonesecret"
    with private_schema.connect() as conn:
        frame_id = ingest_text(conn, f"the code is {word}", "t://secret", provider)["frame_ids"][0]
        ingest_text(conn, "an innocent note", "t://note", provider)
        assert delete_frame(conn, frame_id)
        header = get_frame(conn, frame_id)
        assert word in header["content"]
        assert _places_holding(conn, word)

        assert purge_frame(conn, frame_id) is True
        purged = get_frame(conn, frame_id)
        assert purged["status"] == "purged"
        assert not purged["content"]
        for name in ("uri", "title", "commit_seq", "checksum", "content_hash", "created_at", "supersedes"):
            assert purged[name] == header[name], name
        assert word not in str(get_timeline(conn, limit=1000))
        for mode in MODES:
            for as_of in (None, header["commit_seq"]):
                rows = found(conn, mode, word, provider, "t://secret", as_of=as_of)
                assert not any(content for _, content in rows)
        result = verify(conn)
        assert result["ok"], result
        assert result["purged"] == 1
        assert purge_frame(conn, 10**15) is False
        assert _places_holding(conn, word) == []


def test_purge_of_a_current_frame_removes_it_from_the_present(private_schema):
    provider = WordEmbedding()
    with private_schema.connect() as conn:
        frame_id = ingest_text(conn, "current secret", "t://secret", provider)["frame_ids"][0]
        ingest_text(conn, "an innocent note", "t://note", provider)
        assert purge_frame(conn, frame_id)
        for mode in MODES:
            assert set(found(conn, mode, "secret note", provider, "t://secret")) == set()
        assert verify(conn)["ok"]


def test_the_same_text_can_be_stored_again_after_a_purge(private_schema):
    provider, text = WordEmbedding(), "once purged text"
    with private_schema.connect() as conn:
        first = ingest_text(conn, text, "t://a", provider)["frame_ids"][0]
        delete_frame(conn, first)
        assert purge_frame(conn, first)
        second = ingest_text(conn, text, "t://a", provider)["frame_ids"][0]
        assert get_frame(conn, second)["content"] == text
        assert get_frame(conn, second)["status"] == "current"
        for mode in MODES:
            assert set(found(conn, mode, text, provider, "t://")) == {("t://a", text)}, mode
        assert verify(conn)["ok"]


def test_purging_text_that_another_uri_shares_never_leaves_a_blank_current_frame(private_schema):
    """The contract does not say if a shared payload goes. Whichever it is, reads must agree."""
    provider, text = WordEmbedding(), "shared secret text"
    with private_schema.connect() as conn:
        one, two = (
            ingest_text(conn, text, uri, provider)["frame_ids"][0] for uri in ("t://one", "t://two")
        )
        ingest_text(conn, "an innocent note", "t://note", provider)
        assert purge_frame(conn, one)
        assert get_frame(conn, one)["status"] == "purged"
        assert not get_frame(conn, one)["content"]
        other = get_frame(conn, two)
        if other["status"] == "current":
            assert other["content"] == text
        else:
            assert (other["status"], other["content"] or None) == ("purged", None)
        for mode in MODES:
            assert all(content for _, content in found(conn, mode, text, provider, "t://"))
        assert "t://one" not in {f["uri"] for f in frames(conn, "t://")}
        assert verify(conn)["ok"]


def test_tombstones_keep_the_deleted_text_readable_by_id(private_schema):
    provider = WordEmbedding()
    with private_schema.connect() as conn:
        first = ingest_text(conn, "kept for the record", "t://a", provider)
        delete_frame(conn, first["frame_ids"][0])
        assert get_frame(conn, first["frame_ids"][0])["content"] == "kept for the record"
        assert not stored(conn, "t://")
        assert stored(conn, "t://", first["commit_seq"]) == expected({"t://a": ["kept for the record"]})
