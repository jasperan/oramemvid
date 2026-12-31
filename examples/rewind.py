"""An agent learns something, it changes, and you rewind to see both.

Uses the database in your .env, and leaves its frames there: memory is append-only.

    uv run python examples/rewind.py
"""

from oramemvid.config import Settings
from oramemvid.db import close_pool, get_pool, init_schema
from oramemvid.embeddings import get_embedding_provider
from oramemvid.frames import delete_frame, get_frame, list_frames
from oramemvid.ingest import ingest_text
from oramemvid.search import search_hybrid
from oramemvid.timeline import diff, get_history, get_timeline, verify

RUNBOOK = "demo://checkout-api/runbook"
ON_CALL = "demo://checkout-api/on-call"
FREEZE = "demo://checkout-api/freeze"
HANDOVER = "demo://checkout-api/handover"
DEMO_URIS = (RUNBOOK, ON_CALL, FREEZE, HANDOVER)

QUESTION = "Which region does checkout-api run in?"


def current_frames(conn, as_of=None):
    frames = list_frames(conn, limit=100000, as_of=as_of)
    return [get_frame(conn, f["frame_id"]) for f in frames if f["uri"] in DEMO_URIS]


def forget_earlier_runs(conn):
    for frame in current_frames(conn):
        delete_frame(conn, frame["frame_id"])


def tell_story(conn, provider):
    """Write six commits and return their commit_seq values."""
    def learn(uri, title, text):
        return ingest_text(conn, text, uri, provider, title=title)

    commits = []
    first = learn(RUNBOOK, "Runbook", "checkout-api runs in us-ashburn-1.")
    commits.append(first["commit_seq"])

    on_call = "Priya is on call for checkout-api this week."
    commits.append(learn(ON_CALL, "On-call", on_call)["commit_seq"])

    freeze = learn(FREEZE, "Freeze", "No checkout-api deploys during the holiday freeze.")
    commits.append(freeze["commit_seq"])

    moved = learn(RUNBOOK, "Runbook", "checkout-api runs in eu-frankfurt-1.")
    commits.append(moved["commit_seq"])

    commits.append(learn(HANDOVER, "Handover", on_call)["commit_seq"])

    delete_frame(conn, freeze["frame_ids"][0])
    commits.append(get_timeline(conn, limit=1, reverse=True)[0]["commit_seq"])
    return commits


def show_memory(conn, provider, as_of):
    answer = search_hybrid(conn, QUESTION, provider, top_k=1, as_of=as_of)[0]
    print(f"\nMemory as of commit {as_of}")
    print(f"  {QUESTION}")
    print(f"  > {answer['content']}")
    for frame in current_frames(conn, as_of):
        print(f"  frame {frame['frame_id']:<4} {frame['title']:<9} {frame['content']}")


def main():
    settings = Settings()
    provider = get_embedding_provider(settings)
    with get_pool(settings).acquire() as conn:
        init_schema(conn, settings)
        forget_earlier_runs(conn)
        commits = tell_story(conn, provider)

        print("Timeline")
        for commit in get_timeline(conn, since=commits[0], until=commits[-1]):
            for frame in commit["frames"]:
                verb = "deletes" if frame["op"] == "tombstone" else "supersedes"
                closes = f", {verb} frame {frame['supersedes']}" if frame["supersedes"] else ""
                print(
                    f"  commit {commit['commit_seq']:<4} {frame['op']:<10}"
                    f"frame {frame['frame_id']:<4} {frame['title']}{closes}"
                )

        before_move, latest = commits[2], commits[-1]
        show_memory(conn, provider, before_move)
        show_memory(conn, provider, latest)

        print(f"\nChanges from commit {before_move} to {latest}")
        changes = diff(conn, before_move, latest)
        for kind in ("added", "superseded", "removed"):
            print(f"  {kind:<11}{', '.join(entry['uri'] for entry in changes[kind])}")

        print("\nHistory of the runbook")
        for version in get_history(conn, RUNBOOK):
            print(f"  commit {version['commit_seq']:<4} {version['op']:<10} frames {version['frame_ids']}")

        check = verify(conn)
        print(
            f"\nVerify: ok={check['ok']}, {check['commits_checked']} commits, "
            f"{check['frames_checked']} frames, {check['payloads_checked']} stored texts"
        )
    close_pool()


if __name__ == "__main__":
    main()
