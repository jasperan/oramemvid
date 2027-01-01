"""Record the timeline that the site plays: site/timeline.js.

Runs the story from examples/rewind.py against the database in your .env, then
reads memory back at every commit.

    uv run python scripts/record_timeline.py
"""

import json
import sys
from pathlib import Path

from oramemvid.config import Settings
from oramemvid.db import close_pool, get_pool, init_schema
from oramemvid.embeddings import get_embedding_provider
from oramemvid.search import search_hybrid
from oramemvid.timeline import get_timeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))

from rewind import QUESTION, current_frames, forget_earlier_runs, tell_story  # noqa: E402

FRAME_FIELDS = ("frame_id", "uri", "title", "content", "content_hash")


def pick(frame):
    return {field: frame[field] for field in FRAME_FIELDS}


def record(conn, provider):
    forget_earlier_runs(conn)
    commits = tell_story(conn, provider)
    steps = []
    for commit in get_timeline(conn, since=commits[0], until=commits[-1]):
        as_of = commit["commit_seq"]
        steps.append({
            **commit,
            "memory": [pick(frame) for frame in current_frames(conn, as_of)],
            "answer": search_hybrid(conn, QUESTION, provider, top_k=1, as_of=as_of)[0]["frame_id"],
        })
    return {"question": QUESTION, "steps": steps}


def main():
    settings = Settings()
    provider = get_embedding_provider(settings)
    with get_pool(settings).acquire() as conn:
        init_schema(conn, settings)
        recording = record(conn, provider)
    close_pool()
    data = json.dumps(recording, indent=2, default=str)
    (ROOT / "site" / "timeline.js").write_text(f"const RECORDING = {data};\n", encoding="utf-8")


if __name__ == "__main__":
    main()
