const RECORDING = {
  "question": "Which region does checkout-api run in?",
  "steps": [
    {
      "commit_seq": 1,
      "committed_at": "2026-12-31T08:49:53.330748",
      "kind": "ingest",
      "checksum": "9293119897ecdd8958bd9c251db4e89f669718c5418af46d4e0f74e4c730855f",
      "frames": [
        {
          "frame_id": 1,
          "uri": "demo://checkout-api/runbook",
          "title": "Runbook",
          "op": "put",
          "supersedes": null,
          "preview": "checkout-api runs in us-ashburn-1."
        }
      ],
      "cards": [],
      "memory": [
        {
          "frame_id": 1,
          "uri": "demo://checkout-api/runbook",
          "title": "Runbook",
          "content": "checkout-api runs in us-ashburn-1.",
          "content_hash": "1b549998bf2043950bb8b7af6279fd9100bb60bc6258e332a68b067b0d932a91"
        }
      ],
      "answer": 1
    },
    {
      "commit_seq": 2,
      "committed_at": "2026-12-31T08:49:53.756817",
      "kind": "ingest",
      "checksum": "532a5d12fc19ec00ce57d5ac19afd8dd4f4e4c046c105dbdbb03fa82b0c2a346",
      "frames": [
        {
          "frame_id": 2,
          "uri": "demo://checkout-api/on-call",
          "title": "On-call",
          "op": "put",
          "supersedes": null,
          "preview": "Priya is on call for checkout-api this week."
        }
      ],
      "cards": [],
      "memory": [
        {
          "frame_id": 1,
          "uri": "demo://checkout-api/runbook",
          "title": "Runbook",
          "content": "checkout-api runs in us-ashburn-1.",
          "content_hash": "1b549998bf2043950bb8b7af6279fd9100bb60bc6258e332a68b067b0d932a91"
        },
        {
          "frame_id": 2,
          "uri": "demo://checkout-api/on-call",
          "title": "On-call",
          "content": "Priya is on call for checkout-api this week.",
          "content_hash": "005b4ca0571f3e49aa39e7ba37f448f79f2a2e38424aec5dd0449d4bb1d0f408"
        }
      ],
      "answer": 1
    },
    {
      "commit_seq": 3,
      "committed_at": "2026-12-31T08:49:53.856888",
      "kind": "ingest",
      "checksum": "acddc66c05a53650e0d49413e4c98286ce1fa67d09ad4bc8d5a7f500e3c15843",
      "frames": [
        {
          "frame_id": 3,
          "uri": "demo://checkout-api/freeze",
          "title": "Freeze",
          "op": "put",
          "supersedes": null,
          "preview": "No checkout-api deploys during the holiday freeze."
        }
      ],
      "cards": [],
      "memory": [
        {
          "frame_id": 1,
          "uri": "demo://checkout-api/runbook",
          "title": "Runbook",
          "content": "checkout-api runs in us-ashburn-1.",
          "content_hash": "1b549998bf2043950bb8b7af6279fd9100bb60bc6258e332a68b067b0d932a91"
        },
        {
          "frame_id": 2,
          "uri": "demo://checkout-api/on-call",
          "title": "On-call",
          "content": "Priya is on call for checkout-api this week.",
          "content_hash": "005b4ca0571f3e49aa39e7ba37f448f79f2a2e38424aec5dd0449d4bb1d0f408"
        },
        {
          "frame_id": 3,
          "uri": "demo://checkout-api/freeze",
          "title": "Freeze",
          "content": "No checkout-api deploys during the holiday freeze.",
          "content_hash": "371a3fff74865727097e0bef1481c3f0be008f8540e320d4f6b550d105bb90ca"
        }
      ],
      "answer": 1
    },
    {
      "commit_seq": 4,
      "committed_at": "2026-12-31T08:49:53.913789",
      "kind": "supersede",
      "checksum": "5cdd8d4ac1134ee002c798c4eac1feb70fff70262d5cdd6696507b46b7a659ff",
      "frames": [
        {
          "frame_id": 4,
          "uri": "demo://checkout-api/runbook",
          "title": "Runbook",
          "op": "put",
          "supersedes": 1,
          "preview": "checkout-api runs in eu-frankfurt-1."
        }
      ],
      "cards": [],
      "memory": [
        {
          "frame_id": 2,
          "uri": "demo://checkout-api/on-call",
          "title": "On-call",
          "content": "Priya is on call for checkout-api this week.",
          "content_hash": "005b4ca0571f3e49aa39e7ba37f448f79f2a2e38424aec5dd0449d4bb1d0f408"
        },
        {
          "frame_id": 3,
          "uri": "demo://checkout-api/freeze",
          "title": "Freeze",
          "content": "No checkout-api deploys during the holiday freeze.",
          "content_hash": "371a3fff74865727097e0bef1481c3f0be008f8540e320d4f6b550d105bb90ca"
        },
        {
          "frame_id": 4,
          "uri": "demo://checkout-api/runbook",
          "title": "Runbook",
          "content": "checkout-api runs in eu-frankfurt-1.",
          "content_hash": "5a18ce98837d704ed6ae1a4be3cdec8954b1484124be7865f0d78f51bac079d8"
        }
      ],
      "answer": 4
    },
    {
      "commit_seq": 5,
      "committed_at": "2026-12-31T08:49:53.967367",
      "kind": "ingest",
      "checksum": "d9ac162e2546a422cd4d95848a692832b3fe6c41b76f34f61ee209d6b87a44d4",
      "frames": [
        {
          "frame_id": 5,
          "uri": "demo://checkout-api/handover",
          "title": "Handover",
          "op": "put",
          "supersedes": null,
          "preview": "Priya is on call for checkout-api this week."
        }
      ],
      "cards": [],
      "memory": [
        {
          "frame_id": 2,
          "uri": "demo://checkout-api/on-call",
          "title": "On-call",
          "content": "Priya is on call for checkout-api this week.",
          "content_hash": "005b4ca0571f3e49aa39e7ba37f448f79f2a2e38424aec5dd0449d4bb1d0f408"
        },
        {
          "frame_id": 3,
          "uri": "demo://checkout-api/freeze",
          "title": "Freeze",
          "content": "No checkout-api deploys during the holiday freeze.",
          "content_hash": "371a3fff74865727097e0bef1481c3f0be008f8540e320d4f6b550d105bb90ca"
        },
        {
          "frame_id": 4,
          "uri": "demo://checkout-api/runbook",
          "title": "Runbook",
          "content": "checkout-api runs in eu-frankfurt-1.",
          "content_hash": "5a18ce98837d704ed6ae1a4be3cdec8954b1484124be7865f0d78f51bac079d8"
        },
        {
          "frame_id": 5,
          "uri": "demo://checkout-api/handover",
          "title": "Handover",
          "content": "Priya is on call for checkout-api this week.",
          "content_hash": "005b4ca0571f3e49aa39e7ba37f448f79f2a2e38424aec5dd0449d4bb1d0f408"
        }
      ],
      "answer": 4
    },
    {
      "commit_seq": 6,
      "committed_at": "2026-12-31T08:49:53.970495",
      "kind": "delete",
      "checksum": "6b393a5bb33c124aca5e46668494f26198be97e9f9a9c435561301271f59ca3f",
      "frames": [
        {
          "frame_id": 6,
          "uri": "demo://checkout-api/freeze",
          "title": "Freeze",
          "op": "tombstone",
          "supersedes": 3,
          "preview": "No checkout-api deploys during the holiday freeze."
        }
      ],
      "cards": [],
      "memory": [
        {
          "frame_id": 2,
          "uri": "demo://checkout-api/on-call",
          "title": "On-call",
          "content": "Priya is on call for checkout-api this week.",
          "content_hash": "005b4ca0571f3e49aa39e7ba37f448f79f2a2e38424aec5dd0449d4bb1d0f408"
        },
        {
          "frame_id": 4,
          "uri": "demo://checkout-api/runbook",
          "title": "Runbook",
          "content": "checkout-api runs in eu-frankfurt-1.",
          "content_hash": "5a18ce98837d704ed6ae1a4be3cdec8954b1484124be7865f0d78f51bac079d8"
        },
        {
          "frame_id": 5,
          "uri": "demo://checkout-api/handover",
          "title": "Handover",
          "content": "Priya is on call for checkout-api this week.",
          "content_hash": "005b4ca0571f3e49aa39e7ba37f448f79f2a2e38424aec5dd0449d4bb1d0f408"
        }
      ],
      "answer": 4
    }
  ],
  "first_frame": {
    "frame_id": 1,
    "uri": "demo://checkout-api/runbook",
    "title": "Runbook",
    "content_hash": "1b549998bf2043950bb8b7af6279fd9100bb60bc6258e332a68b067b0d932a91",
    "encoding": "raw",
    "doc_id": null,
    "created_at": "2026-12-31T08:49:53.330748",
    "commit_seq": 1,
    "op": "put",
    "supersedes": null,
    "superseded_by": 4,
    "checksum": "44be07cbd4b4b17321db085aa8f77f5d8c2d7f23be4d17c86de0a44eefaa132f",
    "status": "superseded",
    "content": "checkout-api runs in us-ashburn-1.",
    "tags": null
  },
  "verify": {
    "ok": true,
    "commits_checked": 6,
    "frames_checked": 6,
    "cards_checked": 0,
    "payloads_checked": 4,
    "purged": 0,
    "first_error": null,
    "head": {
      "commit_seq": 6,
      "checksum": "6b393a5bb33c124aca5e46668494f26198be97e9f9a9c435561301271f59ca3f"
    }
  }
};
