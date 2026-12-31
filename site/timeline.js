const RECORDING = {
  "question": "Which region does checkout-api run in?",
  "steps": [
    {
      "commit_seq": 1,
      "committed_at": "2026-12-31T10:41:44.916563",
      "kind": "ingest",
      "checksum": "0c9ce6648aab1baf80c6056f92200805d3ad37cdb4007bedd334beb9a6676872",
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
      "committed_at": "2026-12-31T10:41:45.105434",
      "kind": "ingest",
      "checksum": "794f4409d30d8cda7275358b2cea3d7856bae7dec390a58a34c9488d5b4ab1f4",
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
      "committed_at": "2026-12-31T10:41:45.171986",
      "kind": "ingest",
      "checksum": "6d6503c2fbbd911e370811c719acf9f4eb61486067ff78a7cd36fcaa382c63f4",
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
      "committed_at": "2026-12-31T10:41:45.227677",
      "kind": "supersede",
      "checksum": "319483a12c4a797918547e69ad1d475d736b9c73efbb88af234aa6c40894cffe",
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
      "committed_at": "2026-12-31T10:41:45.278376",
      "kind": "ingest",
      "checksum": "2d12075949e16487ad6853f93f991c5f3ae7fccab70b90a4979ed7b2f00774d6",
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
      "committed_at": "2026-12-31T10:41:45.281083",
      "kind": "delete",
      "checksum": "bbd9c68a2060abf131f5ac3dcabfc0c80d1d09db50a6256ca53daa82f5b8e234",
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
  ]
};
