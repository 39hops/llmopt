"""External Freeze Pins for Blind Pre-Inspection Synthesis 06 & Synthesis 07 Replication.

Recorded BEFORE opening or listing `Synthesis06_Replay.zip` or `Synthesis07_Replay.zip`.
Verified fail-closed by `synthesis06_07_blind_replication.py --mode run_blind`.
"""

from __future__ import annotations

# Raw SHA-256 digests of the two sealed replay archives recorded prior to Commit 1 & Commit 2
# without opening, extracting, or listing either archive:
SEALED_SYNTHESIS06_REPLAY_ZIP_SHA256 = (
    "4a1aff693823b14bcf9b1bb7886793c38053d02e0c7e8ab27a446024ad1f1cc8"
)
SEALED_SYNTHESIS07_REPLAY_ZIP_SHA256 = (
    "4bbbb55f6a9265f16d27736343d710a54b734ea1009b8604af559c9ac9e4a881"
)

# Populated by `--mode freeze` immediately prior to Commit 2:
PINNED_S06_07_BLIND_MANIFEST_SELF_SHA256 = (
    "200d025e730116818ad3aa3fb46b382c5739467906a54687434e662dce85d11c"
)
PINNED_PRESEARCH_LEVEL_PREDICTOR_SHA256 = (
    "1d6621152e5e45b76a2f22ad030cec4b39db318227fcf806077868de971b592b"
)
PINNED_INDUCED_STOPPING_PREDICATE_SHA256 = (
    "43f66a7070960bbc66fdd0f7efaeedbb89c0ffd606f66fb4aa9ff7b975da0782"
)
