"""External Freeze Pins for Blind Pre-Inspection Synthesis 10 Independent Build.

Recorded strictly BEFORE opening, extracting, or listing `Synthesis10_Replay.zip`.
Verified fail-closed by `synthesis10_question_late.py --mode run_blind`.
"""

from __future__ import annotations

# Raw outer SHA-256 digest of the unopened `Synthesis10_Replay.zip` archive:
SEALED_SYNTHESIS10_REPLAY_ZIP_SHA256 = (
    "c66a6c6e7cdce12b7346ac2cd0fb1a727197f49e369cd505935d0b8d192e94bb"
)

# Populated by `--mode freeze` prior to Commit 1 on `feat/synthesis10-question-late-contract`:
PINNED_S10_BLIND_MANIFEST_SELF_SHA256 = (
    "c5276c72f731e90052f8f4a17cf31071419ac6feccce7e46fd948470df0df214"
)
PINNED_S10_EXACT_SUBSPACE_CATALOG_SHA256 = (
    "86e31767b9dee8ab6c19bde7ae5063c067cb31796f75f0ebdb8f686465bcb11e"
)
