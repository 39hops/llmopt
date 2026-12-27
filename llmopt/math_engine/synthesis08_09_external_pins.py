"""External Freeze Pins for Blind Pre-Inspection Synthesis 08 & Synthesis 09 Independent Challenges.

Recorded BEFORE opening, extracting, or listing `Synthesis08_Replay.zip` or `Synthesis09_Replay.zip`
(and while `Synthesis10_Replay.zip` also remains completely unopened).
Verified fail-closed by `synthesis08_09_blind_runner.py --mode run_blind`.
"""

from __future__ import annotations

# Raw outer SHA-256 digests of the sealed replay archives recorded prior to Commit 2 & Commit 3
# without opening, extracting, or listing any archive:
SEALED_SYNTHESIS08_REPLAY_ZIP_SHA256 = (
    "61c9df6fd41c74ab2663d83e0ceb8c2e948c746654e018c3530cb657c749dc76"
)
SEALED_SYNTHESIS09_REPLAY_ZIP_SHA256 = (
    "aea514831f92df5548f30ff450c39f9cfb101e6d457eff2b770b926516e45e9b"
)

# Populated by `--mode freeze` immediately prior to Commit 2:
PINNED_S08_09_BLIND_MANIFEST_SELF_SHA256 = (
    "8e6371ae98b045d567b8ef5fd672183950d7e428cd8a8b4b0949bfab6b198a0a"
)
PINNED_S08_SIGNATURE_WEIGHTS_SHA256 = (
    "fae7146d5c82b0501df6bc4848197cdfbd1af620a3b82023d985cfe0cd888613"
)
