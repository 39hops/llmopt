"""External Pre-Evaluation Freeze Digest Pins for Prospective `Synthesis 05R`.

Kept outside `S05R_FROZEN_SOURCE_RELPATHS` so that Commit 2 records external 64-hex SHA-256
pins for the frozen manifest, compiled integer tree, and IEEE-754 algebraic float64 neural
weights without self-hashing circularity, and Commit 3 (`--mode run_prospective`) verifies
the frozen manifest and loaded weight arrays against these external pins fail-closed.
"""

from __future__ import annotations

PRESERVED_S05R_COMMIT2_MANIFEST_SELF_DIGEST = "e61619ee7922f893efeb27bf06136ee4e1265898dea0931b76995a993945dece"
PINNED_S05R_MANIFEST_SELF_DIGEST = "4f4683f6693d29cc6e000b9cbec581ad172ea24ede81e2175674dc20abc327a1"
PINNED_S05R_INT_TREE_SHA256 = "12c697f1f1bc9cd2e63d01b8bc73f18186d784d78e397d63dbd36fe494a744fd"
PINNED_S05R_IEEE754_NEURAL_SHA256 = "94e44f06b4e21fc5b4419a605f854307c92f8e20387076a5ec3760b15f167d97"
