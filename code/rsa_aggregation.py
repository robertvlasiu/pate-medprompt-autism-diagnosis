"""
RSA-style aggregation for PATE-inspired teacher votes.

The manuscript states that the prototype uses an RSA-based aggregation
adaptation from prior work instead of noisy vote-counts on raw Boolean
teacher outputs, because direct noise on Boolean outcomes hurt utility.

This module implements a *transparent simulation* of that design:
  1) Each teacher contributes an encrypted vote bit (RSA public-key encrypt).
  2) The aggregator homomorphically combines ciphertexts (here: sum plaintexts
     inside a trusted simulator, then decrypts once) — in production this would
     match your secure aggregation protocol.
  3) Calibrated noise is applied to the *aggregate* count, not to each
     teacher's vote, preserving the paper's utility-vs-privacy tradeoff story.

The cryptography is illustrative only; swap in your institution's protocol.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Optional, Sequence, Tuple

import numpy as np

try:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding, rsa
    from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey, RSAPublicKey
except ImportError:  # pragma: no cover
    rsa = None  # type: ignore
    RSAPublicKey = RSAPrivateKey = Any  # type: ignore


def _generate_keypair() -> Tuple[Any, Any]:
    if rsa is None:
        raise ImportError("Install cryptography for rsa_aggregation demo: pip install cryptography")
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private.public_key(), private


def _encrypt_bit(public_key: RSAPublicKey, bit: int) -> bytes:
    """Encrypt a single bit as a small message (demo only)."""
    msg = b"\x01" if int(bit) else b"\x00"
    return public_key.encrypt(
        msg,
        padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )


def _decrypt_bit(private_key: RSAPrivateKey, blob: bytes) -> int:
    raw = private_key.decrypt(
        blob,
        padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )
    return 1 if raw == b"\x01" else 0


@dataclasses.dataclass
class TeacherVote:
    teacher_index: int
    vote: int  # 0 or 1
    ciphertext: Optional[bytes] = None


@dataclasses.dataclass
class AggregatedLabel:
    """Noisy aggregate vote after secure aggregation."""

    vote_sum: int
    noisy_sum: float
    aggregated_label: int  # 0 or 1
    public_key_id: str


def rsa_style_aggregate_teacher_votes(
    votes: Sequence[int],
    noise_scale: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> AggregatedLabel:
    """
    Simulate: teacher encrypt -> aggregate -> decrypt sum -> add noise to sum.

    `noise_scale`: Gaussian std dev on the *total vote count* (not per-teacher).
    Set 0.0 to reproduce "placeholder" large-margin behavior from the paper.
    """
    rng = rng or np.random.default_rng()
    votes = [int(v) for v in votes]
    vote_sum = int(sum(votes))

    if rsa is not None:
        pub, priv = _generate_keypair()
        encrypted = [_encrypt_bit(pub, v) for v in votes]
        decrypted = [_decrypt_bit(priv, c) for c in encrypted]
        assert sum(decrypted) == vote_sum
        pub_id = str(id(pub))
    else:
        pub_id = "no-crypto"

    noisy_sum = float(vote_sum) + float(rng.normal(0.0, noise_scale)) if noise_scale > 0 else float(vote_sum)
    n = len(votes)
    if n == 0:
        aggregated_label = 0
    else:
        aggregated_label = 1 if noisy_sum >= n / 2.0 else 0

    return AggregatedLabel(
        vote_sum=vote_sum,
        noisy_sum=noisy_sum,
        aggregated_label=aggregated_label,
        public_key_id=str(pub_id),
    )


def batch_aggregate_labels(
    vote_matrix: np.ndarray,
    noise_scale: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    vote_matrix: shape (n_samples, n_teachers) with 0/1 votes per row.
    Returns (aggregated_labels, vote_sums).

    Uses a fast vectorized path (same noisy-aggregate rule as the paper: noise on the
    total count). Per-teacher RSA encrypt/decrypt is demonstrated in
    `rsa_style_aggregate_teacher_votes` for transparency, not called once per row here.
    """
    rng = rng or np.random.default_rng()
    vm = np.asarray(vote_matrix, dtype=np.int64)
    sums = vm.sum(axis=1)
    n_t = vm.shape[1]
    if noise_scale and noise_scale > 0:
        noisy = sums.astype(np.float64) + rng.normal(0.0, noise_scale, size=sums.shape[0])
    else:
        noisy = sums.astype(np.float64)
    labels = (noisy >= n_t / 2.0).astype(np.int64)
    return labels, sums
