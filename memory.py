"""Query-independent region storage and text retrieval from a sliding window."""

from collections import deque
from dataclasses import dataclass

import numpy as np

DIM = 512
DEFAULT_WEIGHTS = (1.0, -np.log(2) / 60)


def proposals(center, quality, n=22):
    # Filter outside the circular lens, suppress overlaps irrespective of class.
    xy = center[:, :2]
    size = center[:, 2:]
    mask = (
        (np.sum((xy - 0.5) ** 2, axis=1) <= 0.49**2)
        & (np.min(size, axis=1) >= 0.012)
        & (size.prod(1) < 0.65)
    )
    ids = np.flatnonzero(mask)
    ids = ids[np.argsort(-quality[ids], kind="stable")[:256]]
    lo, hi = xy - size * 0.5, xy + size * 0.5
    area = size.prod(1)
    chosen = []
    while len(ids) and len(chosen) < n:
        i = int(ids[0])
        chosen.append(i)
        ids = ids[1:]
        inter = (np.minimum(hi[ids], hi[i]) - np.maximum(lo[ids], lo[i])).clip(0).prod(1)
        ids = ids[inter / (area[i] + area[ids] - inter + 1e-10) < 0.45]
    return np.asarray(chosen, dtype="i8")


def quantize(feat, bits):
    if bits not in (4, 8) or feat.ndim != 2 or feat.shape[1] != DIM or not np.isfinite(feat).all():
        raise ValueError("invalid descriptor")
    bound = (1 << (bits - 1)) - 1
    scale = np.maximum(1.0e-7, np.abs(feat).max(axis=1) / bound).astype("f")
    q = np.rint(feat / scale[:, None]).clip(-bound, bound).astype(np.int8)
    if bits == 8:
        return q, scale
    nibble = (q + 7).astype(np.uint8)
    return nibble[:, ::2] | (nibble[:, 1::2] << 4), scale


def unpack(code, bits):
    if bits == 8 and code.shape[1] == DIM and code.dtype == np.int8:
        return code
    if bits == 4 and code.shape[1] == DIM // 2 and code.dtype == np.uint8:
        a = np.stack([code & 15, code >> 4], axis=-1).reshape(len(code), DIM)
        if (a > 14).any():
            raise ValueError("corrupt 4-bit code")
        return a.astype(np.int8) - 7
    raise ValueError("unexpected code")


def pack(values, bits, limit):
    box, quality, feat, shift, gain = values
    count = min(len(box), limit)
    code, scale = quantize(feat[:count], bits)
    slots = np.zeros((limit, code.shape[1]), dtype=code.dtype)
    meta = np.zeros((limit, 8), np.float32)
    slots[:count] = code
    meta[:count] = np.column_stack(
        (box[:count], quality[:count], shift[:count], gain[:count], scale)
    )
    return slots, meta, np.int32(count)


def logit_bank(d, slice_, embedding):
    # Each comparison sees only the one noun available at retrieval.
    vec = d["code"][slice_].astype(np.float32)
    match = np.einsum("tbi,i->tb", vec, embedding) * d["scale"][slice_]
    logits = (match + d["shift"][slice_]) * d["gain"][slice_]
    valid = np.arange(match.shape[1])[None, :] < d["keep"][slice_, None]
    return np.where(valid, logits, -np.inf)


@dataclass(frozen=True)
class Match:
    tick: int
    slot: int
    box: tuple[float, ...]
    logit: float
    score: float


class Memory:
    """One tick per frame, including frames with no detections."""

    def __init__(self, bits=4, limit=22, window=96):
        if bits not in (4, 8) or limit <= 0 or window <= 0:
            raise ValueError("expected 4 or 8 bits and positive limit and window")
        self.bits = bits
        self.limit = limit
        self.frames = deque(maxlen=window)
        self.tick = -1

    @property
    def nbytes(self):
        """Encoded payload only, excluding Python objects and query scratch space."""
        return sum(a.nbytes for frame in self.frames for a in frame)

    def add(self, boxes, quality, features, shift, gain):
        """Store the first 'limit' regions, ordered by class-independent objectness."""
        arrays = tuple(
            np.asarray(a, dtype=np.float32) for a in (boxes, quality, features, shift, gain)
        )
        n = len(arrays[0])
        if tuple(x.shape for x in arrays) != ((n, 4), (n,), (n, DIM), (n,), (n,)):
            raise ValueError("inconsistent detector shapes")
        if any(not np.isfinite(x).all() for x in arrays) or (arrays[-1] < 0).any():
            raise ValueError("invalid detector output")
        self.frames.append(pack(arrays, self.bits, self.limit))
        self.tick += 1

    def query(self, embedding, weights=DEFAULT_WEIGHTS):
        """Rank by text logit and age in ticks. Return the best valid region, if any."""
        vector = np.asarray(embedding, dtype=np.float32)
        weights = np.asarray(weights, dtype=np.float64)
        if (
            vector.shape != (DIM,)
            or weights.shape != (2,)
            or not np.isfinite(vector).all()
            or not np.isfinite(weights).all()
        ):
            raise ValueError("expected a finite 512-vector and two ranking weights")
        if not self.frames:
            return None
        codes, meta, counts = (np.stack(column) for column in zip(*self.frames))
        h, w, width = codes.shape
        decoded = unpack(codes.reshape(-1, width), self.bits).reshape(h, w, DIM)
        bank = {
            "code": decoded,
            "keep": counts,
            "scale": meta[:, :, 7],
            "shift": meta[:, :, 5],
            "gain": meta[:, :, 6],
        }
        logits = logit_bank(bank, slice(None), vector)
        rows, cols = np.nonzero(np.arange(w)[None, :] < counts[:, None])
        if not len(rows):
            return None
        age = h - 1 - rows
        scores = np.column_stack((logits[rows, cols], age)) @ weights
        best = int(scores.argmax())
        i, j = int(rows[best]), int(cols[best])
        return Match(
            self.tick - int(age[best]),
            j,
            tuple(map(float, meta[i, j, :4])),
            float(logits[i, j]),
            float(scores[best]),
        )
