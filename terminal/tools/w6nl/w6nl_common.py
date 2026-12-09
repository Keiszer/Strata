"""w6nl_common.py - shared primitives for the Strata w6nl pilot fitter.

Contract (frozen with the engine slice; see RUNBOOK.md):

  * type id 150 ("w6nl"); per projection W[N, K], per row:
      [u6 codes, LSB-first, 6*K/8 bytes][E4M3 scales, K/64 bytes]
    value (rotated domain) = TABLE[code] * q * 2**-13, code bit5 = sign,
    bits 0-4 = magnitude index into the 32 positive ladder magnitudes.
  * Rotation: FWHT128, UNNORMALIZED (widths 1,2,4,...,64 per 128-block along
    K; H * H = 128 I), Radiance convention.  The 1/128 residual is folded
    into the scales: a stored scale byte q represents s = q * 2**-6 in the
    rotated-domain scale-search units, i.e. the decoded rotated-domain
    weight is TABLE[code] * s = TABLE[code] * q * 2**-6, and the value the
    kernel multiplies the (unnormalized) rotated activation by is that
    divided by 128 (= TABLE[code] * q * 2**-13), which restores <W, a>.
  * Scales: one E4M3 byte per (row, group of 64 along K) in the rotated
    domain, fit by rule=search (sweep 0.70-1.10 x absmax/peak in 21 steps
    plus a least-squares refit per candidate), stored as
    q = round_nz_E4M3(s * 2**6), candidates re-judged after storing.

License note: the ladder-fitting procedure is adapted from Radiance's
tools/fit_w6nl.py (StillDeadcode/radiance, Apache-2.0) as described in
~/Documents/codebook-radiance.md S1.2/S4; the code here is a reimplementation
against that specification, with the upstream file's constants (histogram
bins, Lloyd tolerance, DP scale sweep) preserved where they are normative.

Everything here is numpy-only CPU code, safe to import on any host.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import struct

import numpy as np

TYPE_ID_W6NL = 150
TYPE_NAME = "w6nl"
GROUP = 64            # K elements per E4M3 scale
ROT_BLOCK = 128       # FWHT block along K
PILOT_LAYERS = (8, 12, 16, 20, 24, 28, 32, 36)
DEFAULT_SEED = 20261209

# BigDrive root on bazzite (coordinator constraint: all artifacts there).
BIGDRIVE = pathlib.Path("/run/media/system/BigDrive/Strata")
WORK = BIGDRIVE / "work-w6nl"

# Radiance's published w6nl magnitudes (codebook-radiance.md S1.2), kept as
# the fallback/starting table.  The pilot contract refits the ladder on
# Unbound BF16 gate/up weights (fit_w6nl.py --ladder refit, the default);
# this constant is only used with --ladder published.
PUBLISHED_MAGS = np.array([
    0.875, 2.75, 4.5, 6.0, 6.5, 7.0, 7.5, 8.0,
    9, 10, 11, 12, 13, 14, 15, 16,
    18, 20, 22, 24, 26, 28, 30, 32,
    36, 40, 44, 48, 52, 56, 60, 64,
], dtype=np.float64)


# ---------------------------------------------------------------- E4M3 ----
def e4m3_value(b: int) -> float:
    """OCP E4M3FN value of byte b (0x7F is NaN; callers clamp to 0x7E)."""
    b = int(b) & 0xFF
    exp, mant = (b >> 3) & 0xF, b & 7
    v = mant * 2.0 ** -9 if exp == 0 else (1.0 + mant / 8.0) * 2.0 ** (exp - 7)
    return -v if b & 0x80 else v


# All finite positive E4M3 values, ascending (bytes 0..126 -> 127 values).
E4M3_POS = np.array([e4m3_value(b) for b in range(0x7F)], dtype=np.float64)
E4M3_POS_BYTES = np.arange(0x7F, dtype=np.uint8)
_E4M3_MID = (E4M3_POS[1:] + E4M3_POS[:-1]) / 2.0


def round_e4m3(x: np.ndarray):
    """Round to nearest E4M3 (ties up in magnitude), clamped to +-448.

    Returns (bytes uint8 [...], values float32 [...]).  Pure rounding:
    a zero result stays zero; use round_e4m3_nz for stored scales.
    """
    x = np.asarray(x, dtype=np.float64)
    sign = (x < 0).astype(np.uint8) << 7
    idx = np.searchsorted(_E4M3_MID, np.abs(x))
    idx = np.clip(idx, 0, 0x7E)
    vals = E4M3_POS[idx].astype(np.float32)
    vals = np.where(x < 0, -vals, vals)
    return (sign | E4M3_POS_BYTES[idx]).astype(np.uint8), vals


def round_e4m3_nz(x: np.ndarray):
    """round_e4m3 plus the stored-scale rule: never zero (a non-empty group
    must not round to a zero scale).  A result that rounded to 0 becomes
    the smallest positive subnormal 2^-9 with the input's sign."""
    b, v = round_e4m3(x)
    zero = (b & 0x7F) == 0
    if np.any(zero):
        b = b.copy()
        v = v.copy()
        b[zero] = (b[zero] & 0x80) | 0x01
        v[zero] = np.where(np.asarray(x)[zero] < 0, -2.0 ** -9, 2.0 ** -9).astype(np.float32)
    return b, v


def store_scale(s: np.ndarray):
    """Rotated-domain scale s -> (stored E4M3 byte q, effective s_eff).

    q = round_nz_E4M3(s * 2^6)  (s2r = 2^-13 / (1/128) = 2^-6, so
    s * 2^6 is the quantity the byte must represent); s_eff = value(q) * 2^-6
    is the scale actually in force for recomputation of codes and scores.
    """
    b, v = round_e4m3_nz(np.asarray(s, dtype=np.float64) * 64.0)
    return b, (v / 64.0).astype(np.float32)


# ---------------------------------------------------------------- FWHT ----
def _fwht128_matrix() -> np.ndarray:
    """Explicit unnormalized Sylvester FWHT-128 (widths 1,2,4..64, a+c / a-c).

    Built by transforming the identity rows with the same butterfly
    `hadamard_rotate` (engine/src/kernels/cpu/hadamard.cpp) and the upstream
    Radiance sample() use: v[j]=a+c, v[j+len]=a-c.  H is symmetric and
    H @ H = 128 I (asserted in the smoke test)."""
    x = np.eye(ROT_BLOCK, dtype=np.float64)
    for width in (1, 2, 4, 8, 16, 32, 64):
        v = x.reshape(-1, ROT_BLOCK // (2 * width), 2, width)
        a, c = v[:, :, 0, :].copy(), v[:, :, 1, :].copy()
        v[:, :, 0, :] = a + c
        v[:, :, 1, :] = a - c
    return x


H128 = _fwht128_matrix()
H128_F32 = H128.astype(np.float32)


def fwht128_rows(x: np.ndarray) -> np.ndarray:
    """Unnormalized FWHT128 along the last axis, per 128-block.  K % 128 == 0."""
    x = np.asarray(x)
    if x.shape[-1] % ROT_BLOCK:
        raise ValueError("fwht128_rows: last axis %d is not a multiple of 128" % x.shape[-1])
    shp = x.shape
    v = x.reshape(-1, shp[-1] // ROT_BLOCK, ROT_BLOCK)
    dt = np.float32 if x.dtype == np.float32 else np.float64
    h = H128_F32 if dt == np.float32 else H128
    y = v @ h.T
    return y.reshape(shp).astype(x.dtype, copy=False)


def ifwht128_rows(x: np.ndarray) -> np.ndarray:
    """Inverse of fwht128_rows: H^-1 = H / 128 (H symmetric)."""
    return (fwht128_rows(x).astype(np.float64) / 128.0).astype(np.float32)


def fwht128_gram(G: np.ndarray) -> np.ndarray:
    """Rotate a covariance Gram into the FWHT128 domain: Hblk G Hblk^T with
    Hblk block-diagonal (blocks of 128 along both axes).  G [K, K] f64/f32."""
    G = np.asarray(G, dtype=np.float64)
    K = G.shape[0]
    if K % ROT_BLOCK:
        raise ValueError("fwht128_gram: K=%d not a multiple of 128" % K)
    nb = K // ROT_BLOCK
    G4 = G.reshape(nb, ROT_BLOCK, nb, ROT_BLOCK)          # [i, a, j, b]
    tmp = np.tensordot(H128, G4, axes=([1], [1]))          # [p, i, j, b]  (H @ G) blocks
    out = np.tensordot(H128, tmp, axes=([1], [3]))         # [q, p, i, j]  (... @ H^T; H symm.)
    return out.transpose(2, 1, 3, 0).reshape(K, K)         # [i, p, j, q]


# --------------------------------------------------------------- ladder ----
def table64_from_mags(mags) -> np.ndarray:
    """Full 64-entry TABLE: codes 0-31 positive mags ascending, 32-63 their
    negatives in the same order (code bit5 = sign, bits 0-4 = magnitude)."""
    mags = np.asarray(mags, dtype=np.float64)
    if mags.shape != (32,) or np.any(np.diff(mags) <= 0) or mags[0] <= 0:
        raise ValueError("ladder magnitudes must be 32 strictly increasing positives")
    return np.concatenate([mags, -mags]).astype(np.float32)


def save_ladder(path, mags) -> pathlib.Path:
    path = pathlib.Path(path)
    table64_from_mags(mags).astype("<f4").tofile(path)
    return path


def load_ladder(path) -> np.ndarray:
    """Read w6nl_ladder.bin (64 x f32 LE) -> margins[32] positive magnitudes."""
    raw = pathlib.Path(path).read_bytes()
    if len(raw) != 64 * 4:
        raise ValueError("%s: ladder must be 64 f32 (256 B), got %d B" % (path, len(raw)))
    t = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    mags = t[:32]
    if not np.allclose(t[32:], -mags) or np.any(np.diff(mags) <= 0):
        raise ValueError("%s: not a sign-symmetric strictly increasing ladder" % path)
    return mags


def nearest_code(x_scaled: np.ndarray, mags: np.ndarray):
    """Nearest ladder code for already-scaled values x = target / s.

    Returns (code uint8 [...], signed level float32 [...]): code bit5 =
    sign (of x), bits 0-4 = magnitude index; level = +-mags[idx]."""
    x = np.asarray(x_scaled)
    mids = (mags[1:] + mags[:-1]) / 2.0
    idx = np.clip(np.searchsorted(mids, np.abs(x)), 0, 31)
    code = idx.astype(np.uint8) | np.where(x < 0, np.uint8(32), np.uint8(0))
    lvl = mags[idx].astype(np.float32)
    lvl = np.where(x < 0, -lvl, lvl)
    return code, lvl


# ------------------------------------------------------------ code pack ----
def pack_codes(codes: np.ndarray) -> np.ndarray:
    """[R, K] uint8 codes -> [R, 6K/8] LSB-first packed bytes (4 codes/3 B)."""
    codes = np.asarray(codes, dtype=np.uint8)
    R, K = codes.shape
    if K % 4:
        raise ValueError("pack_codes: K=%d not a multiple of 4" % K)
    c = codes.reshape(R, K // 4, 4).astype(np.uint32)
    b0 = c[:, :, 0] | ((c[:, :, 1] & 0x3) << 6)
    b1 = ((c[:, :, 1] >> 2) | ((c[:, :, 2] & 0xF) << 4))
    b2 = ((c[:, :, 2] >> 4) | (c[:, :, 3] << 2))
    return np.stack([b0, b1, b2], axis=2).astype(np.uint8).reshape(R, 3 * K // 4)


def unpack_codes(packed: np.ndarray, K: int) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    R = packed.shape[0]
    if packed.shape[1] != 6 * K // 8 or K % 4:
        raise ValueError("unpack_codes: bad packed shape %s for K=%d" % (packed.shape, K))
    b = packed.reshape(R, K // 4, 3).astype(np.uint32)
    c0 = b[:, :, 0] & 0x3F
    c1 = ((b[:, :, 0] >> 6) | ((b[:, :, 1] & 0xF) << 2)) & 0x3F
    c2 = ((b[:, :, 1] >> 4) | ((b[:, :, 2] & 0x3) << 4)) & 0x3F
    c3 = (b[:, :, 2] >> 2) & 0x3F
    return np.stack([c0, c1, c2, c3], axis=2).astype(np.uint8).reshape(R, K)


def w6_row_bytes(K: int) -> int:
    if K % GROUP or K % 4:
        raise ValueError("w6 row needs K %% 64 == 0 (got %d)" % K)
    return 6 * K // 8 + K // GROUP


def pack_row_block(codes, qbytes) -> np.ndarray:
    """[R, K] codes + [R, K/64] scale bytes -> per-row [codes|scales] bytes [R, row]."""
    return np.concatenate([pack_codes(codes), np.asarray(qbytes, dtype=np.uint8)], axis=1)


def split_row_block(block: np.ndarray, K: int):
    block = np.asarray(block, dtype=np.uint8)
    nc = 6 * K // 8
    return unpack_codes(block[:, :nc], K), block[:, nc:]


def dequant_rot(codes: np.ndarray, qbytes: np.ndarray, mags: np.ndarray) -> np.ndarray:
    """Stored block -> rotated-domain weights at FULL rotated scale:
    TABLE[code] * s_eff where s_eff = E4M3(qbyte) * 2^-6 (the /128 residual
    is applied by the kernel constant 2^-13; see module docstring)."""
    codes = np.asarray(codes)
    R, K = codes.shape
    mags = np.asarray(mags, dtype=np.float32)
    lvl = mags[codes & 31]
    lvl = np.where(codes >= 32, -lvl, lvl)
    s_eff = E4M3_POS[np.asarray(qbytes) & 0x7F].astype(np.float32) / 64.0
    # scale bytes are stored unsigned-positive by construction (s >= 0)
    s_full = np.repeat(s_eff, GROUP, axis=1)
    return (lvl * s_full).astype(np.float32)


# --------------------------------------------------------- scale search ----
def search_scales(Wr: np.ndarray, mags: np.ndarray, factors=None):
    """Static rule=search scales for rotated-domain rows Wr [R, K] (f32).

    Per (row, group-of-64): s0 = peak / ladder_peak; sweep factors
    0.70..1.10 (21 steps of 0.02) x s0; per candidate a least-squares
    refit of s given the codes, then store (round_nz_E4M3(s*2^6)) and
    re-score with codes recomputed at the stored scale.  Returns
    (qbytes [R, K/64] uint8, s_eff [R, K/64] f32, rt codes [R, K] uint8).
    """
    if factors is None:
        factors = 0.70 + 0.02 * np.arange(21)
    mags = np.asarray(mags, dtype=np.float64)
    peak_ladder = float(mags[-1])
    R, K = Wr.shape
    if K % GROUP:
        raise ValueError("search_scales: K=%d not multiple of %d" % (K, GROUP))
    ng = K // GROUP
    Wg = np.asarray(Wr, dtype=np.float32).reshape(R, ng, GROUP)
    peak = np.max(np.abs(Wg), axis=2)                       # [R, ng]
    s0 = peak / np.float32(peak_ladder)
    best_sse = np.full((R, ng), np.inf, dtype=np.float64)
    best_q = np.zeros((R, ng), dtype=np.uint8)
    best_s = np.full((R, ng), 2.0 ** -15, dtype=np.float32)  # nz min subnormal / 64
    best_codes = np.zeros((R, K), dtype=np.uint8)
    W64 = Wg.astype(np.float64)
    for f in factors:
        s = (s0 * np.float32(f))[:, :, None]                # [R, ng, 1]
        codes = lvl = None
        s_eff = None
        for _ in range(2):                                  # LS refit, then as-stored
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.where(s > 0, Wg / np.where(s > 0, s, 1.0), 0.0)
            codes, lvl = nearest_code(x, mags)
            num = np.sum(W64 * lvl, axis=2)
            den = np.sum(lvl.astype(np.float64) ** 2, axis=2)
            s_ls = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
            s_ls = np.maximum(s_ls, 0.0)
            qbyte, s_eff = store_scale(s_ls.astype(np.float32))   # [R, ng]
            s = s_eff[:, :, None].astype(np.float32)
        codes, lvl = nearest_code(np.where(s > 0, Wg / np.where(s > 0, s, 1.0), 0.0), mags)
        sse = np.sum((W64 - lvl * s_eff[:, :, None]) ** 2, axis=2)
        take = sse < best_sse
        if np.any(take):
            best_sse = np.where(take, sse, best_sse)
            best_q = np.where(take, qbyte, best_q)
            best_s = np.where(take, s_eff, best_s)
            bc = codes.reshape(R, K)
            best_codes = np.where(np.repeat(take, GROUP, axis=1), bc, best_codes)
    return best_q, best_s, best_codes


# ------------------------------------------------------------- BF16 io -----
def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint32) << 16).view(np.float32)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """Float32 -> BF16 bits, round-to-nearest-even (ggml-compatible)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) >> 16).astype(np.uint16)


# ---------------------------------------------- minimal safetensors read ---
_ST_DTYPE = {
    "BF16": (np.uint16, 2), "F16": (np.float16, 2), "F32": (np.float32, 4),
    "F64": (np.float64, 8), "I64": (np.int64, 8), "I32": (np.int32, 4),
    "U8": (np.uint8, 1), "I8": (np.int8, 1), "BOOL": (np.uint8, 1),
}


class SafetensorsFile:
    """Read-only minimal safetensors reader (header + mmap-free slice reads;
    handles BF16 without torch).  Tensor bytes are read on demand."""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        with open(self.path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.data_start = 8 + n
        self.meta = self.header.pop("__metadata__", {})
        self.tensors = self.header

    def raw(self, name) -> bytes:
        t = self.tensors[name]
        a, b = t["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.data_start + a)
            return f.read(b - a)

    def array(self, name) -> np.ndarray:
        t = self.tensors[name]
        dt = _ST_DTYPE[t["dtype"]][0]
        a = np.frombuffer(self.raw(name), dtype=dt).reshape(t["shape"])
        return a

    def f32(self, name) -> np.ndarray:
        """Tensor as float32 (BF16 decoded exactly)."""
        t = self.tensors[name]
        if t["dtype"] == "BF16":
            return bf16_to_f32(self.array(name)).astype(np.float32)
        return self.array(name).astype(np.float32)


def load_index(root) -> dict:
    """{tensor_name: shard_filename} from a HF directory's index.json."""
    idx = pathlib.Path(root) / "model.safetensors.index.json"
    if idx.is_file():
        return json.loads(idx.read_text())["weight_map"]
    st = pathlib.Path(root) / "model.safetensors"
    if st.is_file():
        return {n: st.name for n in SafetensorsFile(st).tensors}
    raise FileNotFoundError("%s: no model.safetensors.index.json or model.safetensors" % root)


def sha256_file(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()
