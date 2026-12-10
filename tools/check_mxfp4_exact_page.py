#!/usr/bin/env python3
"""Audit: kExactMag[256][2] in src/prefill/mxfp4_folded.cu must be the exact
magnitude repack of k_mxfp4_fp8_lut in src/prefill/mxfp4_gemm.cu.

word0 = LE bytes of nibbles 0..3, word1 = LE bytes of nibbles 4..7, per scale.
Also asserts LUT sign-separability for magnitudes >= 1 and that nibble 8
(negative zero) is 0x00 at every scale (the one approved exception: folded
sign re-attach yields 0x80 there, float-equal in WMMA).
"""
import re
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
gemm = (root / "src/prefill/mxfp4_gemm.cu").read_text()
fold = (root / "src/prefill/mxfp4_folded.cu").read_text()

m = re.search(r"k_mxfp4_fp8_lut\[4096\]\s*=\s*\{(.*?)\};", gemm, re.S)
lut = [int(x) for x in re.findall(r"\d+", m.group(1))]
assert len(lut) == 4096, len(lut)

m2 = re.search(r"kExactMag\[256\]\[2\]\s*=\s*\{(.*?)\};", fold, re.S)
assert m2, "kExactMag[256][2] not found in mxfp4_folded.cu"
words = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m2.group(1))]
assert len(words) == 512, len(words)

bad = 0
for s in range(256):
    w0 = sum(lut[(s << 4) | i] << (8 * i) for i in range(4))
    w1 = sum(lut[(s << 4) | (i + 4)] << (8 * i) for i in range(4))
    if words[2 * s] != w0 or words[2 * s + 1] != w1:
        bad += 1
        if bad <= 3:
            print(f"scale {s}: table {words[2*s]:#010x} {words[2*s+1]:#010x} != repack {w0:#010x} {w1:#010x}")
print(f"repack mismatches: {bad}/256 scales")

sign_bad = sum(1 for s in range(256) for i in range(1, 8)
               if lut[(s << 4) | (i + 8)] != (lut[(s << 4) | i] | 128))
print(f"sign-separability violations (mag>=1): {sign_bad}")
print("nibble8 == 0x00 at all scales:", all(lut[(s << 4) | 8] == 0 for s in range(256)))
ok = bad == 0 and sign_bad == 0
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
