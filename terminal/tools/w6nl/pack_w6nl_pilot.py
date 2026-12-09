"""pack_w6nl_pilot.py - assemble the w6nl pilot pack from the production pack.

Output dir (new; the production pack is never modified):

  * production pack files copied (hardlinked where the filesystem allows;
    dense.bin/index/tokenizer/...), except the three expert files below,
  * experts.bin (v6 packs are experts.bin-only by construction - w6nl
    blocks cannot be read back out of a GGUF in place; this mirrors the
    NVFP4 forced-`--experts-bin` precedent in iq_pack.py): per layer for
    every expert: pilot layers [gate w6nl | up w6nl | down production
    bytes], all other layers the production blob byte-for-byte,
  * native_experts.txt v6 (written LAST, the pack completion marker;
    5 columns `layer gu_type d_type offset blob_bytes` like the NVFP4
    experts.bin-only lines - see --with-gguf-offsets for the 8-column
    contingency if the engine v6 parser grows one),
  * w6nl_ladder.bin (the fitted ladder, copied from the blocks dir).

Sources for production blobs: the production pack's experts.bin when it
has one, else the GGUF shards cut by the v3/v4 gate/up/down offsets in
its native_experts.txt (--gguf-dir + --gguf-shard1).

Resumable: experts.bin.tmp + experts.bin.tmp.json after every layer
(same pattern as iq_pack.py); a rerun with the same inputs continues
from the last verified layer.  --verify re-reads the finished pack and
checks layout contiguity, blob sizes, pilot gu == fitted blocks, pilot
down == production down, and non-pilot layers byte-identical to
production.  Nothing here knows weight semantics beyond blob slicing.

    python3 pack_w6nl_pilot.py --prod-pack work-w6nl/prod-pack \
        --blocks-dir work-w6nl/blocks --out work-w6nl/pack-pilot \
        --gguf-dir work-w6nl/prod-gguf --gguf-shard1 <...-00001-of-....gguf
    python3 pack_w6nl_pilot.py ... --verify-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w6nl_common as C  # noqa: E402

SKIP_COPY = {"experts.bin", "native_experts.txt", "experts.bin.src.json",
             "experts.bin.tmp", "experts.bin.tmp.json", "dense.bin.tmp"}


def parse_prod_native(path: pathlib.Path):
    """Production native_experts.txt (v3/v4) -> (meta, rows)."""
    lines = path.read_text().splitlines()
    head = lines[0] if lines else ""
    m = re.match(r"# strata native experts v(\d+):", head)
    if not m or int(m.group(1)) not in (3, 4):
        raise ValueError("%s: expected a v3/v4 production table, header is %r" % (path, head[:60]))
    me = re.search(r"n_expert (\d+)", head)
    rows = []
    for ln in lines[1:]:
        if not ln.strip():
            continue
        f = ln.split()
        if len(f) not in (5, 8, 9):
            raise ValueError("%s: line %r has %d columns" % (path, ln, len(f)))
        r = {"layer": int(f[0]), "gu": int(f[1]), "d": int(f[2]),
             "offset": int(f[3]), "blob": int(f[4]), "shards": ["", "", ""]}
        if len(f) >= 8:
            r["gate_off"], r["up_off"], r["down_off"] = int(f[5]), int(f[6]), int(f[7])
        if len(f) == 9:
            parts = f[8].split(",")
            r["shards"] = parts if len(parts) == 3 else [parts[0]] * 3
        rows.append(r)
    rows.sort(key=lambda r: r["layer"])
    if [r["layer"] for r in rows] != list(range(len(rows))):
        raise ValueError("%s: layer ordinals are not contiguous from 0" % path)
    return {"version": int(m.group(1)), "n_expert": int(me.group(1)) if me else None,
            "header": head}, rows


def q6k_row_bytes(k: int) -> int:
    return 210 * k // 256


class ProdBlobs:
    """Production per-expert blobs, from experts.bin or GGUF offsets."""

    def __init__(self, prod_pack, rows, gguf_dir=None, gguf_shard1=None, n_expert=None):
        self.pack = pathlib.Path(prod_pack)
        self.rows = rows
        self.n_expert = n_expert
        self.bin_path = self.pack / "experts.bin"
        self.has_bin = self.bin_path.is_file()
        self.mm_bin = np.memmap(self.bin_path, dtype=np.uint8, mode="r") if self.has_bin else None
        self.gguf_dir = pathlib.Path(gguf_dir) if gguf_dir else None
        self.shard1 = pathlib.Path(gguf_shard1) if gguf_shard1 else None
        self._mm = {}

    def _shard_mm(self, name):
        p = self.shard1 if (name == "" and self.shard1) else (self.gguf_dir / name if name else None)
        if p is None:
            raise ValueError("layer needs the GGUF shard1/default shard: pass --gguf-shard1 (and --gguf-dir)")
        if str(p) not in self._mm:
            self._mm[str(p)] = np.memmap(p, dtype=np.uint8, mode="r")
        return self._mm[str(p)]

    def layer_blob(self, row) -> np.ndarray:
        """[E, blob] production bytes for one layer row."""
        E = self.n_expert
        if self.has_bin:
            o, b = row["offset"], row["blob"]
            return np.asarray(self.mm_bin[o:o + E * b]).reshape(E, b).copy()
        if "gate_off" not in row:
            raise ValueError("layer %d: no experts.bin in the production pack and no GGUF offsets" % row["layer"])
        gate_row = (row["up_off"] - row["gate_off"]) // E
        up_row = (row["down_off"] - row["up_off"]) // E
        down_row = row["blob"] - gate_row - up_row
        parts = []
        for role_i, (key, per) in enumerate((("gate_off", gate_row), ("up_off", up_row), ("down_off", down_row))):
            mm = self._shard_mm(row["shards"][role_i])
            off = row[key]
            parts.append(np.asarray(mm[off:off + E * per]).reshape(E, per).copy())
        return np.concatenate(parts, axis=1)




def copy_pack_tree(src: pathlib.Path, dst: pathlib.Path, force_copy: bool):
    n_link = n_copy = 0
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if rel.parts[0] in SKIP_COPY or p.name.endswith(".tmp") or ".tmp." in p.name:
            continue
        if p.is_symlink():
            data = p.read_bytes()
            q = dst / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_bytes(data)
            n_copy += 1
        elif p.is_dir():
            (dst / rel).mkdir(parents=True, exist_ok=True)
        elif p.is_file():
            q = dst / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            if not force_copy:
                try:
                    os.link(p, q)
                    n_link += 1
                    continue
                except OSError:
                    pass
            shutil.copy2(p, q)
            n_copy += 1
    return n_link, n_copy


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prod-pack", required=True)
    ap.add_argument("--blocks-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gguf-dir", help="dir holding the production GGUF shards (when prod pack has no experts.bin)")
    ap.add_argument("--gguf-shard1", help="the shard-1 GGUF the production pack was cut from")
    ap.add_argument("--layers", default=",".join(map(str, C.PILOT_LAYERS)), help="pilot layer ordinals")
    ap.add_argument("--n-embd", type=int, default=2048)
    ap.add_argument("--n-ff", type=int, default=512)
    ap.add_argument("--copy", action="store_true", help="copy instead of hardlinking pack files")
    ap.add_argument("--with-gguf-offsets", action="store_true",
                    help="emit 8-column v6 lines (production GGUF offsets; pilot gate/up = 0)")
    ap.add_argument("--verify-only", action="store_true", help="no assembly; verify an existing --out pack")
    a = ap.parse_args()
    prod = pathlib.Path(a.prod_pack)
    blocks = pathlib.Path(a.blocks_dir)
    out = pathlib.Path(a.out)
    pilot = [int(x) for x in a.layers.split(",") if x.strip()]
    meta, rows = parse_prod_native(prod / "native_experts.txt")
    E = meta["n_expert"]
    if E is None:
        ap.error("production native_experts.txt header has no n_expert")

    src = ProdBlobs(prod, rows, a.gguf_dir, a.gguf_shard1, E)

    # geometry cross-checks against the production table.  NOTE the units:
    # (up_off-gate_off)//E is the per-EXPERT gate slice (n_ff rows), so the
    # Q6_K expectation is n_ff * row_bytes(n_embd), and the down slice is
    # n_embd * row_bytes(n_ff) - not bare row bytes.
    K, Nff = a.n_embd, a.n_ff
    w6row = C.w6_row_bytes(K)
    problems = []
    prod_rows = {}
    for r in rows:
        if "gate_off" in r:
            gu_row = (r["up_off"] - r["gate_off"]) // E
            dn_row = r["blob"] - 2 * gu_row
        else:
            gu_row = dn_row = None
        prod_rows[r["layer"]] = {"gu_row": gu_row, "dn_row": dn_row, "row": r}
        if gu_row is not None and r["gu"] == 14 and gu_row != Nff * q6k_row_bytes(K):
            problems.append("layer %d: prod gu slice %d != Q6_K slice for K=%d n_ff=%d (%d)" % (r["layer"], gu_row, K, Nff, Nff * q6k_row_bytes(K)))
        if dn_row is not None and r["d"] == 14 and dn_row != K * q6k_row_bytes(Nff):
            problems.append("layer %d: prod dn slice %d != Q6_K slice for n_ff=%d n_embd=%d (%d)" % (r["layer"], dn_row, Nff, K, K * q6k_row_bytes(Nff)))
    if problems:
        for p in problems[:10]:
            print("GEOMETRY MISMATCH:", p)
        return 1
    # dn_row per pilot layer (for blob sizing), from offsets or the type table
    def dn_row_of(r):
        pr = prod_rows[r["layer"]]
        if pr["dn_row"] is not None:
            return pr["dn_row"]
        if r["d"] == 14:
            return K * q6k_row_bytes(Nff)   # per-expert down slice: n_embd rows
        raise ValueError("layer %d: down type %d row size unknown; pack needs GGUF offsets or type 14" %
                         (r["layer"], r["d"]))

    out_blobs = {}
    for r in rows:
        L = r["layer"]
        if L in pilot:
            out_blobs[L] = 2 * Nff * w6row + dn_row_of(r)
        else:
            out_blobs[L] = r["blob"]

    def build_layer(L):
        r = rows[L]
        if L not in pilot:
            return src.layer_blob(r).tobytes()
        blk = np.memmap(blocks / ("w6_blocks_L%d.bin" % L), dtype=np.uint8, mode="r")
        want = E * 2 * Nff * w6row
        if blk.size != want:
            raise ValueError("layer %d: blocks file is %d B, want %d (E=%d, subset fit? canonical name required)"
                             % (L, blk.size, want, E))
        gu = np.asarray(blk).reshape(E, 2 * Nff * w6row)
        dn = dn_row_of(r)
        prod_blob = src.layer_blob(r)
        gu_row_prod = prod_blob.shape[1] - dn
        if gu_row_prod <= 0 or gu_row_prod % 2:
            raise ValueError("layer %d: cannot split production blob %d B into gu|down (dn %d)" % (L, prod_blob.shape[1], dn))
        down = prod_blob[:, gu_row_prod:]
        return np.concatenate([gu, down], axis=1).tobytes()

    if a.verify_only:
        return verify(out, rows, prod_rows, build_layer, pilot, E, Nff, w6row, a)

    out.mkdir(parents=True, exist_ok=True)
    n_link, n_copy = copy_pack_tree(prod, out, a.copy)
    print("pack files: %d hardlinked, %d copied" % (n_link, n_copy))
    ladder_src = blocks / "w6nl_ladder.bin"
    if not ladder_src.is_file():
        print("no ladder at %s (run fit_w6nl.py --ladder-out first)" % ladder_src)
        return 1
    C.load_ladder(ladder_src)  # validate shape/symmetry loud before writing 26 GB

    want = {"prod_native_sha": C.sha256_file(prod / "native_experts.txt"),
            "ladder_sha": C.sha256_file(ladder_src),
            "prod_experts_bin": (src.bin_path.stat().st_size if src.has_bin else None),
            "geometry": [K, Nff, E], "pilot": pilot}
    tmp = out / "experts.bin.tmp"
    prog = out / "experts.bin.tmp.json"
    offsets = {}
    off = 0
    for r in rows:
        offsets[r["layer"]] = off
        off += out_blobs[r["layer"]] * E
    total = off
    done = 0
    layer_hashes = []
    if tmp.is_file() and prog.is_file():
        note = json.loads(prog.read_text())
        if note.get("want") == want and isinstance(note.get("layers"), int):
            k = note["layers"]
            if 0 < k <= len(rows) and tmp.stat().st_size >= (offsets[rows[k]["layer"]] if k < len(rows) else total):
                # verify the last kept layer byte-for-byte before trusting it
                want_bytes = build_layer(rows[k - 1]["layer"])
                o = offsets[rows[k - 1]["layer"]]
                with open(tmp, "rb") as f:
                    f.seek(o)
                    kept = f.read(len(want_bytes))
                if kept == want_bytes:
                    done = k
                    layer_hashes = note.get("hashes", [])[:k]
                    print("resuming: keeping first %d of %d layers" % (done, len(rows)), flush=True)
    if not tmp.is_file() or done == 0:
        if tmp.exists() and done == 0:
            print("earlier partial experts.bin.tmp does not match these inputs; restarting it")
    with open(tmp, "r+b" if done else "wb") as fo:
        if done:
            fo.truncate(offsets[rows[done]["layer"]] if done < len(rows) else total)
            fo.seek(offsets[rows[done]["layer"]] if done < len(rows) else total)
        for r in rows[done:]:
            L = r["layer"]
            data = build_layer(L)
            assert len(data) == out_blobs[L] * E
            fo.write(data)
            fo.flush()
            os.fsync(fo.fileno())
            layer_hashes.append(hashlib.sha256(data).hexdigest())
            note = {"want": want, "layers": L + 1, "hashes": layer_hashes}
            pj = out / "experts.bin.tmp.json.new"
            pj.write_text(json.dumps(note) + "\n")
            pj.replace(prog)
            print("layer %2d %s blob %8d" % (L, "w6nl" if L in pilot else "prod", out_blobs[L]), flush=True)
    (out / "experts.bin.tmp").replace(out / "experts.bin")
    prog.unlink(missing_ok=True)
    shutil.copy2(ladder_src, out / "w6nl_ladder.bin")

    head = ("# strata native experts v6: layer gu_type d_type offset blob_bytes%s "
            "(n_expert %d, total %d; offsets are within experts.bin beside this file; "
            "gu_type 150 = w6nl for pilot layers, see w6nl_ladder.bin)\n" %
            (" gate_off up_off down_off" if a.with_gguf_offsets else "", E, total))
    lines = [head]
    for r in rows:
        L = r["layer"]
        gu = C.TYPE_ID_W6NL if L in pilot else r["gu"]
        line = "%d %d %d %d %d" % (L, gu, r["d"], offsets[L], out_blobs[L])
        if a.with_gguf_offsets:
            if L in pilot:
                line += " 0 0 %d" % r.get("down_off", 0)
            else:
                line += " %d %d %d" % (r.get("gate_off", 0), r.get("up_off", 0), r.get("down_off", 0))
        lines.append(line + "\n")
    (out / "native_experts.txt").write_text("".join(lines))
    manifest = {"want": want, "total_bytes": total, "layer_sha256": layer_hashes,
                "pilot_layers": pilot, "with_gguf_offsets": bool(a.with_gguf_offsets)}
    (out / "pack_w6nl_pilot.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("pack complete: %s/experts.bin %.3f GiB, native_experts.txt v6 written last" % (out, total / 2 ** 30))
    return verify(out, rows, prod_rows, build_layer, pilot, E, Nff, w6row, a)


def verify(out, rows, prod_rows, build_layer, pilot, E, Nff, w6row, a) -> int:
    out = pathlib.Path(out)
    binp = out / "experts.bin"
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + msg)
        ok = ok and bool(cond)

    if not binp.is_file():
        print("FAIL experts.bin missing")
        return 1
    # parse the v6 table directly (parse_prod_native only accepts v3/v4)
    lines = (out / "native_experts.txt").read_text().splitlines()
    m = re.match(r"# strata native experts v6:", lines[0])
    check(m is not None, "native_experts.txt header is v6")
    mt = re.search(r"total (\d+)", lines[0])
    total_hdr = int(mt.group(1)) if mt else -1
    r6 = []
    for ln in lines[1:]:
        if ln.strip():
            f = ln.split()
            r6.append((int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4])))
    size = binp.stat().st_size
    check(total_hdr == size, "header total %d == experts.bin size %d" % (total_hdr, size))
    contig = all(r6[i][3] + r6[i][4] * E == r6[i + 1][3] for i in range(len(r6) - 1)) and (not r6 or r6[0][3] == 0)
    check(contig, "layer offsets contiguous from 0")
    check(len(r6) == len(rows), "layer count %d == production %d" % (len(r6), len(rows)))
    mm = np.memmap(binp, dtype=np.uint8, mode="r")
    for (L, gu, d, off6, blob6) in r6:
        r = rows[L]
        if L in pilot:
            check(gu == C.TYPE_ID_W6NL, "layer %d gu_type == 150 (w6nl)" % L)
        else:
            check(gu == r["gu"] and blob6 == r["blob"], "layer %d non-pilot type/blob match production" % L)
        want = build_layer(L)
        got = bytes(mm[off6:off6 + len(want)])
        check(got == want, "layer %d bytes == assembled expectation (blocks/production)" % L)
    lad = out / "w6nl_ladder.bin"
    check(lad.is_file() and lad.stat().st_size == 256, "w6nl_ladder.bin present (256 B)")
    if lad.is_file():
        try:
            C.load_ladder(lad)
            check(True, "ladder parses as a symmetric 32-magnitude table")
        except Exception as e:
            check(False, "ladder parses: %s" % e)
    print("VERIFY %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
