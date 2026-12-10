#!/usr/bin/env python3
"""Task C clean-baseline rerun: wait for load1m<3.0 OUTSIDE the flock, then per-arm
flock workers p0 then r1 (cold protocol) via run_clean_seq.py --worker.
Re-checks load before the second arm (again outside the flock)."""
import os, subprocess, time
from pathlib import Path

WT = Path("/var/home/aaltamirano/Documents/GitHub/wt-opt-c")
BENCH = WT / "bench-c"
LOCK = "/var/home/aaltamirano/strata-bench.lock"

def wait_quiet(arm):
    while True:
        l1, l5, l15 = os.getloadavg()
        print(f"[{arm}] load1m={l1:.2f} (5m {l5:.2f}, 15m {l15:.2f}) {'<3.0 GO' if l1 < 3.0 else 'waiting, no lock held'}", flush=True)
        if l1 < 3.0: return
        time.sleep(15)

def main():
    for arm in ["p0", "r1"]:
        wait_quiet(arm)
        cmd = f"cd {WT} && python3 {BENCH}/run_clean_seq.py --worker --arm {arm}"
        print(f"[{arm}] taking flock per-arm: {cmd}", flush=True)
        rc = subprocess.run(["flock", "-w", "3600", LOCK, "-c", cmd]).returncode
        print(f"[{arm}] flock released rc={rc} load1m={os.getloadavg()[0]:.2f}", flush=True)
    print("P0_RERUN DONE", flush=True)

if __name__ == "__main__":
    main()
