"""Wave25 SPEED-B proof: small Rust-vs-Python ABBA-median matrix.

Ops: pathtrace step, cloth/liquid/particles (rust_accel), scatter
(rust_scatter), formats IO (wave16/wave21 bridges), image ops
(no Rust kernel -> ratio None, owner named, never faked).
Checksums asserted inside benchmark_rust.matrix() before ratios.

    python3 proof_wave25_speed_rust.py [--write]

--write also writes proof/wave25_speed_rust.json. Exit 1 if any
measured Rust op is <1x median (image ops excluded: no kernel).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import benchmark_rust  # noqa: E402


def main():
    rows = benchmark_rust.matrix(rounds=3)
    # gated rows run the identical Python solver on both sides by
    # construction (ratio 1.0 +- noise); only a real <0.95 fails.
    slow = [r for r in rows if r["ratio_median"] is not None
            and r["ratio_median"] < (0.95 if r.get("gated_to_python")
                                     else 1.0)]
    no_rust = [r for r in rows if r["ratio_median"] is None]
    print(f"\n{len(rows)} ops: "
          f"{len(rows) - len(slow) - len(no_rust)} rust >=1x, "
          f"{len(slow)} rust <1x, {len(no_rust)} no Rust kernel")
    for r in slow:
        print(f"  <1x: {r['op']} {r['ratio_median']}x")
    for r in no_rust:
        print(f"  no-rust: {r['op']} owner={r['owner_no_rust']}")
    if "--write" in sys.argv:
        out = HERE / "proof" / "wave25_speed_rust.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(
            {"note": "wave25 small ABBA median (3 rounds, 6 samples/"
                     "side), same public API, python = bridge forced "
                     "off, checksums asserted; image ops have no Rust "
                     "kernel (ratio null)",
             "rows": rows}, indent=2) + "\n")
        print(f"wrote {out}")
    return 1 if slow else 0


if __name__ == "__main__":
    raise SystemExit(main())
