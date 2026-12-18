#!/usr/bin/env python3
"""check_unreacted_v2.py - did an (uncured) Tg run react? Compare a reference data file with end-of-run data files.

Prints unpaired electrons, C=C/C=O pi pairs, overcoordinated atoms and heavy-atom bonds formed/broken vs the reference.
Usage: python check_unreacted_v2.py <ref.data> <end1.data> [end2.data ...]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import network_tools as nt  # noqa: E402
from radical_count_v2 import state, heavy_bonds  # noqa: E402


def summary(path):
    fr = nt.read_data(path); G = nt.build_bonds(fr)
    return state(fr, G), heavy_bonds(fr, G)


def main():
    ref, ends = sys.argv[1], sys.argv[2:]
    s0, b0 = summary(ref)
    print(f"{ref:32s} unpaired {s0['unpaired']:4d}  pi pairs {s0['pi_pairs']:4d}  over {s0['overcoordinated']}")
    for f in ends:
        s, b = summary(f)
        print(f"{f:32s} unpaired {s['unpaired']:4d}  pi pairs {s['pi_pairs']:4d}  over {s['overcoordinated']}"
              f"  heavy bonds +{len(b - b0)} / -{len(b0 - b)}")


if __name__ == "__main__":
    main()
