#!/usr/bin/env python3
"""Python 3 port of the TUM associate.py (max_difference 0.02 s, offset 0).
Usage: associate.py depth.txt rgb.txt > associated.txt  (depth first, as the ReFusion README)"""
import sys

def read(path):
    out = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        p = line.replace(',', ' ').split()
        out[float(p[0])] = p[1:]
    return out

a, b = read(sys.argv[1]), read(sys.argv[2])
cand = sorted((abs(ta - tb), ta, tb) for ta in a for tb in b if abs(ta - tb) < 0.02)
used_a, used_b, matches = set(), set(), []
for _, ta, tb in cand:
    if ta in used_a or tb in used_b:
        continue
    used_a.add(ta); used_b.add(tb); matches.append((ta, tb))
for ta, tb in sorted(matches):
    print("%f %s %f %s" % (ta, " ".join(a[ta]), tb, " ".join(b[tb])))
