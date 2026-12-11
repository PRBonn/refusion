#!/usr/bin/env python3
"""ATE RMSE (TUM-style: associate by timestamp, rigid Horn/Umeyama alignment, no scale).
Usage: eval_ate.py groundtruth.txt result.txt"""
import sys
import numpy as np

def read(path):
    d = {}
    for line in open(path):
        if line.startswith('#') or not line.strip():
            continue
        p = [float(x) for x in line.split()]
        d[p[0]] = np.array(p[1:4])
    return d

gt, est = read(sys.argv[1]), read(sys.argv[2])
gk = np.array(sorted(gt))
pairs = []
for t in sorted(est):
    i = np.argmin(abs(gk - t))
    if abs(gk[i] - t) < 0.02:
        pairs.append((est[t], gt[gk[i]]))
E = np.array([p[0] for p in pairs]).T
G = np.array([p[1] for p in pairs]).T
me, mg = E.mean(1, keepdims=True), G.mean(1, keepdims=True)
U, _, Vt = np.linalg.svd((G - mg) @ (E - me).T)
S = np.eye(3)
if np.linalg.det(U @ Vt) < 0:
    S[2, 2] = -1
R = U @ S @ Vt
err = np.linalg.norm(R @ (E - me) + mg - G, axis=0)
dist = np.sum(np.linalg.norm(np.diff(G, axis=1), axis=0))
print("pairs=%d gt_path_length=%.3f m" % (len(pairs), dist))
print("ATE_RMSE=%.4f m mean=%.4f median=%.4f max=%.4f" % (
    np.sqrt(np.mean(err ** 2)), err.mean(), np.median(err), err.max()))
