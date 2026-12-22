# -*- coding: utf-8 -*-
"""题四补充：裁剪系数对跨序列识别的影响（455 种三人组合的平均错误数）。需要原始图像库，约 1 分钟。

    python q4_crop_sensitivity.py [--src HeadPoseImageDatabase.tar.gz 或解压目录]
"""
import argparse
from itertools import combinations

import numpy as np

from common import dump
from q4_eigenface import NTE, NTR, TE, nearest, norm, pca, scores
from q4_prepare_data import face_array, load_db

SCALES = [1.0, 1.2, 1.3, 1.5, 1.7, 1.9]


def one(img):
    A = [norm(img[p, 0]) for p in range(15)]; B = [norm(img[p, 1][TE]) for p in range(15)]
    y, yt, err = np.repeat(np.arange(3), NTR), np.repeat(np.arange(3), NTE), []
    for P in combinations(range(15), 3):
        X = np.concatenate([A[p] for p in P]); m, w, U = pca(X)
        k = int(np.searchsorted(np.cumsum(w) / w.sum(), .9) + 1)
        Zt = scores(m, U, np.concatenate([B[p] for p in P]))[0]
        err.append(int((nearest(scores(m, U, X)[0], y, Zt, k)[0] != yt).sum()))
    return float(np.mean(err)), float((np.array(err) <= 1).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--src")
    F, B = load_db(ap.parse_args().src)
    R = []
    for s in SCALES:
        m, q = one(face_array(F, B, s)); R.append({"scale": s, "mean_err": m, "le1": q})
        print(f"裁剪系数 {s}：平均错 {m:.2f} 张，错误不超过 1 张的组合占 {100*q:.1f}%", flush=True)
    dump("q4_crop_sensitivity", R)
