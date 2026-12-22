# -*- coding: utf-8 -*-
"""题四：特征脸（PCA）人脸检测与识别，以及 PCA 与 SVD 的比较。运行：python q4_eigenface.py

训练集：Pointing'04 库第 1、2、3 号人，拍摄序列 1，每人 3N=30 张（30 个不同姿态）；
测试集：同三人的拍摄序列 2（另一次独立拍摄），每人 N=10 张；另加 30 张非人脸图像。
维数 k 与人脸判别阈值只由训练集留一交叉验证确定。背景类样本来自第 4–15 号人的场景裁片，与测试集无重叠。
"""
import csv
import itertools
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from common import (AQUA, BLUE, DATA, INK, INK2, MUTED, ORANGE, RES, YELLOW, dump, panel, plt, save, setup_style)

SZ, NTR, NTE, SIG, LAM = 64, 30, 10, 0.5, 0.1             # 图像边长、每人训练/测试张数、高斯窗宽、正则化系数
TE = np.linspace(0, 20, NTE).round().astype(int)          # 测试姿态：21 个网格姿态中均匀取 10 个
KS = np.arange(1, 81)
KD = [2, 3, 5, 8, 10, 15, 20, 25, 32, 40, 50, 60]          # 检验人脸判别随 k 变化时使用的维数


def norm(img, sig=SIG):
    """展平；按中心高斯窗 g（标准差 sig×边长）加权去均值、归一化对比度，再乘窗以压低背景（Turk–Pentland）。"""
    X = img.reshape(len(img), -1).astype(float)
    c = (np.arange(SZ) - (SZ-1)/2) / SZ
    g = np.ones(SZ*SZ) if sig is None else np.exp(-(c[:, None]**2 + c[None]**2) / (2*sig**2)).ravel()
    q = g**2 / (g**2).sum()
    X -= (X @ q)[:, None]
    X /= np.sqrt(X**2 @ q)[:, None]
    return X * g / np.sqrt((g**2).mean())                  # 每幅图的均方值为 1


def pca(X):
    """快照法：对 n×n 的 Gram 矩阵作特征分解，得到协方差 C=Xc^T Xc/(n-1) 的非零特征对。"""
    m = X.mean(0); Xc = X - m; n = len(X)
    w, V = np.linalg.eigh(Xc @ Xc.T / (n - 1))              # n×n，特征值与协方差的非零特征值相同
    w, V = w[::-1][:n-1], V[:, ::-1][:, :n-1]
    U = Xc.T @ V / np.sqrt(w * (n - 1))                    # d×(n-1)，列为单位正交特征脸
    return m, w, U


def scores(m, U, X):
    """返回系数 Z 与各维数 k 下的重构均方误差（到人脸子空间的距离）。"""
    Xc = X - m; Z = Xc @ U
    dffs = ((Xc**2).sum(1, keepdims=True) - np.cumsum(Z**2, 1)) / X.shape[1]
    return Z, np.maximum(dffs, 0)


def nearest(Z, y, Zt, k):
    d = ((Zt[:, None, :k] - Z[None, :, :k])**2).sum(2)
    return y[d.argmin(1)], np.sqrt(d.min(1))


def centroid(Z, y, Zt, k):
    c = np.array([Z[y == j, :k].mean(0) for j in np.unique(y)])
    return ((Zt[:, None, :k] - c[None])**2).sum(2).argmin(1)


def feature(mdl, X, k):
    """φ(x)=(z_1,…,z_k,‖残差‖)/√d，于是 ‖φ(x)-φ(y)‖² = δ²(x,y)+(e_x-e_y)²，同时包含子空间内、外两种距离。"""
    m, _, U = mdl; Z = (X - m) @ U[:, :k]
    e2 = np.maximum(((X - m)**2).sum(1) - (Z**2).sum(1), 0)
    return np.c_[Z, np.sqrt(e2)] / np.sqrt(X.shape[1])


def sqdist(P, Q):
    return np.maximum((P**2).sum(1)[:, None] + (Q**2).sum(1)[None] - 2 * P @ Q.T, 0)


def kls_fit(Ff, Fb, lam=LAM):
    """核正则化最小二乘：人脸标 -1、背景标 +1，两类等权；解 (K + λW^{-1}/n) α = t。返回打分函数，越大越不像人脸。"""
    F = np.vstack([Ff, Fb]); nf, nb = len(Ff), len(Fb); n = nf + nb
    t = np.r_[-np.ones(nf), np.ones(nb)]; winv = np.r_[np.full(nf, 2.0*nf), np.full(nb, 2.0*nb)]
    s2 = np.median(sqdist(Ff, Fb))
    al = cho_solve(cho_factor(np.exp(-sqdist(F, F) / s2) + np.diag(lam * winv / n)), t)
    return lambda G: np.exp(-sqdist(G, F) / s2) @ al


def main():
    setup_style()
    if not all((DATA / f).exists() for f in ("pointing04_crops.npz", "nonface.npz")):      # 首次运行且未附数据时，下载原库并裁剪
        import q4_prepare_data
        q4_prepare_data.main()
    D = np.load(DATA / "pointing04_crops.npz"); img, poses = D["img"], D["poses"]
    NF = dict(np.load(DATA / "nonface.npz")); nf_img, nf_name = NF["img"], NF["name"]
    Xtr = norm(np.concatenate([img[p, 0] for p in range(3)])); ytr = np.repeat(np.arange(3), NTR)
    Xte = norm(np.concatenate([img[p, 1][TE] for p in range(3)])); yte = np.repeat(np.arange(3), NTE)
    Xnf = norm(nf_img); n, d = Xtr.shape
    m, w, U = pca(Xtr); cum = np.cumsum(w) / w.sum()
    Z, _ = scores(m, U, Xtr); Zt, Et = scores(m, U, Xte); Zn, En = scores(m, U, Xnf)

    # ---------------- 留一交叉验证：选 k 与阈值
    cv_err, cv_err_c, cv_e, cv_d = np.zeros(len(KS)), np.zeros(len(KS)), np.zeros((n, len(KS))), np.zeros((n, len(KS)))
    Xbg, loo_mdl = norm(NF["background"]), []
    for i in range(n):
        tr = np.arange(n) != i
        mi, wi, Ui = pca(Xtr[tr]); Zi, _ = scores(mi, Ui, Xtr[tr]); zi, ei = scores(mi, Ui, Xtr[i:i+1])
        dc = np.cumsum((zi - Zi)**2, 1)
        cv_err += ytr[tr][dc[:, KS-1].argmin(0)] != ytr[i]
        cv_err_c += [centroid(Zi, ytr[tr], zi, k)[0] != ytr[i] for k in KS]
        cv_e[i] = ei[0, KS-1]; cv_d[i] = dc[:, KS-1].min(0) / d
        loo_mdl.append((mi, wi, Ui))
    best = cv_err.min()
    k = int(max(KS[cv_err == best][0], np.searchsorted(cum, 0.90) + 1))       # 识别误差最小且累计方差 ≥90%
    lim = lambda v: v.mean(0) + 4 * v.std(0, ddof=1)
    taus, tauds = lim(cv_e), lim(cv_d); tau, taud = taus[k-1], tauds[k-1]
    # 经典判据：e²≤τ_e（离人脸子空间近）且 δ²≤τ_d（子空间内离某张训练人脸近）；δ² 为最近邻距离平方/d
    nnd = lambda ZZ: np.array([nearest(Z, ytr, ZZ, q)[1]**2 / d for q in KS]).T
    Dt, Dn = nnd(Zt), nnd(Zn)
    two = lambda E, Dd: (E[:, KS-1] <= taus) & (Dd <= tauds)                 # 样本 × k

    def detector(q, lam=LAM, bg=slice(None)):
        """训练核最小二乘判别器，阈值取训练人脸留一得分的均值 + 4 倍标准差。"""
        tr = ~np.eye(n, dtype=bool)
        lo = np.array([kls_fit(feature(M_, Xtr[tr[i]], q), feature(M_, Xbg[bg], q), lam)(feature(M_, Xtr[i:i+1], q))[0]
                       for i, M_ in enumerate(loo_mdl)])
        g = kls_fit(feature((m, w, U), Xtr, q), feature((m, w, U), Xbg[bg], q), lam)
        return (lambda X: g(feature((m, w, U), X, q))), lim(lo), lo
    score, taur, cv_r = detector(k)

    # ---------------- 测试
    pred, dist = nearest(Z, ytr, Zt, k)
    e_te, e_nf = Et[:, k-1], En[:, k-1]
    d_te, d_nf = Dt[:, k-1], Dn[:, k-1]
    r_te, r_nf = score(Xte), score(Xnf)
    miss, false = r_te > taur, r_nf <= taur
    stage = {"e": [int((e_te > tau).sum()), int((e_nf <= tau).sum())], "e+d": [int((~two(Et, Dt)[:, k-1]).sum()), int(two(En, Dn)[:, k-1].sum())],
             "kls": [int(miss.sum()), int(false.sum())]}                      # [漏检, 误收]
    wrong = pred != yte
    total = int((wrong | miss).sum() + false.sum())
    te_err_k = np.array([(nearest(Z, ytr, Zt, q)[0] != yte).sum() for q in KS])
    te_err_c = np.array([(centroid(Z, ytr, Zt, q) != yte).sum() for q in KS])
    allerr, bylam = [], {}
    ex = ThreadPoolExecutor(min(32, os.cpu_count() or 4))                     # 下面各组实验互相独立，线程池并行
    def one(q=k, lam=LAM, bg=slice(None)):
        g_, t_, _ = detector(q, lam, bg); return g_(Xte) > t_, g_(Xnf) <= t_
    LAMS = (.01, .03, .1, .3, 1.)
    for q, (a_, b_) in zip(KD, ex.map(one, KD)):
        allerr.append(int((a_ | (nearest(Z, ytr, Zt, q)[0] != yte)).sum() + b_.sum()))
    for lam, (a_, b_) in zip(LAMS, ex.map(lambda v: one(lam=v), LAMS)): bylam[lam] = [int(a_.sum()), int(b_.sum())]
    # 独立检验：450 张未参与训练的非人脸；序列 2 中未用作测试的其余 60 张人脸；另外 12 人的人脸
    def check(X):
        z_, e_ = scores(m, U, X); return z_, score(X) <= taur, two(e_, nnd(z_))[:, k-1], e_[:, k-1] <= tau
    rate = lambda *v: [int(x.sum()) for x in v]
    _, *fp = check(norm(NF["check_public"])); _, *fs = check(norm(NF["check_scene"]))
    rest = np.setdiff1d(np.arange(30), TE); zr, *fr = check(norm(np.concatenate([img[p, 1][rest] for p in range(3)])))
    _, *fo = check(norm(img[3:].reshape(-1, SZ, SZ)))
    indep = {"order": ["kls", "e+d", "e"], "public_n": 300, "public_accept": rate(*fp), "scene_n": 150, "scene_accept": rate(*fs),
             "rest_n": len(zr), "rest_miss": [len(zr) - v for v in rate(*fr)], "other_n": len(fo[0]), "other_accept": rate(*fo),
             "rest_id_err": int((nearest(Z, ytr, zr, k)[0] != np.repeat(np.arange(3), len(rest))).sum())}
    # 背景样本重抽样 60 次（每次从 600 张中取 300 张）：总错误数的分布
    rb, boot = np.random.default_rng(5), []
    for a_, b_ in ex.map(lambda ix: one(bg=ix), [rb.choice(600, 300, replace=False) for _ in range(60)]):
        boot.append([a_.sum(), b_.sum()])
    boot = np.array(boot); bt = boot.sum(1) + int(wrong.sum())
    bootinfo = {"hist_total": np.bincount(bt), "mean_total": bt.mean(), "le1": (bt <= 1).mean(), "mean_miss": boot[:, 0].mean(), "mean_false": boot[:, 1].mean()}
    with open(RES / "q4_test_predictions.csv", "w", newline="", encoding="utf-8-sig") as fp:
        wr = csv.writer(fp); wr.writerow(["图像", "俯仰", "偏航", "真实类别", "重构误差", "是否判为人脸", "识别结果", "最近邻距离δ²", "判别得分f", "是否正确"])
        for i in range(len(yte)):
            t, a = poses[TE[i % NTE]]
            wr.writerow([f"P{yte[i]+1}-{i%NTE+1}", t, a, yte[i]+1, f"{e_te[i]:.4f}", "否" if miss[i] else "是", pred[i]+1, f"{d_te[i]:.4f}", f"{r_te[i]:.3f}",
                         "错" if wrong[i] or miss[i] else "对"])
        for i, nm in enumerate(nf_name): wr.writerow([nm, "", "", "非人脸", f"{e_nf[i]:.4f}", "是" if false[i] else "否", "", f"{d_nf[i]:.4f}", f"{r_nf[i]:.3f}", "错" if false[i] else "对"])

    with open(RES / "q4_eigenvalues.csv", "w", newline="", encoding="utf-8-sig") as fp:
        wr = csv.writer(fp); wr.writerow(["序号", "特征值", "方差占比", "累计占比"])
        for i in range(n-1): wr.writerow([i+1, f"{w[i]:.6f}", f"{w[i]/w.sum():.6f}", f"{cum[i]:.6f}"])
    np.savez_compressed(RES / "q4_eigenfaces.npz", mean=m.astype(np.float32), eigenvalues=w, eigenvectors=U.T.astype(np.float32))

    # ---------------- 一张测试图像的完整计算过程（人 1，俯仰 0°、偏航 15°）
    i0 = 5; dd = ((Zt[i0, :k] - Z[:, :k])**2).sum(1) / d; o = dd.argsort()[:5]
    example = {"index": i0, "pose": poses[TE[i0]], "z": Zt[i0, :k], "xc2": ((Xte[i0] - m)**2).sum(), "z2": (Zt[i0, :k]**2).sum(), "e2": e_te[i0],
               "nn_index": o, "nn_person": ytr[o] + 1, "nn_pose": poses[o % NTR], "nn_delta2": dd[o], "best_by_person": [dd[ytr == c].min() for c in range(3)], "f": r_te[i0]}

    # ---------------- 主成分含义：各主成分得分与身份、姿态的关系
    pan, tilt = np.tile(poses[:, 1], 3), np.tile(poses[:, 0], 3)
    r2 = lambda t_, z: np.corrcoef(t_, z)[0, 1]**2
    eta = lambda z: sum(NTR * (z[ytr == c].mean() - z.mean())**2 for c in range(3)) / ((z - z.mean())**2).sum()
    meaning = np.array([[eta(Z[:, j]), r2(pan, Z[:, j]), r2(tilt, Z[:, j])] for j in range(10)])

    # ---------------- 稳健性：455 种三人组合、交换训练/测试序列、15 人识别
    def triple(P, a, b, kk, sig=SIG):
        A = norm(np.concatenate([img[p, a] for p in P]), sig); T = norm(np.concatenate([img[p, b][TE] for p in P]), sig)
        y = np.repeat(np.arange(len(P)), NTR); yt = np.repeat(np.arange(len(P)), NTE)
        mm, _, UU = pca(A); ZZ, _ = scores(mm, UU, A); ZT, _ = scores(mm, UU, T)
        return int((nearest(ZZ, y, ZT, kk)[0] != yt).sum())
    combos = list(itertools.combinations(range(15), 3))
    trial = lambda s_: np.array(list(ex.map(lambda P: triple(P, 0, 1, k, s_), combos)))
    tri = trial(SIG)
    rob = {"tri_mean": tri.mean(), "tri_hist": np.bincount(tri), "tri_le1": (tri <= 1).mean(), "swap_123": triple((0, 1, 2), 1, 0, k),
           "window": {str(s_): (lambda v: [v.mean(), (v <= 1).mean()])(trial(s_)) for s_ in (None, .4, .7)},
           "all15_err": {q: triple(range(15), 0, 1, q) for q in (10, 20, 40, 80, 160)}, "all15_n": 15 * NTE}

    # ---------------- PCA 与 SVD
    Xc = Xtr - m; T = {}
    t0 = time.perf_counter(); C = Xc.T @ Xc / (n - 1); wc, Vc = np.linalg.eigh(C); T["协方差特征分解"] = time.perf_counter() - t0
    wc, Vc = wc[::-1], Vc[:, ::-1]
    t0 = time.perf_counter(); pca(Xtr); T["快照法"] = time.perf_counter() - t0
    t0 = time.perf_counter(); _, s, Vt = np.linalg.svd(Xc, full_matrices=False); T["SVD"] = time.perf_counter() - t0
    sv = {"time_s": T, "eig_rel_diff": np.abs(s[:n-1]**2/(n-1) - w).max() / w[0],
          "vec_align_min": np.abs((Vt[:n-1] * U.T).sum(1)).min(), "Cv_residual": np.linalg.norm(C @ U - U * w, axis=0).max(),
          "orth_err": np.abs(U.T @ U - np.eye(n-1)).max(), "s_last": s[-1], "s_first": s[0], "wc_last": wc[n-1],
          "wc_neg": int((wc < 0).sum()), "s_from_C_last": float(np.sqrt(abs(wc[n-1]) * (n-1)))}
    # 数值精度：构造奇异值已知的矩阵，比较两条路线
    rg = np.random.default_rng(1); q1, _ = np.linalg.qr(rg.standard_normal((400, 40))); q2, _ = np.linalg.qr(rg.standard_normal((40, 40)))
    st = np.logspace(0, -14, 40); M = q1 * st @ q2.T
    acc = {"true": st, "svd": np.linalg.svd(M, compute_uv=False), "eig": np.sqrt(np.abs(np.linalg.eigvalsh(M.T @ M)[::-1]))}
    # 不去均值的 SVD
    _, su, Vu = np.linalg.svd(Xtr, full_matrices=False)
    sv["uncentered_v1_vs_mean"] = abs(Vu[0] @ m) / np.linalg.norm(m)
    sv["uncentered_energy1"] = su[0]**2 / (su**2).sum()
    un_err = np.array([(nearest(Xtr @ Vu.T, ytr, Xte @ Vu.T, q)[0] != yte).sum() for q in KS])
    # 压缩：单幅图像 SVD 与跨图像 PCA，相同“每图存储数”下的重构误差
    raw_te = Xte.reshape(-1, SZ, SZ); rk = np.arange(1, 17)
    e_svd = np.array([[((im - (lambda u, s_, v: u[:, :r]*s_[:r] @ v[:r])(*np.linalg.svd(im)))**2).mean() for r in rk] for im in raw_te]).mean(0)

    R = {"example": example, "eigvec_px": U[2016:2020, :4], "n": n, "d": d, "k": k, "tau": tau, "taud": taud, "taur": taur, "stage": stage, "indep": indep, "boot": bootinfo, "d_te": d_te, "d_nf": d_nf, "r_te": r_te, "r_nf": r_nf,
         "missed": [f"P{yte[i]+1}-{i%NTE+1} pose {poses[TE[i%NTE]].tolist()}" for i in np.nonzero(miss)[0]], "accepted": nf_name[false], "cum": cum, "eig": w, "k90": int(np.searchsorted(cum, .9)+1), "k95": int(np.searchsorted(cum, .95)+1),
         "cv_err": cv_err, "cv_err_centroid": cv_err_c, "cv_e_mean": cv_e[:, k-1].mean(), "cv_e_std": cv_e[:, k-1].std(ddof=1), "cv_e_max": cv_e[:, k-1].max(),
         "id_errors": int(wrong.sum()), "miss": int(miss.sum()), "false_accept": int(false.sum()), "total_errors": total,
         "e_te": e_te, "e_nf": e_nf, "nf_name": nf_name, "test_err_by_k": te_err_k, "test_err_centroid_by_k": te_err_c, "total_err_by_k": dict(zip(KD, allerr)), "err_by_lambda": bylam,
         "confusion": np.array([[((pred == b) & (yte == a)).sum() for b in range(3)] for a in range(3)]), "poses_test": poses[TE],
         "pc_meaning_eta_pan_tilt": meaning, "robust": rob, "svd": sv, "uncentered_err_by_k": un_err, "eigvec_head": U[:6, :5],
         "single_svd": {"rank": rk, "storage": rk*(2*SZ+1), "mse": e_svd}, "pca_mse_test": Et.mean(0)[:80]}
    dump("q4_results", R)
    figures(D, img, poses, m, w, U, cum, Z, Zt, Zn, Et, En, ytr, yte, pan, tilt, k, tau, taus, cv_err, cv_err_c, te_err_k, te_err_c, allerr,
            Xtr, Xte, Xnf, nf_name, pred, e_te, e_nf, cv_e, tri, acc, rk, e_svd, meaning, cv_d, d_te, d_nf, taud, miss, false, cv_r, r_te, r_nf, taur, bt)
    print("stage", stage, "\nindep", indep, "\nboot", bootinfo, "missed", R["missed"], R["accepted"], "\ntaur %.3f" % taur, "f_te max", np.sort(r_te)[-4:], "f_nf min", np.sort(r_nf)[:4], "\nby k", dict(zip(KD, allerr)), "by lam", bylam)
    print("k", k, "k90", R["k90"], "k95", R["k95"], "cum", cum[[0, 1, 2, 4, 9, 19]], "tau %.3f taud %.3f" % (tau, taud), "cv e", R["cv_e_mean"], R["cv_e_std"], R["cv_e_max"])
    print("ID err", R["id_errors"], "miss", R["miss"], "false", R["false_accept"], "total", total, "te e max %.3f nf e min %.3f" % (e_te.max(), e_nf.min()))
    print("example", example)
    print("cv_err", cv_err[:40].astype(int), "\ncv centroid", cv_err_c[:40].astype(int)); print("test err", te_err_k[:40], "\ncentroid", te_err_c[:40], )
    print("meaning\n", meaning.round(3)); print("rob", rob); print("svd", sv); print("uncentered", un_err[:40]); print("sorted nf", sorted(zip(e_nf.round(3), nf_name))[:8])


def tile(a, im, cmap="gray", lim=None, t=None, c=INK):
    a.imshow(im.reshape(SZ, SZ), cmap=cmap, vmin=-lim if lim else None, vmax=lim); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)
    if t: a.set_title(t, fontsize=7, color=c, pad=2)


def figures(D, img, poses, m, w, U, cum, Z, Zt, Zn, Et, En, ytr, yte, pan, tilt, k, tau, taus, cv_err, cv_err_c, te_err_k, te_err_c, allerr,
            Xtr, Xte, Xnf, nf_name, pred, e_te, e_nf, cv_e, tri, acc, rk, e_svd, meaning, cv_d, d_te, d_nf, taud, miss, false, cv_r, r_te, r_nf, taur, bt):
    # 训练集总览
    fig, ax = plt.subplots(6, 15, figsize=(6.9, 3.0))
    for i in range(90): tile(ax[i//15, i % 15], img[i//30, 0, i % 30])
    for p in range(3): ax[2*p, 0].set_ylabel(f"人 {p+1}", fontsize=8)
    save(fig, "q4_train")
    fig, ax = plt.subplots(3, 10, figsize=(6.9, 2.4))
    for i in range(30):
        t_, a_ = poses[TE[i % 10]]; tile(ax[i//10, i % 10], img[i//10, 1, TE[i % 10]], t=f"({t_:+d}°,{a_:+d}°)" if i < 10 else None)
    for p in range(3): ax[p, 0].set_ylabel(f"人 {p+1}", fontsize=8)
    save(fig, "q4_test")
    # 平均脸 + 每人平均脸
    fig, ax = plt.subplots(1, 4, figsize=(5.4, 1.65))
    tile(ax[0], m, t="总平均脸 $\\bar x$")
    for p in range(3): tile(ax[p+1], Xtr[ytr == p].mean(0), t=f"人 {p+1} 的平均脸")
    save(fig, "q4_mean")
    # 特征脸
    fig, ax = plt.subplots(4, 8, figsize=(6.9, 4.2))                       # 保留的 32 个特征脸全部画出
    for j, a in enumerate(ax.flat): tile(a, U[:, j], "RdBu_r", np.abs(U[:, j]).max(), f"$v_{{{j+1}}}$, {w[j]/w.sum()*100:.1f}%")
    save(fig, "q4_eigenfaces")
    # 特征值谱
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
    ax[0].semilogy(np.arange(1, 90), w, color=BLUE, marker="o", ms=2.5, lw=1); ax[0].set_xlabel("序号 $i$"); ax[0].set_ylabel("特征值 $\\lambda_i$"); panel(ax[0], "a", "协方差矩阵的 89 个非零特征值")
    ax[1].plot(np.arange(1, 90), cum*100, color=BLUE); ax[1].axvline(k, color=MUTED, lw=.8); ax[1].axhline(90, color=MUTED, lw=.6)
    ax[1].plot([k], [cum[k-1]*100], "o", color=ORANGE, ms=6); ax[1].text(k+2, cum[k-1]*100-6, f"$k={k}$，{cum[k-1]*100:.1f}%", fontsize=8)
    ax[1].set_xlabel("保留维数 $k$"); ax[1].set_ylabel("累计方差 (%)"); ax[1].set_ylim(0, 102); panel(ax[1], "b", "累计方差贡献率"); save(fig, "q4_spectrum")
    # 选维数
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.8))
    ax[0].plot(KS, cv_err, color=BLUE, label="最近邻"); ax[0].plot(KS, cv_err_c, color=ORANGE, label="最近类均值")
    ax[0].set_ylabel("错误数（共 90 张）"); panel(ax[0], "a", "训练集留一验证的识别错误")
    ax[1].plot(KS, te_err_k, color=BLUE, label="最近邻，识别错误（30 张）"); ax[1].plot(KS, te_err_c, color=ORANGE, label="最近类均值，识别错误（30 张）")
    ax[1].plot(KD, allerr, color=AQUA, marker="^", ms=3.5, label="人脸判别 + 最近邻，总错误（60 张）"); panel(ax[1], "b", "测试集（仅作事后核对）")
    ax[1].set_ylabel("错误数")
    for a in ax: a.axvline(k, color=MUTED, lw=.8); a.set_xlabel("维数 $k$"); a.legend(fontsize=6.8, loc="upper left", bbox_to_anchor=(.09, 1))
    ax[0].set_ylim(-1, 60); ax[1].set_ylim(-1, 40)
    save(fig, "q4_choose_k")
    # 重构误差与阈值
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.4), gridspec_kw={"width_ratios": [1.45, 1]})
    a = ax[0]; a.add_patch(plt.Rectangle((0, 0), tau, taud, color=BLUE, alpha=.07, lw=0)); a.plot([tau, tau, 0], [0, taud, taud], color=INK2, lw=.9)
    grp = [(cv_e[:, k-1], cv_d[:, k-1], cv_r, MUTED, "o", "训练人脸（留一，90 张）"), (e_te, d_te, r_te, BLUE, "o", "测试人脸（30 张）"),
           (e_nf[:10], d_nf[:10], r_nf[:10], YELLOW, "D", "非人脸：同场景墙面、衣物、头发（10 张）"), (e_nf[10:], d_nf[10:], r_nf[10:], ORANGE, "s", "非人脸：公开图像（20 张）")]
    rg = np.random.default_rng(0)
    for i, (ev, dv, rv, c, mk, l) in enumerate(grp):
        a.scatter(ev, dv, s=17 if i else 9, color=c, marker=mk, edgecolor="white", lw=.4, label=l)
        ax[1].scatter(rv, -i + rg.uniform(-.2, .2, len(rv)), s=15 if i else 9, color=c, marker=mk, edgecolor="white", lw=.4)
    a.set_xlim(0, None); a.set_ylim(0, None); a.set_xlabel(f"到人脸子空间的距离 $e^2$（$k={k}$）"); a.set_ylabel("到最近训练人脸的距离 $\\delta^2$"); panel(a, "a", "两条经典判据（阴影内通过）")
    ax[1].axvline(taur, color=INK2, lw=.9); ax[1].set_yticks([0, -1, -2, -3], ["训练", "测试", "场景", "公开"]); ax[1].grid(axis="y", visible=False)
    ax[1].text(taur + .03, .42, f"$\\tau_f={taur:.2f}$", fontsize=8); ax[1].set_ylim(-3.5, .65); ax[1].set_xlabel("判别得分 $f(x)$"); panel(ax[1], "b", "核最小二乘（左侧通过）")
    h_, l_ = a.get_legend_handles_labels(); fig.legend(h_, l_, loc="outside lower center", ncol=2)
    save(fig, "q4_detection")
    # 降维过程
    ks_ = [1, 2, 5, 10, 20, 40, 80]; ids = [3, 14, 25]
    fig, ax = plt.subplots(4, len(ks_)+3, figsize=(6.9, 2.95))
    lst = [Xte[i] for i in ids] + [Xnf[13]]; et = [Et[i] for i in ids] + [En[13]]
    for r, (x, e_) in enumerate(zip(lst, et)):
        xc = x - m; tile(ax[r, 0], x, t="输入" if r == 0 else None); tile(ax[r, 1], xc, "RdBu_r", np.abs(xc).max(), "减均值" if r == 0 else None)
        for j, q in enumerate(ks_): tile(ax[r, j+2], m + U[:, :q] @ (U[:, :q].T @ xc), t=(f"$k={q}$\n" if r == 0 else "") + f"{e_[q-1]:.2f}")
        res = xc - U[:, :k] @ (U[:, :k].T @ xc); tile(ax[r, -1], res, "RdBu_r", 2.5, "残差" if r == 0 else None)
        ax[r, 0].set_ylabel(f"人 {yte[ids[r]]+1}" if r < 3 else "猫", fontsize=8)
    save(fig, "q4_reconstruct")
    # 从照片到系数
    fig = plt.figure(figsize=(6.9, 1.75)); gs = fig.add_gridspec(1, 5, width_ratios=[1.5, 1, 1, 2.4, 1])
    raw, bx = D["raw_0"], D["raw_box"][0]; r_ = float(D["scale"])*max(bx[2:])/2; i0 = 5
    i0 = int(np.nonzero([(tuple(poses[TE[i]]) == (0, 30)) for i in range(10)])[0][0]) if any(tuple(poses[TE[i]]) == (0, 30) for i in range(10)) else 5
    a = fig.add_subplot(gs[0]); a.imshow(raw, cmap="gray"); a.add_patch(plt.Rectangle((bx[0]-r_, bx[1]-r_), 2*r_, 2*r_, fill=False, ec=ORANGE, lw=1.3)); a.axis("off"); a.set_title("原始照片 384×288", fontsize=7.5)
    x0 = norm(img[0, 1][[int(np.nonzero((poses == (0, 30)).all(1))[0][0])]])[0]; z0 = U.T @ (x0 - m)
    tile(fig.add_subplot(gs[1]), x0, t="裁剪归一化\n$x\\in R^{4096}$"); tile(fig.add_subplot(gs[2]), x0-m, "RdBu_r", np.abs(x0-m).max(), "$x-\\bar x$")
    a = fig.add_subplot(gs[3]); a.bar(np.arange(1, k+1), z0[:k], color=BLUE, width=.75); a.axhline(0, color=INK2, lw=.5); a.set_title(f"系数 $z=V_k^T(x-\\bar x)\\in R^{{{k}}}$", fontsize=7.5); a.tick_params(labelsize=6.5); a.grid(axis="x", visible=False)
    tile(fig.add_subplot(gs[4]), m + U[:, :k] @ z0[:k], t="重构 $\\hat x$"); save(fig, "q4_pipeline")
    # 二维散点：身份与姿态
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 3.3), sharex=True, sharey=True)
    for p, (c, mk) in enumerate(((BLUE, "o"), (ORANGE, "s"), (AQUA, "^"))):
        ax[0].scatter(*Z[ytr == p, :2].T, s=16, color=c, marker=mk, alpha=.75, lw=0, label=f"人 {p+1} 训练"); ax[0].scatter(*Zt[yte == p, :2].T, s=30, facecolor="none", edgecolor=c, marker=mk, lw=1.1, label=f"人 {p+1} 测试")
        sc = ax[1].scatter(*Z[ytr == p, :2].T, s=18, c=pan[ytr == p], cmap="RdBu_r", vmin=-50, vmax=50, marker=mk, edgecolor="#777777", lw=.35)
    cb = fig.colorbar(sc, ax=ax[1], shrink=.85); cb.set_label("偏航角 (°)", fontsize=8); cb.outline.set_visible(False)
    h_, l_ = ax[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="outside lower center", ncol=6, fontsize=7, columnspacing=1.2, handletextpad=.3); panel(ax[0], "a", "按身份着色"); panel(ax[1], "b", "按偏航角着色（训练集）")
    for a in ax: a.set_xlabel("第 1 主成分")
    ax[0].set_ylabel("第 2 主成分"); save(fig, "q4_scatter")
    fig, a = plt.subplots(figsize=(6.0, 2.4)); x = np.arange(1, 11)
    for j, (c, l) in enumerate(((BLUE, "身份 $\\eta^2$"), (ORANGE, "偏航角 $R^2$"), (AQUA, "俯仰角 $R^2$"))): a.bar(x+(j-1)*.27, meaning[:, j], .24, color=c, label=l)
    a.set_xticks(x); a.set_xlabel("主成分序号"); a.set_ylabel("可解释的方差比例"); a.grid(axis="x", visible=False); a.legend(ncol=3, loc="upper right"); a.set_ylim(0, 1); save(fig, "q4_pc_meaning")
    # 稳健性
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for a, v, xl, yl, t, ti in ((ax[0], tri, "30 张测试图中的识别错误数", "三人组合数（共 455）", "a", "更换人选"), (ax[1], bt, "60 张测试图中的总错误数", "重抽样次数（共 60）", "b", "更换背景样本")):
        h = np.bincount(v); a.bar(range(len(h)), h, color=BLUE, width=.75)
        for i, c in enumerate(h): a.text(i, c + h.max()*.015, c, ha="center", fontsize=7.5)
        a.set_xlabel(xl); a.set_ylabel(yl); a.set_xticks(range(max(len(h), 4))); a.set_xlim(-.6, max(len(h), 4)-.4); a.grid(axis="x", visible=False); panel(a, t, ti)
    save(fig, "q4_robust")
    # PCA vs SVD
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.8)); i = np.arange(1, 41)
    ax[0].semilogy(i, acc["true"], color=MUTED, lw=2.5, label="真值"); ax[0].semilogy(i, acc["svd"], color=BLUE, marker="o", ms=2.6, lw=0, label="直接 SVD"); ax[0].semilogy(i, acc["eig"], color=ORANGE, marker="s", ms=2.6, lw=0, label="$\\sqrt{\\lambda(M^TM)}$")
    ax[0].set_xlabel("序号"); ax[0].set_ylabel("奇异值"); ax[0].legend(); panel(ax[0], "a", "数值精度")
    ax[1].plot(rk*(2*SZ+1), e_svd, color=ORANGE, marker="s", ms=3, label="单幅图像 SVD 截断"); ax[1].plot(np.arange(1, 81), Et.mean(0)[:80], color=BLUE, label="PCA（跨图像共享基）")
    ax[1].set_xscale("log"); ax[1].set_xlabel("每幅图像需存储的系数个数"); ax[1].set_ylabel("测试图重构均方误差"); ax[1].legend(); panel(ax[1], "b", "压缩效率"); save(fig, "q4_pca_vs_svd")
    # 测试结果明细
    fig, ax = plt.subplots(6, 10, figsize=(6.9, 4.9))
    for i in range(60):
        a = ax[i//10, i % 10]; good = (pred[i] == yte[i] and not miss[i]) if i < 30 else not false[i-30]
        lab = ("非人脸" if miss[i] else f"人{pred[i]+1}") if i < 30 else ("误判为人脸" if false[i-30] else "非人脸")
        tile(a, Xte[i] if i < 30 else Xnf[i-30], t=f"{lab} {'√' if good else '×'}", c=INK if good else "#dc3c3d")
    save(fig, "q4_results_grid")


if __name__ == "__main__":
    main()
