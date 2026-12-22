# -*- coding: utf-8 -*-
"""题三：FIR 信道的最小二乘估计与 Monte Carlo 仿真。运行：python q3_channel.py"""
import csv

import numpy as np

from common import (AQUA, BLUE, GREEN, INK2, MAGENTA, MUTED, ORANGE, RES, SEED, YELLOW, dump, panel, plt, save,
                    setup_style)

H = np.array([0.75, -0.42, 0.0, 0.21])      # h(n)=0.75δ(n)-0.42δ(n-1)+0.21δ(n-3)，h(2)=0 视为未知
S2, N, L, MC = 0.01, 200, 10, 100
K = N // L
ks = np.arange(1, K + 1)


def regressor(x, M):
    """N×M Toeplitz 卷积矩阵，X[n,m]=x[n-m]；训练序列从 n=0 开始，此前 x=0（收发同步）。"""
    return np.column_stack([np.concatenate([np.zeros(m), x[:len(x)-m]]) for m in range(M)])


def trial(rng, s2=S2, h=H, n=N):
    x = rng.integers(0, 2, n) * 2.0 - 1.0
    y = np.convolve(x, h)[:n] + np.sqrt(s2) * rng.standard_normal(n)
    return x, y


# ------------------------------------------------------------ 估计器：都返回 K×M，第 k 行使用前 k 个数据块
def ls_cumulative(X, y):
    return np.array([np.linalg.lstsq(X[:k*L], y[:k*L], rcond=None)[0] for k in ks])


def ls_blockwise(X, y):
    """只用第 k 个数据块（10 个方程）。"""
    return np.array([np.linalg.lstsq(X[(k-1)*L:k*L], y[(k-1)*L:k*L], rcond=None)[0] for k in ks])


def ls_recursive(X, y):
    """块递推 LS：P_k = P_{k-1} - P X_k^T (I + X_k P X_k^T)^{-1} X_k P（Woodbury），第一块用批处理初始化。"""
    P = np.linalg.inv(X[:L].T @ X[:L]); h = P @ X[:L].T @ y[:L]; out = [h]
    for k in ks[1:]:
        Xk, yk = X[(k-1)*L:k*L], y[(k-1)*L:k*L]
        G = P @ Xk.T @ np.linalg.inv(np.eye(L) + Xk @ P @ Xk.T)
        h = h + G @ (yk - Xk @ h); P = P - G @ Xk @ P; out.append(h)
    return np.array(out)


def lmmse(X, y, C, s2):
    Ci = np.linalg.inv(C)
    return np.array([np.linalg.solve(X[:k*L].T @ X[:k*L] + s2*Ci, X[:k*L].T @ y[:k*L]) for k in ks])


def lms(X, y, mu):
    h, out = np.zeros(X.shape[1]), []
    for n in range(len(y)):
        h = h + mu * X[n] * (y[n] - X[n] @ h)
        if (n + 1) % L == 0: out.append(h)
    return np.array(out)


def omp(X, y, s2):
    """正交匹配追踪：残差能量降到噪声水平或已选满 5 个抽头时停止。"""
    out = []
    for k in ks:
        Xk, yk = X[:k*L], y[:k*L]; n = len(yk); sup, r, c = [], yk, np.zeros(0)
        lim = s2 * (n + 2*np.sqrt(n*np.log(n)))
        while r @ r > lim and len(sup) < 5:
            g = np.abs(Xk.T @ r) / np.linalg.norm(Xk, axis=0); g[sup] = 0
            sup.append(int(g.argmax())); c = np.linalg.lstsq(Xk[:, sup], yk, rcond=None)[0]; r = yk - Xk[:, sup] @ c
        h = np.zeros(X.shape[1]); h[sup] = c; out.append(h)
    return np.array(out)


def main():
    setup_style()
    rng = np.random.default_rng([SEED, 3])
    # ---------------- 主实验：100 次独立训练
    cum, blk, cond, thv, rec_err = [], [], [], [], 0.0
    for t in range(MC):
        x, y = trial(rng); X = regressor(x, 4)
        if t == 0:                                     # 第 1 次试验第 1 块的全部中间量，供报告逐步演算
            G1 = X[:L].T @ X[:L]
            first = {"x": x[:L], "y": y[:L], "X": X[:L], "XtX": G1, "Xty": X[:L].T @ y[:L], "XtX_inv": np.linalg.inv(G1),
                     "x2": x[L:2*L], "y2": y[L:2*L], "XtX_2": X[L:2*L].T @ X[L:2*L], "Xty_2": X[L:2*L].T @ y[L:2*L]}
        cum.append(ls_cumulative(X, y)); blk.append(ls_blockwise(X, y))
        rec_err = max(rec_err, np.abs(ls_recursive(X, y) - cum[-1]).max())
        cond.append([np.linalg.cond(X[:k*L]) for k in ks])
        thv.append([S2 * np.diag(np.linalg.inv(X[:k*L].T @ X[:k*L])) for k in ks])
    cum, blk, cond, thv = map(np.array, (cum, blk, cond, thv))
    single, mean, std = cum[0], cum.mean(0), cum.std(0, ddof=1)
    R = {"example": first, "h": H, "s2": S2, "K": K, "L": L, "MC": MC, "snr_db": 10*np.log10(H @ H / S2), "recursive_vs_batch": rec_err,
         "single": single, "mean": mean, "std": std, "blk_single": blk[0], "blk_mean": blk.mean(0),
         "blk_std": blk.std(0, ddof=1), "cond_mean": cond.mean(0), "cond_max": cond.max(0),
         "theory_std": np.sqrt(thv.mean(0)), "approx_std": np.sqrt(S2 / (ks*L)),
         "final": {"single": single[-1], "single_err": single[-1]-H, "mean": mean[-1], "mean_err": mean[-1]-H,
                   "std": std[-1], "se_mean": std[-1]/MC**.5}}
    with open(RES / "q3_estimates.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["k", "样本数"] + [f"单次_h{m}" for m in range(4)] + [f"100次平均_h{m}" for m in range(4)]
                   + [f"100次标准差_h{m}" for m in range(4)])
        for k in ks: w.writerow([k, k*L] + [f"{v:.6f}" for v in np.r_[single[k-1], mean[k-1], std[k-1]]])

    # ---------------- 补充：均方误差与理论、其它算法比较（独立的 2000 次）
    T = 2000
    C10 = np.diag(np.exp(-np.arange(10) / 2.0)); C10 *= (H @ H) / np.trace(C10)       # 指数功率时延谱先验
    names = ("LS4", "LS10", "LS3", "LMMSE10", "OMP10", "LMS4")
    h10 = np.r_[H, np.zeros(6)]
    def mse_curves(s2, T, rng):
        acc = {n: np.zeros(K) for n in names}; tr = np.zeros((3, K))
        for _ in range(T):
            x, y = trial(rng, s2); X = regressor(x, 10)
            est = {"LS4": (ls_cumulative(X[:, :4], y), H), "LS10": (ls_cumulative(X, y), h10),
                   "LS3": (ls_cumulative(X[:, [0, 1, 3]], y), H[[0, 1, 3]]),
                   "LMMSE10": (lmmse(X, y, C10, s2), h10), "OMP10": (omp(X, y, s2), h10),
                   "LMS4": (lms(X[:, :4], y, 0.05), H)}
            for n, (e, h) in est.items(): acc[n] += ((e - h)**2).sum(1) / T
            for i, c in enumerate(([0, 1, 3], [0, 1, 2, 3], range(10))):
                Z = X[:, list(c)]
                tr[i] += [s2 * np.trace(np.linalg.inv(Z[:k*L].T @ Z[:k*L])) / T for k in ks]
        return acc, tr
    acc, tr = mse_curves(S2, T, np.random.default_rng([SEED, 31]))
    snrs = np.arange(0, 31, 5); vs = {n: [] for n in names}
    for i, s in enumerate(snrs):
        a, _ = mse_curves(H @ H / 10**(s/10), 400, np.random.default_rng([SEED, 32, i]))
        for n in names: vs[n].append(a[n][3])                                         # k=4，即 40 个训练符号
    R["mse"] = {"T": T, **acc, "theory_LS3": tr[0], "theory_LS4": tr[1], "theory_LS10": tr[2]}
    R["mse_vs_snr"] = {"snr": snrs, "k": 4, "T": 400, **vs}
    dump("q3_results", R)

    # ---------------- 图
    col, lab = (BLUE, ORANGE, AQUA, YELLOW), [f"$h_{m}={H[m]:g}$" for m in range(4)]
    def tracks(name, one, mu, sd, extra):
        fig, ax = plt.subplots(1, 2, figsize=(6.8, 3.1), sharey=True)
        for m in range(4):
            for a, v in ((ax[0], one), (ax[1], mu)):
                a.axhline(H[m], color=MUTED, lw=.8, ls=(0, (4, 3)))
                a.plot(ks, v[:, m], color=col[m], marker="o", ms=3, lw=1.3, label=lab[m])
            ax[1].fill_between(ks, mu[:, m]-sd[:, m], mu[:, m]+sd[:, m], color=col[m], alpha=.18, lw=0)
        panel(ax[0], "a", "单次训练数据"); panel(ax[1], "b", "100 次独立训练的平均（阴影 ±1 标准差）")
        for a in ax: a.set_xlabel(extra); a.set_xticks([1, 5, 10, 15, 20])
        ax[0].set_ylabel("抽头估计值 $\\hat h_m(k)$")
        h_, l_ = ax[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="outside lower center", ncol=4)
        save(fig, name)
    tracks("q3_cumulative", single, mean, std, "数据向量序号 $k$（累计使用前 $k$ 块）")
    tracks("q3_blockwise", blk[0], blk.mean(0), blk.std(0, ddof=1), "数据向量序号 $k$（仅用第 $k$ 块）")

    # 逐抽头放大：单次估计、100 次平均与真值
    fig, ax = plt.subplots(2, 2, figsize=(6.8, 4.0), sharex=True)
    for m, a in enumerate(ax.flat):
        a.fill_between(ks, mean[:, m]-std[:, m], mean[:, m]+std[:, m], color=BLUE, alpha=.15, lw=0, label="100 次的 ±1 标准差")
        a.axhline(H[m], color=INK2, lw=1, ls=(0, (4, 3)), label="真值")
        a.plot(ks, single[:, m], color=ORANGE, marker="s", ms=3, lw=1.1, label="单次训练数据")
        a.plot(ks, mean[:, m], color=BLUE, marker="o", ms=3, lw=1.4, label="100 次平均")
        a.set_ylim(H[m]-.075, H[m]+.075); a.set_xticks([1, 5, 10, 15, 20]); panel(a, "abcd"[m], f"$h_{m}$，真值 {H[m]:g}")
    for a in ax[1]: a.set_xlabel("数据向量序号 $k$")
    for a in ax[:, 0]: a.set_ylabel("估计值")
    h_, l_ = ax[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, loc="outside lower center", ncol=4)
    save(fig, "q3_taps")

    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.8))
    for m in range(4): ax[0].semilogy(ks, np.abs(mean[:, m]-H[m]), color=col[m], marker="o", ms=2.8, lw=1.1, label=f"$h_{m}$")
    ax[0].semilogy(ks, np.sqrt(S2/(ks*L*MC)), color=INK2, lw=1, ls=(0, (4, 3)), label="$\\sigma/\\sqrt{100kL}$")
    ax[0].legend(ncol=2, fontsize=7.3, loc="lower left"); ax[0].set_ylabel("平均估计的绝对误差"); panel(ax[0], "a", "100 次平均后的偏差")
    for m in range(4): ax[1].loglog(ks, std[:, m], color=col[m], marker="o", ms=2.8, lw=0, label=f"$h_{m}$ 仿真")
    ax[1].loglog(ks, np.sqrt(thv.mean((0, 2))), color=INK2, lw=1.1, label="$\\sigma\\sqrt{[(X^TX)^{-1}]_{mm}}$")
    ax[1].loglog(ks, np.sqrt(S2/(ks*L)), color=MUTED, lw=1, ls=(0, (4, 3)), label="$\\sigma/\\sqrt{kL}$")
    ax[1].legend(fontsize=7, loc="lower left"); ax[1].set_ylabel("单次估计的标准差"); panel(ax[1], "b", "标准差与理论值")
    ax[1].set_xticks([1, 2, 5, 10, 20], [1, 2, 5, 10, 20]); ax[1].minorticks_off()
    ax[1].set_yticks([.007, .01, .02, .04, .06], ["0.007", "0.01", "0.02", "0.04", "0.06"])
    for a in ax: a.set_xlabel("$k$")
    save(fig, "q3_error")

    sty = {"LS4": ("LS，4 抽头", BLUE, "o"), "LS10": ("LS，10 抽头", ORANGE, "s"), "LS3": ("LS，已知非零位置", AQUA, "^"),
           "LMS4": ("LMS，4 抽头，$\\mu=0.05$", YELLOW, "D"), "LMMSE10": ("LMMSE，10 抽头", MAGENTA, "v"),
           "OMP10": ("OMP，10 抽头", GREEN, "P")}
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.5))
    for n, (l, c, mk) in sty.items():
        ax[0].semilogy(ks, acc[n], color=c, marker=mk, ms=3.4, lw=1.2, label=l)
        ax[1].semilogy(snrs, np.array(vs[n]) / (H @ H), color=c, marker=mk, ms=3.8, lw=1.2)
    ax[0].set_xlabel("$k$"); ax[0].set_ylabel("$E\\|\\hat h-h\\|^2$"); panel(ax[0], "a", f"题设噪声（SNR {R['snr_db']:.1f} dB）")
    ax[1].set_xlabel("SNR (dB)"); ax[1].set_ylabel("归一化均方误差"); panel(ax[1], "b", "$k=4$，随信噪比变化")
    h_, l_ = ax[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="outside lower center", ncol=3)
    save(fig, "q3_methods")

    np.set_printoptions(precision=5, suppress=True)
    for k_ in ("snr_db", "recursive_vs_batch", "final"): print(k_, R[k_])
    print("k=1 cond mean/max", cond.mean(0)[0], cond.max(0)[0])
    print("std k=1,5,20", std[[0, 4, 19]]); print("approx", R["approx_std"][[0, 4, 19]])
    for n in names: print(n, acc[n][[0, 1, 3, 9, 19]], "snr:", np.array(vs[n]))
    print("theory LS3/4/10", tr[:, [0, 1, 3, 9, 19]])


if __name__ == "__main__":
    main()
