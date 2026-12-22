# -*- coding: utf-8 -*-
"""题二：同步 CDMA 上行的多用户干扰消除（码片级 Monte Carlo + 精确理论误码率）。

每个仿真点每个用户固定发送 10^6 bit。运行：python q2_cdma.py [进程数]
"""
import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import csv
import itertools
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import multivariate_normal, norm

from common import (AQUA, BLUE, GREEN, INK2, MAGENTA, MUTED, ORANGE, RED, RES, SEED, VIOLET, YELLOW,
                    dump, panel, plt, save, setup_style)

NBITS = 10**6
DET = ("MF", "ZF", "MMSE", "SIC", "PIC", "ML")
NAME = {"MF": "匹配滤波 MF", "ZF": "解相关 ZF", "MMSE": "MMSE", "SIC": "串行消除 SIC",
        "PIC": "并行消除 PIC", "ML": "联合最大似然 ML"}
STY = {"MF": (BLUE, "o"), "ZF": (ORANGE, "s"), "MMSE": (AQUA, "^"), "SIC": (YELLOW, "D"),
       "PIC": (MAGENTA, "v"), "ML": (GREEN, "P")}
BITS8 = np.array(list(itertools.product([1, -1], repeat=3)), float)      # 8 种比特组合

# ------------------------------------------------------------ 扩频码
G5 = [(5, 3, 0), (5, 4, 3, 2, 0), (5, 4, 2, 1, 0)]                        # 题给生成多项式
# 每个扩频因子各自的本原多项式（方案 B）；3、4 次只有两个本原多项式，用户 3 取用户 1 的循环移位
GB = {7: [(3, 1, 0), (3, 2, 0), None], 15: [(4, 1, 0), (4, 3, 0), None], 31: G5,
      63: [(6, 1, 0), (6, 5, 0), (6, 5, 2, 1, 0)], 127: [(7, 3, 0), (7, 1, 0), (7, 3, 2, 1, 0)],
      255: [(8, 4, 3, 2, 0), (8, 6, 5, 3, 0), (8, 7, 6, 1, 0)]}


def lfsr(poly, n, state=None):
    """生成多项式 g(x)=x^m+...+1 对应递推 a[t+m] = sum a[t+j]（j 为其余指数，模 2）。初态默认 00…01。"""
    m = poly[0]
    a = list(state) if state is not None else [0] * (m - 1) + [1]
    while len(a) < n:
        a.append(sum(a[len(a) - m + j] for j in poly[1:]) % 2)
    return np.array(a[:n])


def period(poly):
    m = poly[0]; a = lfsr(poly, 4 * 2**m)
    for p in range(1, 2**(m + 1)):
        if np.array_equal(a[:m], a[p:p + m]):
            return p


def codes(Q, scheme="A"):
    """返回 Q×3 的 ±1 扩频矩阵 S。A：题给 5 次多项式序列周期延拓后截取前 Q 位；B：按 Q 选用同阶 m 序列。"""
    if scheme == "A":
        c = [lfsr(g, Q) for g in G5]
    else:
        c = [None if g is None else lfsr(g, Q) for g in GB[Q]]
        if c[2] is None:
            c[2] = np.roll(c[0], Q // 2)
    return 1.0 - 2.0 * np.array(c).T


# ------------------------------------------------------------ 检测器
def detect(r, R, A, s2Q):
    """r: n×3 归一化匹配滤波输出 S^T y/Q；R 相关矩阵；A 幅度；s2Q=σ²/Q。返回用户 1 的判决。"""
    sgn = lambda x: np.where(x >= 0, 1.0, -1.0)
    out = {"MF": sgn(r[:, 0]),
           "ZF": sgn(r @ np.linalg.inv(R)[0]),
           "MMSE": sgn(r @ np.linalg.inv(R + s2Q * np.diag(1 / A**2))[0])}
    # SIC：按接收功率从大到小（同功率时用户 1 最后），逐个判决、重构、相减
    x, order = r.copy(), sic_order(A)
    for k in order:
        b = sgn(x[:, k])
        if k == 0:
            out["SIC"] = b
            break
        x -= np.outer(A[k] * b, R[k])
    # PIC：第一级用匹配滤波判决用户 2、3，然后同时减去两者的干扰
    out["PIC"] = sgn(r[:, 0] - R[0, 1]*A[1]*sgn(r[:, 1]) - R[0, 2]*A[2]*sgn(r[:, 2]))
    # ML：在 8 种组合中最大化 2 b^T A r - b^T A R A b
    BA = BITS8 * A
    out["ML"] = BITS8[np.argmax(2 * r @ BA.T - np.einsum("ij,jk,ik->i", BA, R, BA), axis=1), 0]
    return out


def sic_order(A):
    return sorted(range(3), key=lambda k: (-round(A[k], 12), k == 0))


def simulate(args):
    """单个仿真点：码片级产生 y = S A b + n，再检测。"""
    tag, S, Pw, s2, seed = args
    Q, A = S.shape[0], np.sqrt(np.array(Pw, float))
    R = S.T @ S / Q
    rng, err, done = np.random.default_rng(seed), dict.fromkeys(DET, 0), 0
    S32 = S.astype(np.float32)
    while done < NBITS:
        n = min(20000, NBITS - done)
        b = rng.integers(0, 2, (n, 3)) * 2.0 - 1.0
        y = (b * A).astype(np.float32) @ S32.T
        y += np.float32(s2**.5) * rng.standard_normal((n, Q), dtype=np.float32)
        r = (y @ S32).astype(float) / Q
        for k, v in detect(r, R, A, s2 / Q).items():
            err[k] += int((v != b[:, 0]).sum())
        done += n
    return tag, {k: v / NBITS for k, v in err.items()}


# ------------------------------------------------------------ 精确理论误码率
def theory(S, Pw, s2):
    """MF/ZF/MMSE：对干扰比特取平均的 Q 函数；SIC/PIC：判决路径上的三元正态概率。令 b1=+1。"""
    Q, A = S.shape[0], np.sqrt(np.array(Pw, float))
    R, v = S.T @ S / Q, s2 / Q
    out = {"SU": norm.sf(A[0] / v**.5)}
    for k, w in (("MF", np.eye(3)[0]), ("ZF", np.linalg.inv(R)[0]),
                 ("MMSE", np.linalg.inv(R + v * np.diag(1 / A**2))[0])):
        sd = (v * w @ R @ w)**.5
        out[k] = np.mean([norm.sf(w @ R @ (A * np.array([1, i, j])) / sd) for i in (1, -1) for j in (1, -1)])

    def orthant(G, off, m):                 # P(G r + off > 0)，r~N(m, vR)
        C = v * G @ R @ G.T
        d = np.sqrt(np.diag(C))
        # 固定积分的随机种子并收紧误差限，使小概率也准确且结果可重复（误差限按属性设置，新旧版本的 SciPy 都支持）
        mvn = multivariate_normal(np.zeros(len(d)), C / np.outer(d, d), allow_singular=True, seed=0)
        mvn.maxpts, mvn.abseps, mvn.releps = 200000, 1e-10, 1e-6
        return mvn.cdf((G @ m + off) / d)

    ps = pp = 0.0
    order = sic_order(A); pre = order[:order.index(0)]
    for i in (1, -1):
        for j in (1, -1):
            m = R @ (A * np.array([1, i, j]))
            for dec in itertools.product([1, -1], repeat=len(pre)):
                G, off, sub = [], [], np.zeros(3)
                for k, dk in zip(pre, dec):
                    G.append(dk * np.eye(3)[k]); off.append(-dk * sub[k]); sub = sub + A[k] * dk * R[k]
                G.append(-np.eye(3)[0]); off.append(sub[0])
                ps += .25 * orthant(np.array(G), np.array(off), m)
            for d2, d3 in itertools.product([1, -1], repeat=2):
                G = np.array([d2 * np.eye(3)[1], d3 * np.eye(3)[2], -np.eye(3)[0]])
                pp += .25 * orthant(G, np.array([0, 0, R[0, 1]*A[1]*d2 + R[0, 2]*A[2]*d3]), m)
    out["SIC"], out["PIC"] = ps, pp
    return out


# ------------------------------------------------------------ 实验设置
S2 = 1.0                      # 噪声方差（每码片）
P_1 = 0.30                    # 实验 1：P2=P3=P
R1 = np.round(np.arange(0.05, 2.0001, 0.075), 4)          # P1/P
P_2 = (0.10, 0.25, 0.42)      # 实验 2：P1=P, P2=0.1P，三档信噪比使 BER 覆盖 1e-1 至 1e-4
R2 = np.round(np.arange(0.1, 3.0001, 0.1), 4)             # P3/P1
QS = (7, 15, 31, 63, 127, 255)
EB = np.arange(0, 15.1, 1.0)  # 实验 3：Eb/N0 = P Q /(2σ²) (dB)
P_3 = (0.1, 0.3, 1.0)         # 实验 3b：固定 P/σ²，改变 Q


def required_ebn0(args):
    """由精确公式二分求 BER=1e-3 所需的 Eb/N0（dB），功率比 1:0.2:0.2。"""
    Q, sch, det = args; S = codes(Q, sch); lo, hi = -2.0, 30.0
    for _ in range(26):
        mid = (lo + hi) / 2; P = 2 * S2 * 10**(mid/10) / Q
        lo, hi = (mid, hi) if theory(S, (P, .2*P, .2*P), S2)[det] > 1e-3 else (lo, mid)
    return (lo + hi) / 2


def example():
    """报告 2.2 节的算例：Q=31，P2=P3=0.30，P1/P=0.95。逐项给出各算法的中间量。"""
    S, Pw = codes(31), (P_1*.95, P_1, P_1); A, R, v = np.sqrt(Pw), S.T @ S / 31, S2 / 31
    G = np.linalg.inv(R + v * np.diag(1 / A**2)); w = G[0]; sd = (v * w @ R @ w)**.5
    amp = [w @ R @ (A * np.array([1, i, j])) for i in (1, -1) for j in (1, -1)]
    mf = [(R @ (A * np.array([1, i, j])))[0] for i in (1, -1) for j in (1, -1)]
    return {"A": A, "R": R, "Rinv": np.linalg.inv(R), "noise_sd": v**.5, "mf_amp": mf, "mf_arg": np.array(mf)/v**.5,
            "mf_Q": norm.sf(np.array(mf)/v**.5), "mmse_mat": R + v*np.diag(1/A**2), "mmse_w": w, "mmse_w_scaled": w/w[0],
            "mmse_amp": amp, "mmse_sd": sd, "mmse_Q": norm.sf(np.array(amp)/sd), "theory": theory(S, Pw, S2)}


def main():
    setup_style()
    t0, jobs, meta = time.time(), [], {}
    add = lambda tag, S, P: (jobs.append((tag, S, P, S2, [SEED, 2, len(jobs)])), meta.__setitem__(tag, (S, P)))
    S31 = codes(31)
    for x in R1: add(("e1", float(x)), S31, (P_1*x, P_1, P_1))
    for P in P_2:
        for x in R2: add(("e2", P, float(x)), S31, (P, .1*P, P*x))
    for sch in "AB":
        for Q in QS:
            if sch == "B" and Q == 31: continue
            S = codes(Q, sch)
            for e in EB:
                P = 2 * S2 * 10**(e/10) / Q
                add(("e3" + sch, Q, float(e)), S, (P, .2*P, .2*P))
            for P in P_3:
                add(("e4" + sch, Q, P), S, (P, .2*P, .2*P))
    ncpu = os.cpu_count() or 2                            # 默认进程数：8 核以内留一个核，更多核时用一半
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, ncpu - 1 if ncpu <= 8 else ncpu // 2)
    if sys.platform == "win32":
        nproc = min(nproc, 60)                            # Windows 的进程池最多 61 个进程
    jobs.sort(key=lambda j: -j[1].shape[0])
    print(f"{len(jobs)} 个仿真点，{nproc} 个进程", flush=True)
    load, done, sim = sum(j[1].shape[0] for j in jobs), 0, {}
    with ProcessPoolExecutor(nproc) as ex:
        for j, (tag, ber) in zip(jobs, ex.map(simulate, jobs, chunksize=1)):
            sim[tag] = ber; old, done = done, done + j[1].shape[0]
            if done * 10 // load > old * 10 // load:
                print(f"  仿真进度 {100*done//load}%，已用 {time.time()-t0:.0f} s", flush=True)
        tags = list(meta)
        th = dict(zip(tags, ex.map(theory, [meta[t][0] for t in tags], [meta[t][1] for t in tags], [S2]*len(tags))))
        rq = [(Q, s, x) for s in "AB" for Q in QS for x in ("SU", "MF", "ZF", "MMSE", "SIC", "PIC")]
        req = dict(zip(rq, ex.map(required_ebn0, rq)))
    print(f"{len(jobs)} 个仿真点 × {NBITS} bit，用时 {time.time()-t0:.1f} s（{nproc} 进程）")

    with open(RES / "q2_ber.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["实验", "扫描量", "P1", "P2", "P3", "Q"] + [f"{d}_仿真" for d in DET]
                   + [f"{d}_理论" for d in ("SU", "MF", "ZF", "MMSE", "SIC", "PIC")])
        for t in tags:
            S, P = meta[t]
            w.writerow([t[0], t[-1], *[f"{p:.6g}" for p in P], S.shape[0]] + [f"{sim[t][d]:.6g}" for d in DET]
                       + [f"{th[t][d]:.6g}" for d in ("SU", "MF", "ZF", "MMSE", "SIC", "PIC")])

    # 仿真与理论的一致性：标准化偏差 z
    z = np.array([(sim[t][d] - th[t][d]) / np.sqrt(max(th[t][d], 1e-30) * (1-th[t][d]) / NBITS)
                  for t in tags for d in ("MF", "ZF", "MMSE", "SIC", "PIC") if th[t][d] * NBITS > 20])
    info = {"nbits": NBITS, "s2": S2, "P1exp": P_1, "P2exp": list(P_2), "n_points": len(jobs),
            "z_max": np.abs(z).max(), "z_rms": (z**2).mean()**.5, "z_n": len(z),
            "frac_in_2sigma": (np.abs(z) < 1.96).mean(),
            "periods": {str(g): period(g) for g in G5 + [g for v in GB.values() for g in v if g]},
            "codes31": S31.T.astype(int), "corr": {}, "ebn0_for_1e-3": {f"{s}{Q}/{x}": v for (Q, s, x), v in req.items()}}
    for sch in "AB":
        for Q in QS:
            R = codes(Q, sch).T @ codes(Q, sch) / Q
            info["corr"][f"{sch}{Q}"] = {"R12": R[0, 1], "R13": R[0, 2], "R23": R[1, 2],
                                         "R12Q": round(R[0, 1]*Q), "R13Q": round(R[0, 2]*Q), "R23Q": round(R[1, 2]*Q),
                                         "rank": int(np.linalg.matrix_rank(R)), "eta_zf": 1/np.linalg.inv(R)[0, 0],
                                         "eig": np.linalg.eigvalsh(R)}
    # 全 1 初态的反例：Q=7 时用户 2、3 的截短码完全相同，R 奇异
    C1 = np.array([1 - 2*lfsr(g, 7, [1]*5) for g in G5]); info["all_ones_Q7"] = {"codes": C1, "rank": int(np.linalg.matrix_rank(C1))}
    ser = lambda key: {"/".join(map(str, t[1:])): {"sim": sim[t], "th": th[t]} for t in tags if t[0] == key}
    info["e1"], info["e2"] = ser("e1"), ser("e2")
    for s in "AB": info["e3"+s], info["e4"+s] = ser("e3"+s), ser("e4"+s)
    info["example"] = example()
    dump("q2_results", info)
    print({k: info[k] for k in ("z_max", "z_rms", "z_n", "frac_in_2sigma", "periods")})
    for k, v in info["corr"].items(): print(k, v["R12Q"], v["R13Q"], v["R23Q"], "eta %.4f" % v["eta_zf"], "rank", v["rank"])
    figures(sim, th)
    for t in tags:
        if t[0] in ("e1", "e2") and round(t[-1]*1000) % 500 in (0, 100): print(t, {d: f"{sim[t][d]:.2e}" for d in DET}, "SU %.2e" % th[t]["SU"])


def curves(a, xs, tags, sim, th, xlabel, dets=DET, lines=True):
    nz = lambda v: np.where(np.array(v) > 0, v, np.nan)
    for d in dets:
        c, m = STY[d]
        if lines and d != "ML":
            a.semilogy(xs, nz([th[t][d] for t in tags]), color=c, lw=1.2)
        big = d == "MF"                                       # MF 用空心大标记，与其它曲线重合时仍可辨认
        a.semilogy(xs, nz([sim[t][d] for t in tags]), color=c, marker=m, ms=7 if big else 3.8, mfc="none" if big else c,
                   mew=1.1 if big else .5, lw=1.2 if d == "ML" else 0, ls="-" if d == "ML" else "none", label=NAME[d])
    a.semilogy(xs, [th[t]["SU"] for t in tags], color=INK2, lw=1, ls=(0, (4, 3)), label="单用户界（无干扰）")
    a.set_xlabel(xlabel)


def figures(sim, th):
    # 图 1：用户 1 功率扫描
    fig, a = plt.subplots(figsize=(5.6, 3.7))
    curves(a, R1, [("e1", float(x)) for x in R1], sim, th, "$P_1/P$（$P_2=P_3=P$）")
    a.axvline(1, color=MUTED, lw=.7); a.set_ylim(3e-6, .6); a.set_ylabel("用户 1 的 BER"); a.legend(loc="lower left")
    save(fig, "q2_exp1")
    # 图 2：用户 3 功率扫描
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 3.6), sharey=True)
    for a, P, t in zip(ax, P_2, "abc"):
        curves(a, R2, [("e2", P, float(x)) for x in R2], sim, th, "$P_3/P_1$")
        a.axvline(1, color=MUTED, lw=.7); a.set_ylim(6e-5, .3); a.set_xticks([.1, 1, 2, 3])
        panel(a, t, f"$P/\\sigma^2={10*np.log10(P):.1f}$ dB")
    ax[0].set_ylabel("用户 1 的 BER")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4)
    save(fig, "q2_exp2")
    # 图 3：不同 Q 的 BER-Eb/N0 曲线
    for sch in "AB":
        fig, ax = plt.subplots(2, 3, figsize=(6.9, 4.5), sharex=True, sharey=True)
        for a, Q, t in zip(ax.flat, QS, "abcdef"):
            s_ = "A" if Q == 31 else sch
            curves(a, EB, [("e3"+s_, Q, float(e)) for e in EB], sim, th, "")
            a.set_ylim(5e-6, .5); panel(a, t, f"$Q={Q}$")
        for a in ax[1]: a.set_xlabel("$E_b/N_0$ (dB)")
        for a in ax[:, 0]: a.set_ylabel("用户 1 的 BER")
        h, l = ax[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="outside lower center", ncol=4)
        save(fig, f"q2_exp3{sch}")
    # 图 4：固定发射功率时 BER 随 Q 变化
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 3.0), sharey=True)
    for a, P, t in zip(ax, P_3, "abc"):
        curves(a, QS, [("e4A", Q, P) for Q in QS], sim, th, "扩频因子 $Q$")
        a.set_xscale("log", base=2); a.set_xticks(QS, QS); a.minorticks_off(); a.set_ylim(5e-7, .6)
        panel(a, t, f"$P/\\sigma^2={10*np.log10(P):.1f}$ dB")
    ax[0].set_ylabel("用户 1 的 BER")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4)
    save(fig, "q2_exp3_fixedP")
    # 图 5：相关矩阵
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for a, sch, t in zip(ax, "AB", "ab"):
        for k, (i, j, c, m) in enumerate([(0, 1, BLUE, "o"), (0, 2, ORANGE, "s"), (1, 2, AQUA, "^")]):
            a.plot(QS, [abs((codes(Q, sch).T @ codes(Q, sch))[i, j]) / Q for Q in QS], color=c, marker=m,
                   label=f"$|\\rho_{{{i+1}{j+1}}}|$")
        a.set_xscale("log", base=2); a.set_xticks(QS, QS); a.minorticks_off(); a.set_ylim(0, None)
        a.set_xlabel("$Q$"); panel(a, t, "题给 5 次多项式，延拓/截取" if sch == "A" else "按 $Q$ 选用同周期 m 序列")
    ax[0].set_ylabel("归一化互相关"); ax[0].legend()
    save(fig, "q2_corr")


if __name__ == "__main__":
    main()
