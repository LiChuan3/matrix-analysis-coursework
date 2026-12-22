# -*- coding: utf-8 -*-
"""题一：具有非线性耦合的三支点平台调平与升降。

单位：长度 mm；平面坐标以 0.30 m 归一化。运行：python q1_platform.py
"""
import csv

import numpy as np

from common import (AQUA, BLUE, INK2, MUTED, ORANGE, RES, YELLOW, dump, panel, plt, save, setup_style)

# ---------------------------------------------------------------- 模型
XY = np.array([[-0.30, 0.0], [0.30, 0.0], [0.12, 0.24]])      # 支点坐标 (m)
A = np.column_stack([np.ones(3), XY / 0.30])                  # 几何矩阵：z = A q
Ainv = np.linalg.inv(A)
Q0 = np.array([1.50, 1.20, -1.80])                            # 初始姿态 (h,p,r)
B = np.array([[1, .12, .06], [.08, 1, .10], [.05, .14, 1]])   # 线性项
# 二次项写成 f_i 的 Hessian：f_i = B_i u + 1/2 u^T H_i u
H = np.zeros((3, 3, 3))
H[0, 0, 0], H[0, 1, 1], H[0, 0, 1], H[0, 1, 0] = .08, .10, .06, .06
H[1, 1, 1], H[1, 2, 2], H[1, 1, 2], H[1, 2, 1] = .07, .09, .05, .05
H[2, 0, 0], H[2, 2, 2], H[2, 2, 0], H[2, 0, 2] = .10, .08, .055, .055


def f(u):
    """三个支点的实际升高量（逐项按题表书写，便于核对）。"""
    a, b, c = u
    return np.array([a + .12*b + .06*c + .04*a*a + .05*b*b + .06*a*b,
                     .08*a + b + .10*c + .035*b*b + .045*c*c + .05*b*c,
                     .05*a + .14*b + c + .05*a*a + .04*c*c + .055*c*a])


Jf = lambda u: B + np.einsum("ijk,k->ij", H, u)       # 支点雅可比
q = lambda u: Q0 + Ainv @ f(u)                        # 姿态
Jq = lambda u: Ainv @ Jf(u)                           # 姿态雅可比
quad = lambda d: 0.5 * Ainv @ np.einsum("ijk,j,k->i", H, d, d)   # 姿态的二阶项（精确）

U0 = np.zeros(3)
J0 = Jq(U0)


# ---------------------------------------------------------------- 迭代
def iterate(target, method, tol=1e-10, kmax=60):
    """method: once / chord（固定 J0）/ newton（每步更新）/ broyden（秩一更新，补充）。"""
    u, J = U0.copy(), J0.copy()
    us, rs = [u.copy()], [q(u) - target]
    for _ in range(1 if method == "once" else kmax):
        if np.linalg.norm(rs[-1]) < tol:
            break
        if method == "newton":
            J = Jq(u)
        du = np.linalg.solve(J, -rs[-1])
        u = u + du
        r = q(u) - target
        if method == "broyden":                       # J += (dr - J du) du^T / du^T du
            J = J + np.outer(r - rs[-1] - J @ du, du) / (du @ du)
        us.append(u.copy()); rs.append(r)
    return np.array(us), np.array(rs)


def first_below(rs, tol):
    n = np.linalg.norm(rs, axis=1)
    k = np.nonzero(n < tol)[0]
    return int(k[0]) if len(k) else None


def level_curve(ustar, hs):
    """沿 p=r=0 的曲线做高度延拓：每个高度用 Newton 校正。"""
    out, u = [], ustar.copy()
    for h in hs:
        for _ in range(30):
            r = q(u) - np.array([h, 0, 0])
            if np.linalg.norm(r) < 1e-13:
                break
            u = u - np.linalg.solve(Jq(u), r)
        out.append(u.copy())
    return np.array(out)


def all_real_roots(target, n=4000, seed=1):
    """多初值 Newton 搜索 q(u)=target 的实根，用来确认行程范围内的解唯一。"""
    rng, roots = np.random.default_rng(seed), []
    for u in rng.uniform(-60, 60, (n, 3)):
        for _ in range(80):
            try:
                du = np.linalg.solve(Jq(u), target - q(u))
            except np.linalg.LinAlgError:
                break
            u = u + du
            if np.linalg.norm(du) < 1e-12:
                if np.linalg.norm(q(u) - target) < 1e-9 and \
                        all(np.linalg.norm(u - v) > 1e-6 for v in roots):
                    roots.append(u.copy())
                break
    return np.array(sorted(roots, key=np.linalg.norm))


def main():
    setup_style()
    R = {"A": A, "Ainv": Ainv, "detA": np.linalg.det(A), "condA": np.linalg.cond(A)}

    # ---- 核对：解析雅可比 vs 中心差分；Hessian 写法 vs 逐项写法
    rng = np.random.default_rng(0)
    e1 = e2 = 0.0
    for _ in range(200):
        u = rng.uniform(-4, 4, 3)
        num = np.column_stack([(q(u + 1e-5*e) - q(u - 1e-5*e)) / 2e-5 for e in np.eye(3)])
        e1 = max(e1, np.abs(num - Jq(u)).max())
        e2 = max(e2, np.abs(f(u) - B@u - .5*np.einsum("ijk,j,k->i", H, u, u)).max())
    R["check"] = {"jacobian_fd_err": e1, "hessian_form_err": e2}

    # ---- 第 1 问
    P = np.array([2., 0., 2.])
    R["part1"] = {"Jf0": Jf(U0), "Jq0": J0, "Jf202": Jf(P), "Jq202": Jq(P),
                  "det_Jq0": np.linalg.det(J0), "det_Jq202": np.linalg.det(Jq(P)),
                  "cond_Jq0": np.linalg.cond(J0), "cond_Jq202": np.linalg.cond(Jq(P)),
                  "q202": q(P), "f202": f(P), "Ainv_col1": Ainv[:, 0]}

    # ---- 第 2 问
    R["part2"], runs = {}, {}
    for h in (2.0, 4.0):
        tgt = np.array([h, 0, 0])
        rr = {}
        for m in ("once", "chord", "newton", "broyden"):
            us, rs = iterate(tgt, m)
            runs[h, m] = (us, rs)
            rr[m] = {"u": us[-1], "err": rs[-1], "norm": np.linalg.norm(rs[-1]), "iters": len(us)-1,
                     "iters_to": {t: first_below(rs, float(t)) for t in ("1e-1", "1e-2", "1e-3", "1e-6", "1e-10")},
                     "res_hist": np.linalg.norm(rs, axis=1), "err_hist": rs, "u_hist": us,
                     "umax": np.abs(us).max()}
        us_ = rr["newton"]["u"]
        d1 = runs[h, "once"][0][1]
        n = rr["chord"]["res_hist"]; nn = rr["newton"]["res_hist"]
        rr["theory"] = {
            "du1": d1, "one_step_resid_pred": quad(d1),            # 一次动作残差 = 二阶项
            "rho_chord": np.abs(np.linalg.eigvals(np.eye(3) - Jq(us_) @ np.linalg.inv(J0))).max(),
            "rho_chord_measured": n[-1] / n[-2] if n[-2] > 0 else None,
            "rho_chord_measured_mid": (n[-3] / n[-8]) ** (1/5),
            "newton_C": [nn[k+1] / nn[k]**2 for k in range(len(nn)-2)],
            "J_change_rel": np.linalg.norm(Jq(us_) - J0, 2) / np.linalg.norm(J0, 2),
            "Jq_star": Jq(us_)}
        roots = all_real_roots(tgt)
        rr["all_real_roots"] = roots
        rr["roots_in_box"] = int((np.abs(roots).max(axis=1) <= 4).sum())
        R["part2"][f"h{h:g}"] = rr

    # 逐次动作的完整记录：指令、真实姿态、误差
    with open(RES / "q1_iterations.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp); w.writerow(["目标h*", "做法", "动作次数k", "u1", "u2", "u3", "h", "p", "r", "h误差", "p误差", "r误差", "残差范数"])
        for (h, m), (us, rs) in runs.items():
            for k, (u, r) in enumerate(zip(us, rs)):
                w.writerow([h, m, k, *[f"{v:.10f}" for v in np.r_[u, q(u)]], *[f"{v:.6e}" for v in r], f"{np.linalg.norm(r):.6e}"])

    # 残差随“目标改变量”的缩放：q* = q0 + t (q_target - q0)
    ts = np.logspace(-2, 0, 25)
    sc = {}
    for h in (2.0, 4.0):
        dq = np.array([h, 0, 0]) - Q0
        sc[h] = np.array([np.linalg.norm(q(np.linalg.solve(J0, t*dq)) - Q0 - t*dq) for t in ts])
    R["scaling"] = {"t": ts, "h2": sc[2.0], "h4": sc[4.0],
                    "slope_h2": np.polyfit(np.log(ts), np.log(sc[2.0]), 1)[0],
                    "slope_h4": np.polyfit(np.log(ts), np.log(sc[4.0]), 1)[0],
                    "t_for_0.01mm": {k: (0.01 / sc[h][-1])**.5 for k, h in (("h2", 2.0), ("h4", 4.0))},
                    "dq_norm": {k: np.linalg.norm(np.array([h, 0, 0]) - Q0) for k, h in (("h2", 2.0), ("h4", 4.0))}}
    hs_sweep = np.linspace(0.0, 4.6, 93)
    sweep = {"h": hs_sweep, "once": [], "chord_it": [], "newton_it": [], "umax": []}
    for h in hs_sweep:
        tgt = np.array([h, 0, 0])
        sweep["once"].append(np.linalg.norm(iterate(tgt, "once")[1][-1]))
        c, n = iterate(tgt, "chord", 1e-3), iterate(tgt, "newton", 1e-3)
        sweep["chord_it"].append(len(c[0])-1); sweep["newton_it"].append(len(n[0])-1)
        sweep["umax"].append(np.abs(n[0][-1]).max())
    R["sweep"] = sweep

    # ---- 第 3 问
    us = runs[2.0, "newton"][0][-1]
    Js = Jq(us)
    M = Js[1:]                                       # 对应 p, r 的两行
    _, s, Vt = np.linalg.svd(M)
    d = Vt[-1] * np.sign(Vt[-1].sum())               # 零空间单位向量（SVD）
    d_cross = np.cross(M[0], M[1]); d_cross /= np.linalg.norm(d_cross) * np.sign(d_cross.sum())
    d_ones = np.linalg.solve(Jf(us), np.ones(3)); d_ones /= np.linalg.norm(d_ones)
    e = np.ones(3) / 3**.5
    amps = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
    base = q(us)
    tab = {n: [{"s": a, "dq": q(us + a*v) - base, "df": f(us + a*v) - f(us)} for a in
               [-x for x in amps[::-1]] + amps] for n, v in (("null", d), ("equal", e))}
    hs = np.linspace(1.0, 4.4, 171)
    curve = level_curve(us, hs)
    R["part3"] = {"u": us, "f": f(us), "Jf": Jf(us), "M": M, "sv": s, "d": d, "d_cross": d_cross, "d_ones": d_ones,
                  "Md": M @ d, "Me": M @ e, "Jq_d": Js @ d, "Jq_e": Js @ e, "Jf_d": Jf(us) @ d,
                  "Jf_e": Jf(us) @ e, "angle_deg": np.degrees(np.arccos(d @ e)),
                  "curv_d": quad(d), "curv_e": quad(e), "table": tab,
                  "drow_sums": Jf(us) @ np.ones(3),
                  "curve_h": hs, "curve_u": curve,
                  "du_unit_rise_null": d / (Js @ d)[0]}
    # 沿零空间方向直走升到 h=4 的倾斜，与沿曲线行走比较
    s4 = np.roots([quad(d)[0], (Js @ d)[0], -2.0]); s4 = float(np.real(s4[np.real(s4) > 0].min()))
    R["part3"]["straight_to_h4"] = {"s": s4, "u": us + s4*d, "q": q(us + s4*d)}
    dump("q1_results", R)

    figures(R, runs, ts, sc, sweep, us, d, e, hs, curve)
    report(R)


def figures(R, runs, ts, sc, sweep, us, d, e, hs, curve):
    # 图 1：执行器 1 的局部影响
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5))
    P = np.array([2., 0, 2.])
    for a, (J1, J2, lab, t, ti) in zip(ax, [
            (Jf(U0), Jf(P), ["支点 1", "支点 2", "支点 3"], "a", "对三个支点高度的影响 $\\partial f/\\partial u_1$"),
            (J0, Jq(P), ["$h$", "$p$", "$r$"], "b", "对平台姿态的影响 $\\partial q/\\partial u_1$")]):
        x = np.arange(3)
        for k, (J, c, l) in enumerate([(J1, BLUE, "$u=(0,0,0)$"), (J2, ORANGE, "$u=(2,0,2)$ mm")]):
            b = a.bar(x + (k-.5)*.36, J[:, 0], .33, color=c, label=l)
            for r, v in zip(b, J[:, 0]):
                a.text(r.get_x()+r.get_width()/2, v + (.03 if v >= 0 else -.03), f"{v:.3g}",
                       ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)
        a.axhline(0, color=INK2, lw=.7); a.set_xticks(x, lab); a.grid(axis="x", visible=False)
        a.margins(y=.16); a.set_ylabel("mm / mm"); panel(a, t, ti)
    ax[0].legend(loc="upper right")
    save(fig, "q1_actuator1")

    # 图 2：残差收敛
    style = {"once": ("一次动作（$J_0$）", BLUE, "D"), "chord": ("固定 $J_0$ 迭代", ORANGE, "o"),
             "newton": ("每步更新 $J$", AQUA, "s"), "broyden": ("Broyden 秩一更新（补充）", YELLOW, "^")}
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True)
    for a, h, t in zip(ax, (2.0, 4.0), "ab"):
        for m in ("chord", "broyden", "newton", "once"):
            n = np.linalg.norm(runs[h, m][1], axis=1)
            l, c, mk = style[m]
            a.semilogy(range(len(n)), np.maximum(n, 1e-16), marker=mk, color=c, label=l,
                       ms=6 if m == "once" else 3.8, lw=1.4, zorder=5 if m == "once" else 3)
        a.axhline(1e-2, color=MUTED, lw=.8); a.text(a.get_xlim()[1], 1.6e-2, "0.01 mm", ha="right", fontsize=7.5, color=INK2)
        a.set_xlabel("迭代（动作）次数 $k$"); panel(a, t, f"目标 $h={h:.2f}$ mm")
        a.set_ylim(1e-16, 20)
    ax[0].set_ylabel("姿态残差 $\\|q(u_k)-q^*\\|_2$ (mm)")
    hd, lb = ax[0].get_legend_handles_labels(); od = [3, 0, 2, 1]
    fig.legend([hd[i] for i in od], [lb[i] for i in od], loc="outside lower center", ncol=4)
    save(fig, "q1_convergence")

    # 图 3：分量误差
    fig, ax = plt.subplots(2, 3, figsize=(6.6, 3.7), sharex="row", sharey=True)
    for i, h in enumerate((2.0, 4.0)):
        for j, nm in enumerate(("h", "p", "r")):
            a = ax[i, j]
            for m in ("chord", "newton", "once"):
                rs = np.abs(runs[h, m][1][:, j]); l, c, mk = style[m]
                a.semilogy(range(len(rs)), np.maximum(rs, 1e-16), marker=mk, color=c, label=l, ms=3.4, lw=1.2)
            a.set_ylim(1e-16, 20); a.set_xlim(-.6, 14 if h == 2 else 30)
            a.set_title(f"$|{nm}-{nm}^*|$,  $h^*={h:.0f}$ mm", loc="left")
            if i == 1: a.set_xlabel("迭代次数 $k$")
        ax[i, 0].set_ylabel("误差 (mm)")
    ax[0, 2].legend(loc="upper right", fontsize=6.6, handlelength=1.4)
    save(fig, "q1_components")

    # 图 4：一次动作什么时候够用
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for h, c in ((2.0, BLUE), (4.0, ORANGE)):
        ax[0].loglog(ts, sc[h], color=c, marker="o", ms=3, label=f"朝向 $h^*={h:.0f}$ mm")
    ax[0].loglog(ts, sc[4.0][-1]*ts**2*2.2, color=MUTED, lw=1, label="斜率 2 参考线")
    ax[0].axhline(.01, color=INK2, lw=.7); ax[0].text(ts[0], .012, "0.01 mm", fontsize=7.5, color=INK2)
    ax[0].set_xlabel("调节量比例 $t$（$q^*_t=q_0+t(q^*-q_0)$）"); ax[0].set_ylabel("一次动作残差 (mm)")
    ax[0].legend(loc="lower right"); panel(ax[0], "a", "残差随调节量按平方增长")
    ok = np.array(sweep["umax"]) <= 4
    hh = sweep["h"]
    ax[1].plot(hh[ok], np.array(sweep["chord_it"])[ok], color=ORANGE, label="固定 $J_0$")
    ax[1].plot(hh[ok], np.array(sweep["newton_it"])[ok], color=AQUA, label="每步更新 $J$")
    for h in (2, 4): ax[1].axvline(h, color=MUTED, lw=.7)
    ax[1].set_xlabel("调平目标高度 $h^*$ (mm)"); ax[1].set_ylabel("达到 $10^{-3}$ mm 所需动作次数")
    ax[1].set_ylim(0, None); ax[1].legend(loc="upper left"); panel(ax[1], "b", "所需动作次数")
    save(fig, "q1_when_linear")

    # 图 5：零空间方向与等量指令方向
    s = np.linspace(-1, 1, 81); base = q(us)
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.6))
    for v, c, l in ((d, AQUA, "零空间方向 $d$"), (e, ORANGE, "等量指令方向 $e$")):
        D = np.array([q(us + x*v) - base for x in s])
        ax[0].plot(s, D[:, 0], color=c, label=l)
        ax[1].plot(s, D[:, 2], color=c, label=l)
        a_ = np.logspace(-3, 0, 25)
        T = [np.linalg.norm((q(us + x*v) - base)[1:]) for x in a_]
        ax[2].loglog(a_, T, color=c, marker="o", ms=2.8)
        ax[2].text(1e-3 if c == ORANGE else 8e-3, 5e-2 if c == ORANGE else 4e-8, "等量方向，斜率 1" if c == ORANGE else "零空间方向，斜率 2", fontsize=7.5, color=INK2)
    ax[0].set_ylabel("$\\Delta h$ (mm)"); ax[1].set_ylabel("$\\Delta r$ (mm)")
    ax[2].set_ylabel("$\\sqrt{\\Delta p^2+\\Delta r^2}$ (mm)")
    for a, t, ti in zip(ax, "abc", ("高度变化", "倾斜 $r$ 的变化", "总倾斜（双对数）")):
        a.set_xlabel("扰动幅度 $s$ (mm)" if t != "c" else "$|s|$ (mm)"); panel(a, t, ti)
    ax[0].legend(loc="upper left", fontsize=7.3)
    save(fig, "q1_nullspace")

    # 图 6：全局的“不倾斜曲线”与切线
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for k, c in enumerate((BLUE, ORANGE, AQUA)):
        ax[0].plot(hs, curve[:, k], color=c, label=f"$u_{k+1}$")
        slope = d[k] / R["part3"]["Jq_d"][0]
        ax[0].plot(hs, us[k] + slope*(hs-2), color=c, lw=.9, ls=(0, (4, 3)))
    ax[0].axvline(2, color=MUTED, lw=.7); ax[0].legend(loc="upper left", ncol=3)
    ax[0].set_ylim(-3.2, 4.6)
    ax[0].set_xlabel("平台高度 $h$ (mm)"); ax[0].set_ylabel("指令 (mm)")
    panel(ax[0], "a", "保持水平的指令曲线（实线）与切线（虚线）")
    x = np.linspace(-1.2, 2.45, 120)
    Q = np.array([q(us + z*d) for z in x])
    ax[1].plot(Q[:, 0], Q[:, 1], color=BLUE, label="$p$"); ax[1].plot(Q[:, 0], Q[:, 2], color=ORANGE, label="$r$")
    ax[1].axvline(2, color=MUTED, lw=.7); ax[1].axhline(0, color=INK2, lw=.6)
    ax[1].set_xlabel("沿 $d$ 直线走到的高度 $h$ (mm)"); ax[1].set_ylabel("倾斜 (mm)")
    ax[1].legend(loc="lower left"); panel(ax[1], "b", "沿固定方向 $d$ 走远后出现倾斜")
    save(fig, "q1_levelcurve")


def report(R):
    np.set_printoptions(precision=6, suppress=True)
    print("check", R["check"]); print("J0\n", J0, "\nJ(2,0,2)\n", R["part1"]["Jq202"])
    for h in ("h2", "h4"):
        for m in ("once", "chord", "newton", "broyden"):
            r = R["part2"][h][m]
            print(h, m, "u", r["u"], "err", r["err"], "it", r["iters"], r["iters_to"], "umax %.3f" % r["umax"])
        t = R["part2"][h]["theory"]
        print("  rho", t["rho_chord"], t["rho_chord_measured_mid"], "C", t["newton_C"], "dJ", t["J_change_rel"])
        print("  1-step resid pred", t["one_step_resid_pred"], "roots", R["part2"][h]["all_real_roots"].tolist())
    p = R["part3"]
    print("M\n", p["M"], "\nd", p["d"], p["d_ones"], "angle", p["angle_deg"], "Je", p["Jq_e"], "Jd", p["Jq_d"])
    print("curv", p["curv_d"], p["curv_e"], "straight", p["straight_to_h4"], "rowsum", p["drow_sums"])
    print("scaling", {k: v for k, v in R["scaling"].items() if k not in ("t", "h2", "h4")})


if __name__ == "__main__":
    main()
