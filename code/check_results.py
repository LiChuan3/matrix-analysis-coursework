# -*- coding: utf-8 -*-
"""把 results/ 中的结果与报告正文引用的数值逐项比较。运行：python check_results.py

容差按数据性质给定：确定性计算取显示精度；随机仿真的随机数流已固定，容差只用来吸收不同平台浮点舍入造成的个别差别。
有任何一项不符时退出码为 1。
"""
import json
import sys

import numpy as np

from common import RES

q1, q2, q3, q4 = (json.loads((RES / f"q{i}_results.json").read_text(encoding="utf-8")) for i in (1, 2, 3, 4))
rows = []


def check(where, what, got, want, tol):
    got, want = np.atleast_1d(np.array(got, float)), np.atleast_1d(np.array(want, float))
    rows.append((where, what, got, want, bool(got.shape == want.shape and np.all(np.abs(got - want) <= tol))))


# ---------------------------------------------------------------- 题一
P1, h2, h4, P3 = q1["part1"], q1["part2"]["h2"], q1["part2"]["h4"], q1["part3"]
check("题一 第1问", "几何矩阵 A 的行列式", q1["detA"], 1.6, 1e-12)
check("题一 第1问", "A 的逆矩阵", q1["Ainv"], [[.5, .5, 0], [-.5, .5, 0], [-.375, -.875, 1.25]], 1e-12)
check("题一 第1问", "u=0 处姿态雅可比", P1["Jq0"], [[.54, .56, .08], [-.46, .44, .02], [-.3825, -.745, 1.14]], 1e-12)
check("题一 第1问", "u=(2,0,2) 处姿态雅可比", P1["Jq202"], [[.62, .67, .17], [-.54, .43, .11], [-.055, -.8775, 1.32]], 1e-12)
check("题一 第1问", "解析雅可比与中心差分的最大差", q1["check"]["jacobian_fd_err"], 0, 1e-8)
check("题一 第2问", "h=2 的最终指令", h2["newton"]["u"], [1.684737, -.995113, 1.203675], 1e-6)
check("题一 第2问", "h=4 的最终指令", h4["newton"]["u"], [3.022441, .545945, 2.212194], 1e-6)
check("题一 第2问", "一次动作残差（h=2, 4）", [h2["once"]["norm"], h4["once"]["norm"]], [.4064, 1.3819], 1e-4)
check("题一 第2问", "降到 1e-10 mm 的次数（h=2：固定/更新/Broyden）", [h2[m]["iters"] for m in ("chord", "newton", "broyden")], [13, 4, 8], 0)
check("题一 第2问", "降到 1e-10 mm 的次数（h=4：固定/更新/Broyden）", [h4[m]["iters"] for m in ("chord", "newton", "broyden")], [31, 5, 9], 0)
check("题一 第2问", "降到 0.01 mm 的次数", [x[m]["iters_to"]["1e-2"] for x in (h2, h4) for m in ("chord", "newton")], [4, 2, 8, 3], 0)
check("题一 第2问", "固定雅可比的理论收敛率", [h2["theory"]["rho_chord"], h4["theory"]["rho_chord"]], [.131, .459], 5e-4)
check("题一 第3问", "零空间方向 d", P3["d"], [.619455, .661389, .422894], 1e-6)
check("题一 第3问", "d 与等量方向的夹角（度）", P3["angle_deg"], 10.374, 1e-3)
check("题一 第3问", "J_q d 与 J_q e", [P3["Jq_d"], P3["Jq_e"]], [[.77174, 0, 0], [.71757, -.00795, .27155]], 1e-5)

# ---------------------------------------------------------------- 题二
e1, e2, eb = q2["e1"], q2["e2"], q2["ebn0_for_1e-3"]
check("题二 模型", "Q=31 时三个互相关（乘以 Q）", [q2["corr"]["A31"][r] for r in ("R12Q", "R13Q", "R23Q")], [7, 7, 7], 0)
check("题二 模型", "Q=31、7 的解相关效率", [q2["corr"]["A31"]["eta_zf"], q2["corr"]["A7"]["eta_zf"]], [.917, .476], 5e-4)
check("题二 校验", "仿真与理论的标准化偏差均方根", q2["z_rms"], .990, .01)
for x, v in (("0.95", (1.46e-2, None, None, 1.65e-3)), ("1.025", (None, None, None, 1.14e-2))):
    for d, w in zip(("MF", "ZF", "MMSE", "SIC"), v):
        if w: check("题二 第1问", f"P1/P={x} 时 {d} 的误码率", e1[x]["sim"][d], w, .012*w)
check("题二 第2问", "-3.8 dB，MF 在 P3/P1=0.1、3 的误码率", [e2["0.42/0.1"]["sim"]["MF"], e2["0.42/3.0"]["sim"]["MF"]], [3.4e-4, 8.2e-3], [1e-5, 6e-5])
check("题二 第2问", "-10 dB、P3/P1=0.1：MF、ZF、MMSE", [e2["0.1/0.1"]["sim"][d] for d in ("MF", "ZF", "MMSE")], [4.1e-2, 4.5e-2, 4.05e-2], 6e-4)
check("题二 第3问", "Q=7 达到 1e-3 所需 Eb/N0：MF、ZF、MMSE、PIC", [eb[f"A7/{d}"] for d in ("MF", "ZF", "MMSE", "PIC")], [11.68, 10.01, 8.82, 14.50], .01)
check("题二 第3问", "Q=31 达到 1e-3 所需 Eb/N0：ZF、PIC、单用户", [eb[f"A31/{d}"] for d in ("ZF", "PIC", "SU")], [7.17, 7.17, 6.79], .01)

# ---------------------------------------------------------------- 题三
check("题三 第2问", "k=20 单次估计", q3["single"][-1], [.7582, -.4149, .0089, .2144], 6e-5)
check("题三 第2问", "k=20 的 100 次平均估计", q3["mean"][-1], [.7494, -.4201, -.0003, .2107], 6e-5)
check("题三 第2问", "k=1 单次估计", q3["single"][0], [.7498, -.4147, .0159, .2176], 6e-5)
check("题三 第2问", "k=20 的标准差", q3["std"][-1], [.0067, .0070, .0059, .0077], 6e-5)
check("题三 第2问", "批处理与递推 LS 的最大差", q3["recursive_vs_batch"], 0, 1e-12)
check("题三 补充", "k=20 的均方误差（×1e-4）：3、4、10 抽头", [1e4*q3["mse"][n][-1] for n in ("LS3", "LS4", "LS10")], [1.5, 2.0, 5.4], .06)
check("题三 补充", "LMS 的稳态误差（×1e-3）", 1e3*q3["mse"]["LMS4"][-1], 1.12, .006)

# ---------------------------------------------------------------- 题四
check("题四 第3问", "前 8 个特征值", q4["eig"][:8], [1025.1, 666.1, 194.5, 170.3, 140.9, 138.6, 94.3, 80.4], .06)
check("题四 第3问", "特征方程的最大残差", q4["svd"]["Cv_residual"], 0, 1e-10)
check("题四 第4问", "选定的维数 k", q4["k"], 32, 0)
check("题四 第4问", "k=32 的累计方差", q4["cum"][31], .903, 5e-4)
check("题四 第4问", "三个阈值", [q4["tau"], q4["taud"], q4["taur"]], [.448, .463, .733], 1e-3)
check("题四 第4问", "识别错误、漏检、误收、总错误", [q4[x] for x in ("id_errors", "miss", "false_accept", "total_errors")], [0, 0, 0, 0], 0)
check("题四 稳健性", "455 种组合的平均错误数与“不超过 1 张”的比例", [q4["robust"]["tri_mean"], q4["robust"]["tri_le1"]], [.68, .855], 6e-3)
check("题四 稳健性", "独立检验：其余人脸漏检、场景误收、公开图误收", [q4["indep"]["rest_miss"][0], q4["indep"]["scene_accept"][0], q4["indep"]["public_accept"][0]], [1, 7, 21], 0)
check("题四 第6问", "快照法与 SVD 的特征值相对差", q4["svd"]["eig_rel_diff"], 0, 1e-12)

fmt = lambda v: " ".join(f"{x:.6g}" for x in v.ravel())
bad = [r for r in rows if not r[4]]
for where, what, got, want, ok in rows:
    print(f"[{'通过' if ok else '不符'}] {where}｜{what}" + ("" if ok else f"\n        计算值 {fmt(got)}\n        报告值 {fmt(want)}"))
print(f"\n共核对 {len(rows)} 项（{sum(r[3].size for r in rows)} 个数值），不符 {len(bad)} 项。")
sys.exit(1 if bad else 0)
