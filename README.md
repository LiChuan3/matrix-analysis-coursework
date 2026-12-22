# 矩阵应用作业：平台调平、多用户检测、信道估计、特征脸

《矩阵分析与应用》（INFO6101P.01）矩阵应用作业的全部程序、数值结果和插图。四道题各有一个主程序，只用 CPU，一条命令即可全部运行，并自动与报告中的数值核对。

[![复现检验](https://github.com/LiChuan3/matrix-analysis-coursework/actions/workflows/reproduce.yml/badge.svg)](https://github.com/LiChuan3/matrix-analysis-coursework/actions/workflows/reproduce.yml)

- [快速开始](#快速开始)
- [主要结果](#主要结果)
- [详细复现步骤](#详细复现步骤)
- [程序与输出文件](#程序与输出文件)
- [题四的数据](#题四的数据)
- [常见问题](#常见问题)

## 快速开始

需要 Python 3.10 或更高版本，首次运行需要联网。

```bash
git clone https://github.com/LiChuan3/matrix-analysis-coursework.git
cd matrix-analysis-coursework
python -m pip install -r requirements.txt
cd code
python run_all.py
```

运行结束时应看到：

```
共核对 41 项（125 个数值），不符 0 项。
```

## 主要结果

### 题一：三支点平台调平

由平面方程得到几何矩阵 A，建立姿态模型 q(u) = q₀ + A⁻¹f(u) 和雅可比矩阵 J_q = A⁻¹J_f，比较三种调平做法。

![题一：姿态残差随动作次数的变化](figures/q1_convergence.png)

| 目标高度 | 最终指令 (u₁, u₂, u₃) / mm | 一次动作的残差 | 固定雅可比，降到 0.01 mm | 每步更新，降到 0.01 mm |
|---|---|---|---|---|
| 2.00 mm | (1.684737, −0.995113, 1.203675) | 0.406 mm | 4 次 | 2 次 |
| 4.00 mm | (3.022441, 0.545945, 2.212194) | 1.382 mm | 8 次 | 3 次 |

只改变高度、不改变倾斜的方向为 d = (0.6195, 0.6614, 0.4229)，与三台执行器等量动作的方向相差 10.4°。倾斜误差沿 d 按扰动的平方增长，沿等量方向按一次方增长：

![题一：沿零空间方向与等量方向的扰动](figures/q1_nullspace.png)

### 题二：CDMA 多用户干扰消除

三用户同步上行，每个仿真点每用户 10⁶ 比特，比较匹配滤波（MF）、解相关（ZF）、MMSE、串行消除（SIC）、并行消除（PIC）和联合最大似然（ML）。标记为仿真值，曲线为推导出的精确误码率公式。

**第 1 问**，P₂ = P₃ = P，用户 1 的功率由小变大：

![题二第 1 问](figures/q2_exp1.png)

**第 2 问**，P₁ = P、P₂ = 0.1P，P₃/P₁ 取 0.1:0.1:3：

![题二第 2 问](figures/q2_exp2.png)

**第 3 问**，P₁ = P、P₂ = P₃ = 0.2P，扩频因子 Q 取 7、15、31、63、127、255：

![题二第 3 问](figures/q2_exp3A.png)

全部 326 个仿真点中，1277 次“仿真与公式”比较的标准化偏差均方根为 0.99，两者相符。

### 题三：信道估计

对信道 h = (0.75, −0.42, 0, 0.21) 作最小二乘估计，N = 200，L = 10，K = 20：

![题三：估计值随 k 的变化](figures/q3_cumulative.png)

| 使用全部 200 个样本 | h₀ | h₁ | h₂ | h₃ |
|---|---|---|---|---|
| 真值 | 0.75 | −0.42 | 0 | 0.21 |
| 单次训练数据 | 0.758 | −0.415 | 0.009 | 0.214 |
| 100 次独立训练的平均 | 0.7494 | −0.4201 | −0.0003 | 0.2107 |

估计误差与理论协方差 σ²(XᵀX)⁻¹ 一致：

![题三：估计误差与理论值](figures/q3_error.png)

### 题四：特征脸

Pointing'04 头部姿态库中的三人，每人 30 张训练、10 张测试，另加 30 张非人脸图像。

平均脸：

![题四：平均脸](figures/q4_mean.png)

协方差矩阵的前 32 个特征向量（特征脸），占总方差的 90.3%：

![题四：特征脸](figures/q4_eigenfaces.png)

维数由训练集的留一交叉验证和 90% 累计方差选定为 k = 32，**60 张测试图像共 0 次错误**（要求至多一次）：

![题四：维数选取](figures/q4_choose_k.png)

![题四：人脸判别](figures/q4_detection.png)

测试集只有 60 张，零错误略偏乐观。换成库中 15 人任取 3 人的全部 455 种组合，30 张测试人脸平均错 0.68 张，85.5% 的组合不超过 1 张，最多错 6 张。

## 详细复现步骤

### 第 1 步：准备 Python

在终端中查看版本，应为 3.10 或更高：

```bash
python --version
```

Linux 和 macOS 上命令可能是 `python3`，把下文的 `python` 相应替换即可。

### 第 2 步：取得程序

```bash
git clone https://github.com/LiChuan3/matrix-analysis-coursework.git
cd matrix-analysis-coursework
```

没有安装 git 时，点击页面上的 Code → Download ZIP，解压后在终端中进入该目录。

### 第 3 步：建立虚拟环境并安装依赖

虚拟环境使本项目的软件包与其他项目互不影响。

Windows（PowerShell）：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux 或 macOS：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

依赖只有 NumPy、SciPy、Matplotlib 和 Pillow。下载较慢时可以使用国内镜像：

```bash
python -m pip install -r requirements.txt -i https://mirrors.ustc.edu.cn/pypi/simple
```

### 第 4 步：运行

```bash
cd code
python run_all.py
```

程序依次完成：

1. 题一到题四的全部计算，数值写入 `results/`，插图写入 `figures/`；
2. 首次运行题四时，下载约 27 MB 的人脸库、核对 SHA-256、裁剪出 64×64 图像；
3. 运行 `check_results.py`，把新算出的结果与报告中引用的 125 个数值逐项比较。

题二使用多进程，运行中会显示进度。默认进程数在 8 核以内的计算机上为核数减一，更多核时为核数的一半；也可以指定，例如 `python run_all.py 4`。

也可以单独运行某一题：

```bash
python q1_platform.py
python q2_cdma.py 4        # 4 个进程
python q3_channel.py
python q4_eigenface.py
python check_results.py    # 只核对 results/ 中已有的结果
```

### 第 5 步：确认结果

- 屏幕最后一行为 `共核对 41 项（125 个数值），不符 0 项。` 如有不符，会逐项列出，程序以退出码 1 结束。
- `figures/` 中的插图应与本页所示相同。
- 随机种子固定，重复运行得到相同的结果；只有题四中三种分解方法的计时，以及数量级在 10⁻⁶ 以下的舍入误差会随机器变化。

### 参考用时

| 程序 | 48 核服务器 | 说明 |
|---|---|---|
| `q1_platform.py` | 7 秒 | |
| `q2_cdma.py` | 30 至 45 秒 | 与进程数大致成反比，3 至 4 核的机器约需 6 至 7 分钟 |
| `q3_channel.py` | 17 秒 | |
| `q4_eigenface.py` | 1 至 2 分钟 | 3 至 4 核的机器约需 2 至 9 分钟；不含首次下载人脸库的时间 |

### 已检验的环境

每次更新程序，GitHub Actions 都会在全新的机器上从头运行一遍，并核对数值：

| 系统 | Python | 依赖版本 |
|---|---|---|
| Ubuntu 26.04 | 3.13 | 最新版本（检验时为 NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.11.2、Pillow 13.0.0） |
| Windows Server 2025 | 3.12 | 同上 |
| macOS 26 | 3.12 | 同上 |
| Ubuntu 26.04 | 3.10 | NumPy 1.26.0、SciPy 1.12.0、Matplotlib 3.8.0、Pillow 10.0.0 |

运行记录见 [Actions](https://github.com/LiChuan3/matrix-analysis-coursework/actions)。

## 程序与输出文件

| 程序 | 内容 | 主要输出 |
|---|---|---|
| `code/q1_platform.py` | 姿态模型、雅可比矩阵、三种迭代与 Broyden 法、零空间、扰动检验 | `q1_results.json`、`q1_iterations.csv`（每次动作的指令、姿态与误差） |
| `code/q2_cdma.py` | 扩频序列、码片级仿真、六种检测算法、精确误码率公式 | `q2_results.json`、`q2_ber.csv`（全部仿真点） |
| `code/q3_channel.py` | 最小二乘估计、蒙特卡洛仿真、六种估计的比较 | `q3_results.json`、`q3_estimates.csv` |
| `code/q4_eigenface.py` | 特征脸、维数选取、识别、稳健性检验、PCA 与 SVD 的比较 | `q4_results.json`、`q4_eigenvalues.csv`（89 个特征值）、`q4_eigenfaces.npz`（全部特征向量）、`q4_test_predictions.csv`（逐张判定结果） |
| `code/q4_prepare_data.py` | 下载人脸库并裁剪 | `data/pointing04_crops.npz`、`data/nonface.npz` |
| `code/q4_crop_sensitivity.py` | 裁剪系数的对照实验，不包含在 `run_all.py` 中 | `q4_crop_sensitivity.json` |
| `code/check_results.py` | 逐项核对数值 | 屏幕输出 |
| `code/common.py` | 目录、随机种子、绘图样式 | |
| `code/run_all.py` | 依次运行以上主程序并核对 | |

`fonts/` 中是 Noto Sans SC 的子集（SIL Open Font License），保证插图中的中文在各系统上都能显示。

## 题四的数据

仓库不附人脸图像，程序首次运行时从官方地址下载。含有人脸照片的五幅插图（训练集、测试集、处理过程、重构、逐张判定结果）也不在仓库中，运行 `q4_eigenface.py` 后会生成到 `figures/`。来源、校验值和引用文献见 [data/README.md](data/README.md)。

自动下载失败时可以手工处理：

1. 用浏览器下载 http://crowley-coutaz.fr/HeadPoseDataSet/HeadPoseImageDatabase.tar.gz ；
2. 把文件放到 `data/` 目录，文件名不变，不要解压；
3. 重新运行 `python q4_eigenface.py`。

文件在别处时，用 `python q4_prepare_data.py --src 文件路径` 指定。

## 常见问题

**PowerShell 提示“禁止运行脚本”。** 先执行 `Set-ExecutionPolicy -Scope Process Bypass`，它只对当前窗口有效；或者不激活环境，直接使用 `.\.venv\Scripts\python.exe`。

**下载人脸库时中断。** 再次运行即可，会从断点继续。

**题二运行很慢，或计算机明显卡顿。** 用命令行参数减少进程数，例如 `python q2_cdma.py 2`。结果与进程数无关。

**核对时出现不符。** 确认没有修改 `common.py` 中的随机种子，以及 `results/` 中的文件都由同一次运行产生。
