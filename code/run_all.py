# -*- coding: utf-8 -*-
"""依次运行四题的主程序，并把结果与报告中的数值逐项核对。

    python run_all.py [题二使用的进程数]

结果写入 ../results，插图写入 ../figures。
"""
import platform
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
import numpy
import scipy

import common  # noqa: F401  统一控制台编码

HERE = Path(__file__).resolve().parent
print(f"Python {platform.python_version()}（{platform.system()} {platform.machine()}），NumPy {numpy.__version__}，"
      f"SciPy {scipy.__version__}，Matplotlib {matplotlib.__version__}", flush=True)
for name, extra in (("q1_platform.py", []), ("q2_cdma.py", sys.argv[1:2]), ("q3_channel.py", []), ("q4_eigenface.py", []), ("check_results.py", [])):
    t = time.time(); print(f"\n==== {name}", flush=True)
    r = subprocess.run([sys.executable, str(HERE / name), *extra], cwd=HERE)
    if r.returncode:
        sys.exit(f"{name} 运行失败（退出码 {r.returncode}）")
    print(f"---- 用时 {time.time()-t:.1f} s", flush=True)
