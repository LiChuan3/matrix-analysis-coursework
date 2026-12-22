# -*- coding: utf-8 -*-
"""题四数据准备：由 Pointing'04 头部姿态库裁剪人脸，并生成非人脸图像。

    python q4_prepare_data.py                 # data/ 中没有原始压缩包时自动下载（约 27 MB，可断点续传）
    python q4_prepare_data.py --src 路径       # 使用已下载的 HeadPoseImageDatabase.tar.gz 或解压后的目录

原库：http://crowley-coutaz.fr/HeadPoseDataSet/ （15 人 × 2 个拍摄序列 × 93 个姿态，附人脸框标注）
输出 data/pointing04_crops.npz 与 data/nonface.npz（测试用非人脸 30 张、背景类样本 600 张、独立检验 450 张）。
q4_eigenface.py 找不到这两个文件时会自动调用本脚本，一般不必单独运行。
"""
import argparse
import hashlib
import http.client
import io
import re
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from common import DATA, SEED

URL = "http://crowley-coutaz.fr/HeadPoseDataSet/HeadPoseImageDatabase.tar.gz"
SHA256 = "5629cb428f38c65ba0220f480ea53ba859f56fbfc5a34e7396a981f0485ed209"
SIZE_BYTES = 28512828
ARCHIVE = DATA / "HeadPoseImageDatabase.tar.gz"
DIGEST = {"pointing04_crops": "d08f9e680364d590", "nonface": "35360933ccfe15a1"}         # 输出数组的校验值
SIZE, SCALE = 64, 1.5                                                           # 裁剪尺寸；正方形边长 / 人脸框长边
PAT = re.compile(r"Person\d\d/person+e?(\d\d)(\d)(\d\d)([+-]\d+)([+-]\d+)\.jpg$")
PAN = [-45, -30, -15, 0, 15, 30, 45]
GRID = [(t, p) for t in (-15, 0, 15) for p in PAN]                              # 21 个姿态
EXTRA = [(-30, 0), (30, 0), (-30, 30), (30, -30), (30, 30), (-30, -30), (-30, 15), (30, 15), (-30, -15)]
POSES = GRID + EXTRA                                                            # 30 个训练姿态 (俯仰, 偏航)


def download(path=ARCHIVE, tries=20):
    """下载原始压缩包（支持断点续传），核对 SHA-256 后保存。"""
    path.parent.mkdir(exist_ok=True)
    part = path.with_suffix(".part"); buf = bytearray(part.read_bytes() if part.exists() else b"")
    print(f"下载人脸库 {URL}（约 27 MB，网络较慢时需要几分钟）", flush=True)
    for i in range(tries):
        try:
            head = {"User-Agent": "Mozilla/5.0"}
            if buf:
                head["Range"] = f"bytes={len(buf)}-"
            with urllib.request.urlopen(urllib.request.Request(URL, headers=head), timeout=30) as r:
                if buf and r.status != 206:                     # 服务器不支持续传时从头开始
                    buf.clear()
                shown = len(buf) >> 22
                while chunk := r.read(1 << 16):
                    buf += chunk
                    if len(buf) >> 22 > shown:
                        shown = len(buf) >> 22; print(f"  已下载 {len(buf)/2**20:.0f} MB", flush=True)
        except (OSError, http.client.HTTPException) as e:
            print(f"  连接中断（{e}），从 {len(buf)/2**20:.1f} MB 处继续", flush=True)
        if hashlib.sha256(buf).hexdigest() == SHA256:
            path.write_bytes(buf); part.unlink(missing_ok=True)
            return path
        if len(buf) >= SIZE_BYTES:                              # 长度已够而内容不符：重新下载
            buf.clear()
        part.write_bytes(buf); time.sleep(2)
    sys.exit(f"下载失败。请用浏览器下载 {URL}\n放到 {path} 后重新运行。")


def load_db(src=None):
    """读入所需的 900 张照片（灰度）与人脸框。返回 图像 F[人,序列,俯仰,偏航]、人脸框 B[同上]=(中心x, 中心y, 宽, 高)。"""
    src = Path(src) if src else (ARCHIVE if ARCHIVE.exists() else download())
    F, B = {}, {}
    def add(name, read):
        m = PAT.search(name.replace("\\", "/"))
        if m and (int(m[4]), int(m[5])) in POSES:
            key = (int(m[1]), int(m[2]), int(m[4]), int(m[5]))
            F[key] = Image.open(io.BytesIO(read(name))).convert("L")
            B[key] = [int(v) for v in read(name[:-3] + "txt").decode().split()[-4:]]
    if src.is_dir():
        for f in sorted(src.glob("**/Person*/*.jpg")):
            add(str(f), lambda n: Path(n).read_bytes())
    else:
        with tarfile.open(src) as tar:
            files = {m.name: tar.extractfile(m).read() for m in tar if m.isfile() and "Person" in m.name}
        for n in sorted(files):
            add(n, files.__getitem__)
    if len(F) != 15 * 2 * len(POSES):
        sys.exit(f"原始图像不完整：需要 {15*2*len(POSES)} 张，找到 {len(F)} 张（{src}）")
    return F, B


def crop(im, x, y, side, size=SIZE):
    r = side / 2
    return np.asarray(im.transform((size, size), Image.EXTENT, (x-r, y-r, x+r, y+r), Image.BICUBIC), np.uint8)


def face_array(F, B, scale=SCALE):
    """15 人 × 2 序列 × 30 姿态 × 64 × 64。"""
    img = np.zeros((15, 2, len(POSES), SIZE, SIZE), np.uint8)
    for (p, s, t, a), im in F.items():
        x, y, w, h = B[p, s, t, a]
        img[p-1, s-1, POSES.index((t, a))] = crop(im, x, y, scale * max(w, h))
    return img


def digest(arrays):
    return hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)).hexdigest()[:16]


def main(src=None):
    F, B = load_db(src)
    img = face_array(F, B)
    show = [(p, 2, 0, 30) for p in (1, 2, 3)]                                  # 图示处理过程用的三张原始照片
    np.savez_compressed(DATA / "pointing04_crops.npz", img=img, poses=np.array(POSES), scale=SCALE,
                        raw_box=np.array([B[k] for k in show]), **{f"raw_{i}": np.asarray(F[k]) for i, k in enumerate(show)})

    # 非人脸测试图像：同一批照片里的墙面、衣物、头发 10 张 + 公开图像 20 张（后者随附于 nonface_public.npz）
    out, name = [], []
    spots = [(55, 60), (330, 60), (60, 236), (325, 236)]
    for j in range(10):
        p, (t, a) = j % 3 + 1, GRID[(7*j) % 21]
        out.append(crop(F[p, 2, t, a], *spots[j % 4], 100)); name.append(f"场景{j+1}")
    pub = np.load(DATA / "nonface_public.npz")
    # 场景裁片：位置随机，但不得与放大 1.2 倍的人脸标注框相交（可含头发、衣物、墙面，不含人脸）
    rng = np.random.default_rng(SEED)
    def scene(ids, series, count):
        res = []
        while len(res) < count:
            key = (int(rng.choice(ids)), series, *POSES[rng.integers(30)])
            x, y, w, h = B[key]; side = rng.uniform(75, 110)
            cx, cy = rng.uniform(side/2, 384-side/2), rng.uniform(side/2, 288-side/2)
            if abs(cx-x) >= (side + 1.2*w)/2 or abs(cy-y) >= (side + 1.2*h)/2:
                res.append(crop(F[key], cx, cy, side))
        return np.array(res)
    background = scene(range(4, 16), 1, 600)            # 背景类训练样本：只来自第 4–15 号人，与测试无重叠
    check_scene = scene([1, 2, 3], 2, 150)              # 独立检验：场景裁片
    nf = np.concatenate([np.array(out), pub["img"]])
    np.savez_compressed(DATA / "nonface.npz", img=nf, name=np.array(name + list(pub["name"])), background=background,
                        check_scene=check_scene, check_public=pub["check_public"])
    got = {"pointing04_crops": digest([img]), "nonface": digest([nf, background, check_scene, pub["check_public"]])}
    same = got == DIGEST
    print(f"人脸 {img.shape}，非人脸测试 {len(nf)} 张，背景 {len(background)} 张。",
          "与报告所用数据逐字节一致。" if same else f"与报告所用数据有细微差别（JPEG 解码库版本不同时会出现）：{got}", flush=True)
    return same


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="题四数据准备")
    ap.add_argument("--src", help="HeadPoseImageDatabase.tar.gz 或解压后的目录；省略时自动下载")
    main(ap.parse_args().src)
