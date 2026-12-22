# 题四的数据

| 文件 | 来源 | 是否随仓库提供 |
|---|---|---|
| `nonface_public.npz` | scikit-image、scikit-learn 自带的公开图像：20 张测试用非人脸，300 张独立检验裁片 | 是 |
| `HeadPoseImageDatabase.tar.gz` | Pointing'04 头部姿态库官方压缩包，28,512,828 字节 | 否，首次运行题四时自动下载 |
| `pointing04_crops.npz` | 由上面的压缩包裁剪得到：15 人 × 2 个序列 × 30 个姿态，64×64 灰度 | 否，自动生成 |
| `nonface.npz` | 非人脸图像汇总：测试 30 张、背景训练样本 600 张、独立检验 450 张 | 否，自动生成 |

人脸库主页：http://crowley-coutaz.fr/HeadPoseDataSet/ 。没有找到允许再分发的说明，所以仓库不附人脸图像，由程序直接从官方地址下载。

压缩包的 SHA-256：

```
5629cb428f38c65ba0220f480ea53ba859f56fbfc5a34e7396a981f0485ed209
```

引用文献：N. Gourier, D. Hall, J. L. Crowley. *Estimating Face Orientation from Robust Detection of Salient Facial Features*. Proceedings of Pointing 2004, ICPR International Workshop on Visual Observation of Deictic Gestures, Cambridge, UK, 2004.
