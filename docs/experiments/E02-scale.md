# E02 · 指纹尺度归一化消融

[实验索引](README.md) · 计划 v1 · 依赖 [E01](E01-protocol.md) 冻结的 V2 协议及指标版本

## 假设与证据

历史 V1 的 `outputs/datasets/eval/summary.csv` 中，跨库 SIFT 和 CN 的 EER 分别为 46.12% 和 45.46%。这两个数只作背景。V2 必须重新运行基线。

[当前预处理](../../src/latent_fingerprint_core/data/preprocessing.py)按最长边缩放。假定两库都为 500 DPI，长边 504 和 357 像素缩至 256 后，理论纹线间距比约为 1.41。**加大统一画布仍保留这个比例**。B、C 检验分辨率，D、E 检验保留物理尺度的效果。视野、重叠、增强参数也可能影响结果。

## 实验组

| 组 | 处理 | 实现情况 |
|---|---|---|
| A | 256 方形画布 | 现有基线 |
| B / C | 384 / 512 方形画布 | 现有参数 |
| D | 原始像素，仅居中补白到统一边长，不裁切 | 待实现 |
| E | 按可信 DPI 重采样至 500 DPI 后补白 | 待实现，等同 D 时复用并记录 |
| F | 估计前景纹线周期，缩放到统一目标周期 | 待实现，预先冻结估计器、目标及失败回退 |
| G | 固定候选尺度集合后汇总匹配分数 | 待实现，记录搜索成本和负对分数漂移 |

第一轮仅做 A–D，优先三组共享身份协议与 SIFT、CN 两方法，共 24 个结果单元。先验证 A，再逐步扩到四个 FVC 子库和 Fingerprint Bitmaps。E–G 开跑前补充参数与验证集来源，禁止按测试表现选择参数。

## 运行约定

从仓库根目录执行。下例适用于 PowerShell 和已映射到本机路径的 V2 CSV。将环境变量设为冻结协议目录和本次唯一运行 ID。历史 WSL 路径不能直接用于 Windows。

```powershell
if (!$env:PROTOCOLS_DIR -or !$env:RUN_ID) { throw "Set PROTOCOLS_DIR and RUN_ID" }
$out = "outputs/experiments/$env:RUN_ID"
if (Test-Path $out) { throw "Choose a new RUN_ID" }
python scripts/eval_protocols.py --protocols-dir "$env:PROTOCOLS_DIR" --protocols crossmatch uareu cross_sensor_cm_uu --methods sift minutiae_cn --image-size 256 --num-workers 8 --output-dir "$out"
```

B、C 分别替换尺寸并更换 ID。[评估脚本](../../scripts/eval_protocols.py)会跳过缺失协议。核验每次 summary.csv 有 3 × 2 个唯一组合，逐一比对配对摘要、pair_id、标签和有限分数。记录零特征样本，禁止静默剔除。D 需同时适配两种提取器，确认内部不会再次缩放。

固定软件版本、线程数、输入方向、SIFT 特征上限 800、Gabor、RANSAC 和 CN 参数。报告实际缩放倍率、前景纹线周期、特征数、提取失败率和耗时。第二轮单独研究像素阈值随尺度调整的影响。

## 验收与决策

- 主比较为各方法跨库 D 对 A 的 EER 变化（百分点）。同时报告 AUC、TAR@FAR 1%、实际 FAR 和两组库内变化。按 E01 做逐主体敏感性分析。
- 建议探索门槛为跨库 EER 降低至少 5 个百分点，且任一库内 EER 恶化不超过 2 个百分点。逐方法判断，记录主体间差异。门槛用于选择后续实验，不代表统计显著性。
- 若 B/C 与 D 收益相近，先检查细节保留与参数尺度。若 D 优势稳定，优先验证 F。若各组均接近随机，复查身份、视野和重叠。缺组或配对不一致时停止比较。

## 交接

### v1.2 · E02-H 与 E02-I 库内诊断

[H 补白实验](runs/E02-H-20261231T035907Z-01.md)与 [I 上限实验](runs/E02-I-20261231T035957Z-01.md)均已完成。UareU 在 357 画布的 SIFT EER 为 13.00%，512 为 20.42%。提高 CN 上限使 UareU 恶化 2.66 个百分点，CrossMatch 改善 1.37 个百分点。保留 CN 80 作为共同基线。

复用预实验的库内配对和指标 v2。H 固定 UareU 原图，居中白边至 357、384、512，SIFT 800 和 CN 80 分别比较。I 固定原图补白至 512，比较 CN 80、160，在 UareU 之外增加 CrossMatch 库内复核，不做跨库打分。每个实验重跑 512 基线并核对 D。

以 512 原图补白、CN 80 或 SIFT 800 为参照，报告 EER 差及每次去掉一人所有关联配对后的差值范围。若方向反转则判为对主体敏感。辅助指标为 AUC、TAR@FAR≤1%、触顶图像比例和边缘点比例。后者按点汇总，包含落入补白区或距原图边界不足 8 像素的点，另列补白区占比。SIFT 并列响应可能超过 800，触顶按 ≥ 上限计算。画布变化同时影响 CLAHE 分块和 LocalStar 距离归一化，不单独归因于白边。

### v1.1 · 冻结前的工程预实验

两库说明仅定义各自编号。正式跨库结论仍等独立映射证据。为验证可执行性，先对候选交集运行独立 pilot，保留所有正对，负对按稳定顺序用 NumPy default_rng(42) 无放回抽取等量，三协议分别初始化。各组复用相同配对。跨库标签只作编号假设诊断，不决定身份、不调参、不替代正式 V2。D 补白至 512。预实验结果不用于正式门槛验收。

[预实验记录](runs/E02-pilot-20261230T064000Z-01.md)覆盖 A–D。H、I 的 512 基线均逐对复现 D。正式跨库运行仍等 E01 验收。[E03](E03-roi.md)已验证补白区域 SIFT 点的影响。新增 CN 点质量仍待单独检查。
