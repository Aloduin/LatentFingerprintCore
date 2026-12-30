# LatentFingerprintCore 数据集调研与规范文档

本文档汇总了当前本地（`D:\Dataset\archive` / `/mnt/d/Dataset/archive`）已接入的 **7 组生物特征数据集（共 59,578 张去重图像）** 的学术来源、采集设备、技术规格、本地实测统计、数据清洗注意事项与引用信息（BibTeX），同时补充规划拓展的数据集以及**潜在指纹（Latent Fingerprint）研究推荐基准**。

> [!IMPORTANT]
> **研究定位提醒**：本地数据集覆盖了「合成篡改」「真实同传感器多按压」「真实跨传感器（CrossMatch ↔ UareU）」「跨会话移动端掌纹」四类场景，但**尚不包含真实犯罪现场/潜粉提取的 Latent Fingerprint 数据**。第 4 节列出了当前学术界主流且合规可获取的潜指数据集获取途径。

---

## 1. 本地数据集总览

| 数据集目录名 | Adapter 名称 | 模态 | 图像数（去重） | 主体 / ID | 分辨率 / 位深 | 传感器 / DPI | 核心研究定位 |
|---|---|---|---:|---:|---|---|---|
| `SOCOFing` | `socofing` | 指纹 | 55,270 | 600 人 / 6,000 指 | `96×103` (54,837) / `241×298` (433)；8/24/32-bit BMP | 合成篡改 / 非标准低分 | 流水线验证、Open-set 深度表征训练、`CR/Obl/Zcut` 鲁棒性消融 |
| `CrossMatch_Sample_DB` | `crossmatch` | 指纹 | 408 | 9 人 / 51 指 | `504×480` / 8-bit 调色板 TIFF (`P`) | Cross Match Verifier 300 / 500 dpi | 真实光学 500 dpi 多按压 + 与 UareU **跨传感器** |
| `UareU_sample_DB` | `uareu` | 指纹 | 520 | 7 人 / 65 指 | `326×357` / 8-bit 调色板 TIFF (`P`) | DigitalPersona U.are.U 4000 / 500 dpi | 真实光学 500 dpi 多按压 + 与 CrossMatch **跨传感器** |
| `DB1_B`–`DB4_B` | `fvc` | 指纹 | 320 | 40 指（4 库各 10×8） | 见下文分库表 / 8-bit 灰度 TIFF (`L`) | 3 种真实传感器 + SFinGe 合成 / ~500–512 dpi | 经典 FVC2004 湿干/弹性形变/低质基准 |
| `fingerprint_bitmaps` | `fingerprint_bitmaps` | 指纹 | 168 | 21 指 × 8 次 | `256×256` / 24-bit RGB BMP | 平面按压（见 2.5 节） | 轻量多按压快速验证集 |
| `THUPALMLAB` | `tsinghua_palm` | 掌纹 | 1,280 | 80 人 / 160 掌 | `2040×2040` / 8-bit 灰度 BMP (`L`) | 高分掌纹采集仪 / 500 ppi | 高分辨率脊线匹配与跨域掌纹研究 |
| `Birjand University Mobile Palmprint Database (BMPD)` | `bmpd` | 掌纹 | 1,612 | 41 人 / 81 掌 | 多为 `3264×2448` / 24-bit RGB JPG | 手机非接触采集 | **跨会话**移动端掌纹与姿态/光照鲁棒性 |

---

## 2. 本地数据集详情档案

### 2.1 SOCOFing（Sokoto Coventry Fingerprint Dataset）

- **来源与简介**：由英国考文垂大学与尼日利亚索科托州研究人员于 2018 年发布，包含 600 名非洲裔受试者的 6,000 张真实指纹及 3 类合成篡改版本（用于模拟指纹伪造/损毁/遮挡），每种篡改按强度分为 `Easy` / `Medium` / `Hard` 三级：
  - **`CR`（Central Rotation）**：指纹中心局部旋转，破坏细节点位置与方向流。
  - **`Obl`（Obliteration）**：局部擦除/平滑（模拟烧伤、磨损、化学腐蚀）。
  - **`Zcut`（Z-cut）**：Z 字形切割与错位拼接（严重破坏脊线连续性）。
- **命名规则**：
  - 真实图：`<subject>__<M|F>_<Left|Right>_<finger>_finger.BMP`
  - 篡改图：`<subject>__<M|F>_<Left|Right>_<finger>_finger_<CR|Obl|Zcut>.BMP`
- **本地实测统计（[eda_summary.json](../outputs/socofing/eda_summary.json)）**：
  - 总计去重 **55,270 张**：`Real` 6,000 / `Easy` 17,931 / `Medium` 17,067 / `Hard` 14,272。
  - 篡改分布：`Obl` 17,854 / `CR` 16,439 / `Zcut` 14,977。
  - 性别严重不均：男 **4,770 张（79.5%）** / 女 **1,230 张（20.5%）**（划分时已按性别分层）。
- **数据坑与预处理注意**：
  1. **解压双份重复**：顶层 `Real/`、`Altered/` 与嵌套 `SOCOFing/Real/`、`SOCOFing/Altered/` 内容完全一致，Adapter 默认仅读取顶层一套。
  2. **分辨率与位深异常**：54,837 张为 `96×103`（其中 Real 为 32-bit BGRA BMP，Altered 为 8-bit BMP）；另有 **433 张为 `241×298`**（含 44 张 24-bit Real BMP 及 389 张 Altered 派生图），统一转灰度并做等比归一化。
  3. **合成局限性**：`Altered` 与 `Real` 源自**同一张像素采样**，未篡改区域像素几乎一致（因此 SIFT 在 Open-set 4,500 对上可达 **0.18% EER**），**不能单独用来衡量真实跨按压或潜指算法性能**。
- **引用**：
  - Shehu, Y. I., Ruiz-Garcia, A., Palade, V., & James, A. (2018). *Sokoto Coventry Fingerprint Dataset*. arXiv:1807.10609. DOI: `10.48550/arXiv.1807.10609`.
  - 配套论文：Shehu et al. (2018). *Detection of Fingerprint Alterations Using Deep Convolutional Neural Networks*. ICANN 2018, LNCS, Springer.
  ```bibtex
  @article{shehu2018socofing,
    title={Sokoto Coventry Fingerprint Dataset},
    author={Shehu, Yahaya Isah and Ruiz-Garcia, Ariel and Palade, Vasile and James, Anne},
    journal={arXiv preprint arXiv:1807.10609},
    year={2018}
  }
  ```

---

### 2.2 CrossMatch_Sample_DB（Neurotechnology 光学样本库）

- **来源与简介**：Neurotechnology（VeriFinger / MegaMatcher SDK 厂商）早期公开发布的光学指纹样本库，用于算法演示与跨传感器互操作测试。
- **采集设备与规格**：
  - 传感器：**Cross Match Verifier 300** 光学采集仪
  - 分辨率：**500 dpi**，`504×480` 像素
  - 文件格式：调色板索引 TIFF（Pillow 模式 `'P'`）
- **命名规则**：`xxx_yyy_zzz.tif`（`xxx` = 主体 ID，`yyy` = 手指 ID，`zzz` = 采集序号 1–8，源自目录内 `readme.txt`）。
- **本地实测统计**：**408 张**，9 名主体（`012, 013, 017, 022, 027, 045, 047, 057, 076`），51 根手指 × 8 次采集。
- **数据坑**：TIFF 为调色板 `'P'` 模式，直接使用 OpenCV `imdecode` 可能读取到索引值而非真实亮度，[io.py](../src/latent_fingerprint_core/utils/io.py) 已改为对 `.tif/.tiff` 使用 Pillow `.convert("L")` 解码。
- **重要价值**：与 `UareU_sample_DB` 共享 **7 名主体、39 根手指**，构成真实的 **CrossMatch ↔ UareU 跨传感器验证基准**（`cross_sensor_cm_uu_pairs.csv`，2,400 对）。

---

### 2.3 UareU_sample_DB（Neurotechnology 光学样本库）

- **来源与简介**：与 `CrossMatch_Sample_DB` 同源，由 Neurotechnology 提供的另一款主流光学采集仪样本库，常用于验证细节点提取器与跨传感器匹配鲁棒性。
- **采集设备与规格**：
  - 传感器：**DigitalPersona U.are.U 4000** 光学采集仪
  - 分辨率：**500 dpi**，`326×357` 像素（视场明显小于 CrossMatch）
  - 文件格式：调色板索引 TIFF（Pillow 模式 `'P'`）
- **命名规则**：与 CrossMatch 相同（`xxx_yyy_zzz.tif`）。
- **本地实测统计**：**520 张**，7 名主体（`012, 013, 017, 022, 027, 057, 076`，**全部出现在 CrossMatch 中**），65 根手指 × 8 次采集。
- **跨传感器关键坑**：虽然两者标称均为 **500 dpi**，但画幅相差很大（`504×480` vs `326×357`）。如果盲目将两张全图缩放到同一固定尺寸（如 `256×256`），会人为制造约 **40% 的相对脊线尺度畸变**，导致跨传感器 EER 飙升至 ~45%。**必须采用物理 DPI / 脊线周期归一化（保持像素比例，通过裁剪/滑窗/局部 patch 匹配）**。

---

### 2.4 FVC2004 Set B（`DB1_B`–`DB4_B`）

- **来源与简介**：**FVC2004**（Third International Fingerprint Verification Competition，第三届国际指纹验证竞赛）官方发布的开发/调试子集（Set B）。与早期 FVC2000/2002 相比，FVC2004 故意引入了显著的**干/湿手指、按压扭曲、局部形变与低质量样本**，难度显著更高。
- **分库传感器与规格（本地尺寸与官方 FVC2004 完全吻合）**：

| 子库 | 采集传感器 / 生成技术 | 图像分辨率 | 标称 DPI | 本地数量 |
|---|---|---|---|---:|
| `DB1_B` | Optical — **CrossMatch V300** | `640×480` | 500 dpi | 80（10 指 × 8 次） |
| `DB2_B` | Optical — **DigitalPersona U.are.U 4000** | `328×364` | 500 dpi（部分文献注明约 569 dpi 缩放） | 80（10 指 × 8 次） |
| `DB3_B` | Thermal Sweeping — **Atmel FingerChip FCD4B14CB** | `300×480` | 512 dpi | 80（10 指 × 8 次） |
| `DB4_B` | Synthetic — **SFinGe** 合成指纹生成器 | `288×384` | 500 dpi | 80（10 指 × 8 次） |

- **命名规则**：`<finger_id>_<impression>.tif`（如 `101_1.tif`–`110_8.tif`），8-bit 灰度 TIFF（`'L'`）。
- **注意事项**：
  - Set B 仅为小规模开发调试集（每库 10 指），适合做算法诊断与消融；正式发表论文若做 FVC 对比，建议进一步申请或使用完整 **Set A**（每库 100 指 × 8 次 = 800 张）。
  - 本机实测 TIFF 头内 DPI 标签为 `(1, 1)`，未写入真实值，Adapter 已按官方规格补填 `500 dpi`（后续对 `DB3_B` 如做精确尺度对齐可按 `512 dpi` 微调）。
- **引用**：
  - Maio, D., Maltoni, D., Cappelli, R., Wayman, J. L., & Jain, A. K. (2004). *FVC2004: Third Fingerprint Verification Competition*. ICBA 2004, LNCS vol. 3072, pp. 1–7, Springer.
  ```bibtex
  @inproceedings{maio2004fvc2004,
    title={FVC2004: Third Fingerprint Verification Competition},
    author={Maio, Dario and Maltoni, Davide and Cappelli, Raffaele and Wayman, James L and Jain, Anil K},
    booktitle={International Conference on Biometric Authentication (ICBA)},
    volume={3072},
    pages={1--7},
    year={2004},
    publisher={Springer}
  }
  ```

---

### 2.5 `fingerprint_bitmaps`（Shivang Patel Fingerprint Dataset）

- **来源与简介**：对应开源指纹验证项目 *Fingerprint Verification System (FVS)* 的 **Shivang Patel Fingerprint Dataset**（收录于 `robertvazan/fingerprint-datasets` 等学术资源索引中），为轻量级平面按压指纹测试集。
- **规格与命名**：`<finger_id>_<scan>.bmp`，21 根手指 × 8 次平面按压 = **168 张**，`256×256` 像素，24-bit RGB BMP（实际内容为灰度三通道）。
- **定位**：适合做快速单元测试、预处理可视化与高安全阈值（`TAR@FAR=1e-3`）下的细节点 vs 描述子对比（本机已发现该库上 Minutiae `TAR@1e-3` 为 **46.09%**，远超 SIFT 的 **14.63%**）。
- **说明**：样本量小且未公开详细传感器型号与受试者分组信息，**不宜单独作为论文主实验数据集**。

---

### 2.6 THUPALMLAB（Tsinghua 500 ppi Palmprint Database）

- **来源与简介**：由清华大学自动化系智能视觉实验室（周杰、戴季峰、冯建江团队）发布的高分辨率 **500 ppi 掌纹数据库**，是高分掌纹（含摩擦脊线与细节点特征）研究最经典的公开基准之一，与高分指纹/潜指在脊线增强、方向场估计与细节点匹配技术上高度相通。
- **规格与命名**：
  - 图像路径：`THUPALMLAB/image/<subject>_<l|r>_<scan>.bmp`
  - 官方与本地一致：**80 名受试者 × 双手（160 只手掌）× 8 次采集 = 1,280 张**
  - 分辨率：**`2040×2040`**，8-bit 灰度 BMP（`'L'`），标称 **500 ppi**（文件头未写入 DPI 标签，Adapter 已补填 `500`）。
- **注意事项**：单图尺寸达 `2040×2040`（约 4.16 MP），做深度训练或全图 Gabor/细节点提取时建议先做 ROI 裁剪或分块/降采样缓存。
- **引用**：
  - Dai, J., & Zhou, J. (2011). *Multifeature-based high-resolution palmprint recognition*. IEEE TPAMI, 33(5), 945–957.
  - （脊线匹配进阶参考）Feng, J., Dai, J., & Zhou, J. (2012). *Robust and efficient ridge-based palmprint matching*. IEEE TPAMI, 34(8), 1618–1632.
  ```bibtex
  @article{dai2011multifeature,
    title={Multifeature-Based High-Resolution Palmprint Recognition},
    author={Dai, Jifeng and Zhou, Jie},
    journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
    volume={33},
    number={5},
    pages={945--957},
    year={2011},
    doi={10.1109/TPAMI.2010.137}
  }
  ```

---

### 2.7 BMPD（Birjand University Mobile Palmprint Database）

- **来源与简介**：伊朗比尔詹德大学（University of Birjand）于 2019 年发布的非接触式**移动端掌纹数据库**，模拟真实手机拍摄下的光照变化、距离变化、背景干扰与手部姿态旋转。
- **官方采集协议**：
  - 受试者：**41 名女性受试者**，采集左右双手掌。
  - **两会话跨时间采集（间隔 2 周）**：
    - **Session 1（文件名前缀 `F`）**：手掌置于黑色背景前，距镜头约 20 cm，手部姿态变化较小。
    - **Session 2（文件名前缀 `S`）**：采集间歇受试者反复张合手掌，引入更大的手部旋转、形变与类内差异。
- **本地实测核对**：
  - 官方文献记为约 1,640 张；本地实际包含 **41 人 / 81 只手掌 / 1,612 张 JPG**（其中 `F`: **810 张**，`S`: **802 张**，少数图像缺失），多数原图为 `3264×2448` RGB JPG。
  - **命名规则提醒**：`<subject>_<F|S>_<L|R>_<scan>.JPG` 中的 `F`/`S` 是 **First/Second session（跨会话标签）**，切勿误解析为性别。
- **引用**：
  - Izadpanahkakhk, M., Razavi, S. M., Taghipour-Gorjikolaie, M., Zahiri, S. H., & Uncini, A. (2019). *Novel mobile palmprint databases for biometric authentication*. International Journal of Grid and Utility Computing, 10(5), 465–474.
  ```bibtex
  @article{izadpanahkakhk2019novel,
    title={Novel mobile palmprint databases for biometric authentication},
    author={Izadpanahkakhk, M and Razavi, SM and Taghipour-Gorjikolaie, M and Zahiri, SH and Uncini, A},
    journal={International Journal of Grid and Utility Computing},
    volume={10},
    number={5},
    pages={465--474},
    year={2019}
  }
  ```

---

## 3. 规划中尚未下载的数据集（Adapter 已预留 Stub）

| 数据集 | 预留 Adapter | 简介与状态 |
|---|---|---|
| **MINEX Validation Dataset** | `minex` | NIST 主导的 **Minutiae Interoperability Exchange**（细节点跨厂商互操作评测，如 MINEX III），以 **500 ppi / 8-bit / WSQ 压缩** 指纹及 INCITS 378 / ISO/IEC 19794-2 细节点模板为核心标准，服务于美国 PIV 认证。 |
| **CASIA-PalmprintV1** | `casia_palm_v1` | 中科院自动化所（CBSR）发布的经典掌纹库，含 **312 名受试者、5,502 张** `640×480` 850nm 近红外图像（官网：`http://biometrics.idealtest.org/`，需注册申请）。 |

---

## 4. 潜在指纹（Latent Fingerprint）研究推荐基准

由于上述本地库均不含真实潜指，进入**潜指识别算法创新阶段**时建议重点关注以下学术界公认基准：

| 数据集 | 规模与特点 | 当前获取状态 | 引用参考 |
|---|---|---|---|
| **NIST SD302（N2N Challenge）** | 衍生自 IARPA Nail-to-Nail 挑战赛，含数千张潜指与参考捺印/滚印指纹（SD302a–i 子集）及潜指细节点标注 | **在架可用**（通过 NIST 标准参考数据渠道发布，详见 NIST TN 2190 / TN 2367） | Fiumara et al., *NIST Special Database 302: Supplemental Release of Latent Annotations*, NIST TN 2190 / 2367 |
| **IIIT-Delhi MOLF** | 100 名受试者共 **19,200 张**指纹，含多款光学传感器图像及粉末提取潜指、并发潜指 | **学术申请制**（需机构负责人签署许可协议发送至 `databases@iab-rubric.org`） | Sankaran, A., Vatsa, M., & Singh, R. (2015). *Multisensor Optical and Latent Fingerprint Database*. IEEE Access. |
| **NIST SD27** | 经典 258 例真实犯罪现场潜指 + 配对捺印 + 专家细节点标注 | **已撤回 / 停止官方分发**（NIST 官方因合规文件原因已下架，仅用于了解历史文献指标对比） | Indovina et al. (2000), *NIST SP 500-246* |

---

## 5. 本地基准成绩速查与下一步建议

| 协议 | 类型 | 配对数 | SIFT+Gabor EER ↓ | SIFT TAR@1e-3 | Minutiae CN EER ↓ | Minutiae TAR@1e-3 |
|---|---|---:|---:|---:|---:|---:|
| `SOCOFing` (test) | 合成篡改（同采样） | 4,500 | 0.18% | 99.38% | 10.36% | 74.36% |
| `fingerprint_bitmaps` | 平面多按压 | 1,176 | **10.20%** | 14.63% | 17.35% | **46.09%** |
| `uareu` | 真实 500 dpi 同传感器 | 2,400 | **12.42%** | 18.08% | 27.58% | **25.83%** |
| `crossmatch` | 真实 500 dpi 同传感器 | 2,400 | **17.33%** | 11.67% | 27.58% | 6.25% |
| `fvc_all` (`DB1_B`–`DB4_B`) | 湿干/形变/合成 | 2,240 | 38.12% | 5.36% | 39.46% | 0.18% |
| `cross_sensor_cm_uu` | **CrossMatch ↔ UareU 跨传感器** | 2,400 | 46.12% | 0.17% | 45.46% | 0.42% |

> [!TIP]
> **后续实验优先级**：
> 1. 先实现 **DPI / 脊线周期归一化预处理**，修复 `cross_sensor_cm_uu` 与 `DB1_B` 因固定 `256×256` 缩放带来的尺度失真；
> 2. 结合 `THUPALMLAB` 与 `CrossMatch/UareU/FVC` 的 500 dpi 真实脊线数据，搭建并评测 **FingerNet 风格学习型方向场 + 增强 + 细节点提取器**；
> 3. 在 `SOCOFing` 与 `archive` 数据上补充 **ArcFace 深度度量学习基线** 与 **三路分数融合**；同步申请 `NIST SD302` 或 `IIIT-Delhi MOLF` 作为潜指核心创新验证集。

---

## 6. 文件命名规则与各字段取值速查（基于本地实测）

| 数据集 | 文件名模板 | 示例 | 各字段含义与本地实测取值 |
|---|---|---|---|
| **SOCOFing** | Real: `ID__G_Hand_Finger_finger.BMP`<br>Altered: `ID__G_Hand_Finger_finger_Alt.BMP` | `100__M_Left_index_finger.BMP`<br>`100__M_Left_index_finger_CR.BMP` | - `ID`: 受试者编号 `1`–`600`（不补零；注意后接**双下划线 `__`**）<br>- `G`: 性别 `M`（男）/ `F`（女）<br>- `Hand`: `Left` / `Right`<br>- `Finger`: `thumb` / `index` / `middle` / `ring` / `little`<br>- `Alt`: 篡改类型 `CR` / `Obl` / `Zcut`<br>- 篡改难度 `Easy`/`Medium`/`Hard` 由**上级文件夹**区分，文件名相同 |
| **CrossMatch_Sample_DB** | `xxx_yyy_zzz.tif` | `012_3_1.tif` | 官方 `readme.txt` 定义：<br>- `xxx`: 3 位受试者 ID（9 人：`012, 013, 017, 022, 027, 045, 047, 057, 076`）<br>- `yyy`: 手指编号 `3`–`8`（未公布与具体指位的映射）<br>- `zzz`: 采集序号 `1`–`8` |
| **UareU_sample_DB** | `xxx_yyy_zzz.tif` | `012_10_1.tif` | 官方 `readme.txt` 定义：<br>- `xxx`: 3 位受试者 ID（7 人：`012, 013, 017, 022, 027, 057, 076`，全部与 CrossMatch 重合）<br>- `yyy`: 手指编号 `1`–`10`（未公布具体指位映射）<br>- `zzz`: 采集序号 `1`–`8` |
| **FVC2004 Set B**<br>(`DB1_B`–`DB4_B`) | `XXX_Y.tif` | `101_1.tif` | - `XXX`: 手指编号 `101`–`110`（FVC 约定 Set B 从 `101` 起，Set A 为 `1`–`100`）<br>- `Y`: 同一手指的采集序号 `1`–`8` |
| **fingerprint_bitmaps** | `X_Y.bmp` | `10_1.bmp` | - `X`: 手指编号 `1`–`21`（不补零）<br>- `Y`: 同一手指的采集序号 `1`–`8` |
| **THUPALMLAB** | `N_h_k.bmp` | `10_l_1.bmp` | - `N`: 受试者 ID（**不连续**，范围 `1`–`160`，实有 80 人，左右手共享同批 ID）<br>- `h`: 手别 `l`（左手）/ `r`（右手）<br>- `k`: 采集序号 `1`–`8` |
| **BMPD** | `XXX/XXX_Y_Z_NN.JPG` | `001/001_F_L_30.JPG` | - `XXX`: 3 位受试者 ID `001`–`041`（共 41 人）<br>- `Y`: 采集会话 `F`（First 第 1 次）/ `S`（Second 第 2 次，间隔 2 周）<br>- `Z`: 手别 `L`（左手）/ `R`（右手）<br>- `NN`: 图片编号，按 `会话×手别` 固定分段：`F_R`=`0`–`9`（410），`S_R`=`10`–`19`（402，仅 `021` 少 8 张），`S_L`=`20`–`29`（400，缺 1 只左手），`F_L`=`30`–`39`（400，缺 1 只左手） |
