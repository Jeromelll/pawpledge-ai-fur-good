# 本地实验记录（PawPledge / AI Fur Good）

记录日期：**2026-12-20**。所有实验在本机 macOS（Apple Silicon，MPS 可用，CPU Python 3.9.6）完成，**零付费 API**。数据只用官方两份旧赛 starter 数据集；未访问 PetFinder.my 线上站点。

---

## 1. 数据与账号动作

- 通过 Kaggle CLI 确认新赛已报名（账号 `jiamu970214@gmail.com`，`userHasEntered: true`，2026-12-20 时 121 队）。
- 为下载旧赛 starter 数据，在同一账号下通过 ego-browser 接受 **Pawpularity Contest** 与 **Adoption Prediction** 两个旧赛的 Late Submission 规则（未提交旧赛）。
- 下载并落盘到 `data/raw/`：
  - `pawpularity_train.csv`：9,912 行 × 14 列（12 个 0/1 构图 flag + `Pawpularity` 1–100）。均值 38.04，标准差 20.59，中位数 33，范围 1–100。
  - Pawpularity 训练图片 9,912 张（约 1.0 GB）。
  - `adoption_train.csv`：14,993 行 × 24 列。`AdoptionSpeed` 分布：0=410、1=3,090、2=4,037、3=3,259、4=4,197；5,595 个不同 `RescuerID`；描述缺失 13 行。
  - `BreedLabels.csv / ColorLabels.csv / StateLabels.csv`（用于把模型 ID 映射成人读名称）。
- 只保留 6 张 Pawpularity 训练图片用于演示页面（`app/static/photos/`），按主办方讨论区说明仅限比赛演示；演示宠物档案全部为合成。

---

## 2. 照片吸引力模型（Pawpularity 回归）

目标：预测 1–100 `Pawpularity`。5 折 CV，随机种子 42。评估 RMSE / MAE / R² / Spearman。

### 2.1 失败与关键发现：12 个构图 flag 几乎无预测力

| 模型（5 折 CV） | RMSE | MAE | R² | Spearman |
|---|---:|---:|---:|---:|
| 预测训练均值基线 | 20.591 | 15.416 | 0.000 | 0.000 |
| Ridge（仅 12 个 flag，alpha=10） | 20.595 | 15.424 | −0.000 | 0.020 |
| HistGBoost（仅 12 个 flag，300 轮） | 20.639 | 15.454 | −0.005 | 0.033 |

**结论**：flag 与目标最大单变量相关仅 0.024，直接放弃 flag-only 模型；这也解释了为什么原始 Pawpularity 比赛需要图像特征。此结果写进 Notebook 作为诚实基线。

### 2.2 图像特征方案对比（冻结 ImageNet 特征 + Ridge）

| 模型（5 折 CV） | RMSE | MAE | R² | Spearman | 备注 |
|---|---:|---:|---:|---:|---|
| MobileNetV3-Small 特征（576d）+ Ridge alpha=1000 | 18.914 | 14.064 | 0.156 | 0.352 | 最快，20 MB 以下 |
| ResNet18 特征（512d）+ Ridge alpha=4000 | 18.663 | 13.868 | 0.178 | 0.368 | 单独不如 EffNet |
| EfficientNet-B0 特征（1280d）+ Ridge alpha=300 | 19.258 | 14.458 | 0.125 | 0.354 | 欠正则 |
| EfficientNet-B0 + Ridge alpha=1000 | 18.795 | 14.009 | 0.167 | 0.375 | |
| EfficientNet-B0 + Ridge alpha=2000 | 18.554 | 13.766 | 0.188 | 0.388 | |
| EfficientNet-B0 + Ridge alpha=4000 | 18.392 | 13.599 | 0.202 | 0.399 | |
| **EfficientNet-B0 + Ridge alpha=8000** | **18.328** | **13.527** | **0.208** | **0.404** | **最终采用** |
| EfficientNet-B0 + Ridge alpha=16000 | 18.361 | 13.544 | 0.205 | 0.404 | |
| HistGradientBoosting on PCA-128 | 18.396 | 13.554 | 0.202 | 0.382 | 非线性未超过线性 |
| EffNet + MobileNet 拼接 Ridge alpha=8000 | 18.224 | 13.431 | 0.217 | 0.415 | 增益 0.10 RMSE，但推理成本翻倍，未采用 |
| EffNet + ResNet18 拼接 Ridge alpha=8000 | 18.192 | 13.424 | 0.219 | 0.418 | 同上，未采用 |

补充尝试：MobileNetV3-Small 在 80/20 划分上微调 4 个 epoch（RandomResizedCrop + 水平翻转，AdamW lr 2e-4，余弦退火，MPS 约 60 秒/epoch）：验证 RMSE 从 20.23 → 19.33（epoch 4），R² 0.154，不如冻结 EfficientNet-B0 + Ridge，且增加训练与部署复杂度，**放弃微调**。

**最终选择**：冻结 EfficientNet-B0（ImageNet 权重）+ Ridge alpha=8000。模型产物 `pawpularity_ridge.joblib`（36 KB）+ `effnetb0_state.pt`（约 20 MB）。应用用 ±RMSE（±18.3 分）展示误差带，并明确说明 R²≈0.21 只支持相对排序。

**Photo Coach 依据**（描述性，非因果）：
- 12 个 flag 与 Pawpularity 的均值差：Face +6.3、Near +6.5、Group +11.6、Eyes +3.9、Occlusion −2.3、Accessory −4.4 等（仅作描述，且部分 flag 样本极少，如 Action 仅 99 张）。
- 图像质量统计（亮度/对比度/锐度/主体对比度）与目标相关性很弱（|r|<0.04）；用于提示“过暗/模糊/主体不突出”这类质量建议，不宣称涨分。

---

## 3. 领养速度模型（Adoption Prediction 分类）

目标：`AdoptionSpeed` 0–4。5 折分层 CV。特征 26 个：11 个类别特征（Type/Breed1/Gender/Color1/MaturitySize/FurLength/Vaccinated/Dewormed/Sterilized/Health/State）+ 15 个数值/文本统计（Age、Fee、PhotoAmt、VideoAmt、Quantity、描述长度/词数/感叹号/大写比例/正负词计数/无描述等）。**剔除 `RescuerID`、`PetID`、`Name` 避免泄漏/过拟合**。

| 模型（5 折 CV） | Accuracy | Macro-F1 | QWK | Log loss | 长留 AUC（speed≥3） |
|---|---:|---:|---:|---:|---:|
| 多数类基线 | 0.2799 | — | — | — | 0.5 |
| LogisticRegression（OneHot + 标准化，C=0.5） | 0.3834 | 0.2897 | 0.3135 | 1.3679 | 0.6818 |
| **HistGradientBoosting（Ordinal 编码，250 轮）** | **0.4127** | **0.3252** | **0.3504** | **1.3308** | **0.7082** |

最终 HGB 逐类召回：`[0.0268, 0.3269, 0.4102, 0.2249, 0.6617]`（Same day / 1–7 天 / 8–30 天 / 31–90 天 / 90+ 天）。最可靠的是区分 90+ 天长留（召回 0.662）；当日领养几乎识别不了，已在模型卡和 Notebook 中明说。

---

## 4. 捐赠倾向 / 智能定额模型（合成日志）

**生成器**（seed=11，N=80,000，公开写在 Notebook 与 `ml/train_all.py`）：
- 特征：`appeal ~ Beta(2,2)`、`urgency ~ Beta(2,2)`、`returning ~ Bern(0.22)`、`match ~ Bern(0.30)`、`channel ∈ {social 0.55, direct 0.30, email 0.15}`、`ask ∈ {10, 25, 50, 100}`（概率 0.15/0.55/0.15/0.15）。
- 真实 logit = −4.75 + 1.4(appeal−0.5) + 1.0(urgency−0.5) + 0.65·returning + 0.75·match + 渠道效应 + 金额效应（10:+0.12 / 25:0 / 50:−1.0 / 100:−2.9）+ 1.1(appeal−0.5)(ask/25−1)。
- 平均转化率 1.28%；按金额实际转化：RM10 1.86%、RM25 1.62%、RM50 0.66%、RM100 0.11%。

**验证（75/25 留出）**：AUC 0.7513，Brier 0.01249，log loss 0.0633，平均预测 0.0128 vs 实际 0.0128（校准良好）。

**策略对比**（留出集，模拟完成率 0.92）：
- 固定 RM25：期望 **RM 352.5 / 千次曝光**；固定 RM50 359.6；RM10 188.3；RM100 90.7。
- **智能定额（在 4 档中按 p×ask×0.92 取最大）**：期望 **RM 372.7 / 千次曝光**，比固定 RM25 **+5.7%**。
- 选档分布：RM25 56.3%、RM50 43.7%；按吸引力分位均值：Q1 25.0、Q2 25.0、Q3 43.7、Q4 50.0。

**过程修正**：第一次对比时把“固定 RM25”错误地用了原始混合金额日志的预测概率乘以 25（把 log 里已经包含的金额效应算重），得到虚高的 +41.8% / +78.4% uplift；后来改为对每条曝光**统一重算** RM25 特征再比较，得到真实的 +5.7%。以修正后的数字为准。

---

## 5. 机器人 / 滥用风险模型（合成会话）

**生成器**（seed=2026，N=40,000，bot 占 12%，每类 3% 标签噪声，特征加测量噪声）：9 个特征 `log_req, log_don, log_age, honeypot, ua_bot, log_dwell, entropy, fail_rate, log_amt`。最初版本类间分离过强（AUC≈1.0），不真实；增加分布重叠、测量噪声和标签噪声后得到更可信的结果。

**验证（75/25 留出）**：AUC 0.8990，Brier 0.0509，log loss 0.2032。

| 阈值 | Precision | Recall | FPR |
|---:|---:|---:|---:|
| 0.40 | 0.857 | 0.703 | 1.97% |
| 0.50 | 0.904 | 0.663 | 1.18% |
| **0.60（review）** | 0.931 | 0.619 | **0.77%** |
| 0.70 | 0.952 | 0.555 | 0.47% |
| 0.80 | 0.969 | 0.473 | 0.26% |

**产品阈值**：review ≥ 0.60、block ≥ 0.85；另加确定性硬规则（蜜罐、限速、单笔 ≤RM500、10 分钟 >8 笔、bot UA+高频）。应用内 6 个场景模拟结果：正常捐赠 0.019 allow；快速人类 0.535 allow；脚本 bot 1.000 block；蜜罐 0.184 block（硬规则）；共享 IP 多笔 0.529 allow；RM800 超额 0.258 block（硬规则）。

---

## 6. 应用联调与测试

- **训练总耗时**：`ml/train_all.py` 约 25 秒（复用已抽好的 EffNet-B0 特征；首次抽 9,912 张图在 MPS 上约 108 秒）。
- **Notebook**：25 个 cell，本地 `nbclient` 执行通过（首次 58 秒，二次 34 秒；无 error 输出）；在 Kaggle 上无本地缓存时会现场抽特征。
- **API 测试**：`python3 -m unittest tests.test_api -v` → **9/9 通过，约 5.7 秒**（覆盖 meta、种子活动排序、带照片评分、无照片/坏照片、创建活动→猜时→智能定额→模拟捐赠→幂等重放→余额、校验与蜜罐/超额拦截、赞助池、成本估算、风控场景、看板、事件、静态文件、限速 429）。
- **浏览器端到端（ego-browser）**：首页、宠物页 Guess & Give 揭示、模拟结账与回执、Studio 加载示例→实时评分→预览、Trust & Cost 模型卡与成本计算器均正常；Opera/ego 浏览器自带翻译扩展会叠加中文译文，不属于应用内容。
- **修复的 bug 记录**：
  1. `Engine.encode_image` 在 `_get_vision()` 之前读 `self._torch` 导致 `NoneType`；调整初始化顺序修复。
  2. SQLite 列名 `returning` 是关键字，建表语法错误；改为 `is_returning`。
  3. 前端 Ops 页 `m.bot.generator.n_simulated` / `note` 字段缺失导致整页报错；补齐 `/api/meta` 字段。
  4. Photo Coach 的 numpy 锐度尺度写错（`lap.var()/1000` 在 0–1 灰度上恒为 0，导致清晰照片被提示“模糊”）；改为按 cv2 尺度的近似系数 `lap.var() * 150000`，并重新校准主体对比阈值。
  5. 打开回执弹窗后切换路由弹窗不关闭；在 `hashchange` 时调用 `closeModal()`。
  6. sklearn 在 macOS Accelerate 上偶发 `encountered in matmul` RuntimeWarning（数值结果正常）；在引擎入口过滤该警告，避免污染日志。

---

## 7. 成本与单位经济性计算

基准：1,000 活跃用户/月 × 2.5 张宠物卡 = 2,500 次曝光；智能定额期望 RM 372.7/千次曝光 → 捐赠 RM 932；赞助配捐 30% → RM 280；合计 **RM 1,211/月（≈US$269）**。

成本：US$6.00 托管（$5 VPS + $1 域名摊销）+ US$0.25 CPU 推理预算 + US$0 LLM = **US$6.25/月**（≈RM 28.1）→ 成本占筹款 **2.32%**，每 US$ 成本对应 **43×** 筹款。

三档敏感性（应用内可调）：保守（1.0 卡/人、15% 配捐）成本占 6.56%；基准 2.32%；乐观（4.0 卡/人、50% 配捐）1.26%。支付手续费（2.9% + RM1，约 RM52/月）为透传，另列不计入托管成本。

---

## 8. 当前结论与未决

- ✅ 方向与 MVP 闭环成立：Charm/等待风险/智能定额/风控四个模型都接进产品，本地可跑新输入，Notebook 与测试可复现。
- ⚠️ 尚未公网部署、未录视频、未提交 Writeup/GitHub。下一步见 `README.md` 第 6 节。
- ⚠️ 视觉模型 R²≈0.21 仍有提升空间（更大 backbone / 轻微调 / 多图集成），但当前已足以支撑相对排序与 Photo Coach，且推理成本低；是否继续投入取决于截止前优先级。
- ⚠️ 合成日志模型的数字只能用于验证管线与单位经济性假设，不能当作真实提升或真实拦截率写进对外材料时夸大。
