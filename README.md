# PawPledge — PetFinder.my · AI Fur Good 参赛 MVP

**结论**：PawPledge 已作为 PetFinder.my · AI Fur Good 参赛作品**正式提交**（在线 demo、2:47 演示视频、公开 Kaggle Notebook、公开 GitHub 仓库与 Kaggle Writeup 均已上线/提交；详见 `SUBMISSION.md`）。PawPledge 是一个可在线访问的端到端 MVP（Cloudflare 免费托管 + 浏览器端 ONNX 推理 + 4 个模型 + 可执行 Kaggle Notebook + 规则/成本/Writeup/视频脚本），方向是用 AI 把“看宠物”的瞬间转成给收容所/救助人的小额募捐。

- **在线 demo**：https://pawpledge.jiamu970214.workers.dev
- **GitHub**：https://github.com/Jeromelll/pawpledge-ai-fur-good
- **演示视频（2:47，YouTube）**：https://youtu.be/aOGHEeF9Maw
- **Kaggle Notebook**：https://www.kaggle.com/code/jeromeleto/pawpledge-data-science-modeling
- **Kaggle Writeup（已提交）**：https://www.kaggle.com/competitions/petfinder-ai-fur-good/writeups/pawpledge-ai-micro-fundraising-for-petfinder-my
- **提交记录与核验**：`SUBMISSION.md`

当前在线 demo 可跑通“宠物建档 → 照片本地评分（ONNX Runtime Web）→ Guess & Give → 智能定额 → 模拟支付 → 赞助配捐 → 风控”全链路；所有支付均为模拟，赞助商为虚构 mock 品牌，演示宠物档案为合成，公开演示照片为 Wikimedia Commons 的 CC 许可/公有领域图片（见 `PHOTO_CREDITS.md`）。

---

## 1. 交付清单与运行方式

| 产物 | 路径 | 状态 |
|---|---|---|
| 在线 demo（免费 Cloudflare Worker + KV + 静态资产） | `https://pawpledge.jiamu970214.workers.dev`（源码 `cloudflare/`） | ✅ 已上线，浏览器端 ONNX 评分已实测 |
| 本地可运行 MVP（Python API + 前端） | `app/` | ✅ 已跑通，9 个 API 测试通过 |
| 训练脚本（4 个模型） | `ml/train_all.py` | ✅ 已跑通，产物在 `app/model_store/` |
| 公开 Kaggle Notebook（自包含、可端到端执行） | `notebook/pawpledge_ml_notebook.ipynb` | ✅ 已本地执行通过（25 个 cell，无报错） |
| Notebook 生成脚本 | `notebook/build_notebook.py` | ✅ |
| 规则与提交要求摘录 | `RULES_AND_RUBRIC.md` | ✅ 已核对（含 2026-12-20 报名状态） |
| 评分 rubric 对应得分点 | 本文件第 4 节 | ✅ |
| 本地实验记录 | `EXPERIMENTS.md` | ✅ |
| 1,500 词 Writeup（已提交 Kaggle） | `WRITEUP_DRAFT.md` | ✅ 已正式提交（1,247 词），链接已补全 |
| 提交记录与链接汇总 | `SUBMISSION.md` | ✅ |
| 在线演示视频（2:47） | https://youtu.be/aOGHEEf9Maw | ✅ 已上传 YouTube Public |
| ≤3 分钟演示视频脚本 | `VIDEO_SCRIPT.md` | ✅ 脚本 |
| 测试 | `tests/test_api.py` | ✅ 9/9 通过（约 6 秒） |

### 启动（本地 Python 版）

```bash
cd app
python3 server.py          # 默认 http://127.0.0.1:8000
```

### 部署（Cloudflare 免费版）

```bash
cd cloudflare
wrangler deploy            # 需要已登录 wrangler；绑定 KV namespace STATE
```

公开 demo 把照片评分放到浏览器端（ONNX Runtime Web 跑冻结 EfficientNet-B0，照片不上传服务器），其余小模型与账本在 Worker/KV 中；没有付费 API、没有 LLM 调用。

首次启动会自动用 6 个合成宠物档案 + 3 个 mock 赞助配捐池初始化 SQLite（`app/data/pawpledge.sqlite3`）。演示照片来自官方 PetFinder.my Pawpularity 旧赛训练集，仅按主办方澄清用于比赛演示；所有宠物姓名/故事/医疗信息为合成。页面明确标注“模拟支付、mock 赞助商”。

### 其他命令

```bash
# 跑 API 测试（临时数据库，不污染演示数据）
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PAWPLEDGE_QUIET=1 python3 -m unittest tests.test_api -v

# 重新训练全部模型（约 25 秒；若缺少 embeddings 会先抽 EfficientNet-B0 特征）
python3 ml/train_all.py

# 重新生成并执行 Notebook
python3 notebook/build_notebook.py
```

依赖见 `requirements.txt`。运行时只用到 Python 标准库 `http.server` + `sqlite3`，以及本机已装的 `numpy/pandas/scikit-learn/Pillow/torch/torchvision/joblib`；**不调用任何付费 API**。

---

## 2. 方案：PawPledge 做什么

**一句话**：让救助人 1 分钟上线宠物募捐页，让捐赠者用 10 秒“猜它要等多久”进入故事，再由模型给出最可能成交的捐款金额，并用本地商家配捐把第一笔钱翻倍。

### 2.1 四段核心闭环

1. **Shelter Studio（救助人）**：填写宠物信息、上传照片、勾选 12 个照片构图标签 → 视觉模型给出 1–100 的 **Charm 分**和相对 9,912 张旧赛照片的百分位；**Adoption 模型**给出 **长留风险（等待 >30 天概率）**、最可能等待档位和期望等待天数；**Photo Coach** 给出可执行改进建议；模板生成故事（零 LLM 成本）。一键发布。
2. **Guess & Give（捐赠者）**：在宠物页猜“它大概要等多久”，揭示模型预测与概率分布；随后按 **donor propensity** 模型为当前访客（渠道、是否回访、是否有配捐、宠物 Charm 与紧急度）推荐 RM 10/25/50/100 中期望筹款最高的档位。
3. **Sponsor match（本地商家）**：mock 赞助商购买配捐池，捐赠者每给 RM 25，配捐池再补 RM 25，直到池子或目标用完；赞助商看板展示配捐进度与筹款结果。演示里品牌全部是虚构 mock 名称。
4. **钱怎么走（生产设计）**：捐赠者 → 支付网关（演示为模拟结账；生产接 Stripe Malaysia 卡/FPX）→ 平台账本（gift 0% 平台费，支付手续费 2.9% + RM1 透传并明示）→ 平台每周打款给已核验的收容所/救助人。赞助商另付配捐池（100% 进入配捐）+ 可选 featured placement（如池子 10%）。救助人可选 **Rescue Pro RM29/月**（纯数字：自定义页、捐赠者导出、批量 Photo Coach）。演示中支付、打款、赞助、订阅均为模拟。

### 2.2 四个模型各自在做什么（不是摆设）

| 模型 | 产品用途 | 数据 | 方法 | 验证结果（本地可复现） |
|---|---|---|---|---|
| 照片吸引力 Charm | 排序、Photo Coach、捐赠页展示 | **官方** Pawpularity 9,912 张照片 | 冻结 ImageNet EfficientNet-B0 特征 + Ridge（5 折选 alpha=8000） | RMSE 18.33（均值基线 20.59）；R² 0.208；Spearman 0.404；**仅 12 个构图 flag 的 Ridge R²≈0** |
| 领养速度 / 长留风险 | 紧急度标签、期望等待天数、展示概率条 | **官方** Adoption Prediction 14,993 条档案 | HistGradientBoosting（11 个类别 + 15 个数值特征） | 准确率 0.413（多数类 0.280）；macro-F1 0.325；QWK 0.350；长留 AUC 0.708；90+ 天类召回 0.662，当日类召回 0.027 |
| 捐赠倾向 / 智能定额 | 页面与结账推荐金额 | **合成** 80,000 条曝光日志（参数公开） | LogisticRegression | AUC 0.751；Brier 0.0125；智能定额期望 RM 372.7/千次曝光，固定 RM25 为 RM 352.5（+5.7%）；按吸引力分位选 RM25/50 |
| 机器人 / 滥用风险 | 模拟支付前 allow / review / block | **合成** 40,000 条会话日志（含 3% 标签噪声） | LogisticRegression + 硬规则 | AUC 0.899；Brier 0.051；阈值 0.60 时 FPR 0.77%、召回 61.9%；另配蜜罐、限额、限速、幂等 |

**诚实边界**（写进模型卡和 Writeup 草稿）：
- Pawpularity 本身噪声大且带主观性，R²≈0.21 只适合做相对排序，不能当“宠物价值判决”。
- Adoption 模型基于 2019 年数据，当日领养类几乎识别不了；结论是关联性的，不是因果。
- 捐赠倾向和风控模型是**合成日志**验证，证明管线与产品联动成立，不代表真实捐赠提升或真实黑产拦截率；上线后用真实日志重训。
- 演示里支付、打款、赞助、订阅均为模拟/mock；演示宠物档案为合成，照片仅按主办方说明用于比赛演示；**没有抓取 PetFinder.my 线上站点**。

### 2.3 安全与反滥用

- 内存限速：默认 240 次/分钟、结账 20 次/分钟、评分 60 次/分钟（触发返回 429）。
- 捐赠硬规则：RM 5 起、单笔 ≤ RM 500、同 IP hash 10 分钟内 >8 笔拦截、蜜罐字段填了直接拦截、bot UA 加高频拦截。
- 模型分数 ≥0.60 走二次确认（演示为确认按钮，生产可接 3-D Secure/OTP），≥0.85 拦截；每次判断写入审计日志。
- 幂等键防重复；活动达到目标后不可继续捐；输入长度/数值范围校验；前端全部转义输出。
- 本地只存 SQLite 与本地模型文件；没有 API key、没有真实卡号输入框。

---

## 3. 成本：每 1,000 活跃用户 vs 预期筹款

**结论**：每 1,000 活跃用户/月成本约 **US$6.25**（≈RM 28），对应预期筹款约 **RM 1,211**（≈US$269），成本约占筹款 **2.3%**，每 US$ 成本对应约 **43×** 筹款。

假设（应用内 Trust & Cost 页可调）：
- 1,000 活跃用户/月，人均看 2.5 张宠物卡 → 2,500 次曝光；
- 每次曝光期望收入采用 donor 模型智能定额结果 **RM 372.7/千次曝光** → 捐赠 RM 932；赞助配捐按 30% 计 → RM 280；
- 成本：US$5/月小 VPS + US$1/月域名摊销 = US$6；CPU 推理预算 US$0.25/月；**LLM US$0**（文案模板化，无逐请求 LLM）；
- 支付手续费 2.9% + RM1 属透传，单列不计入托管成本（约 RM 52/月）；
- 汇率假设 US$1 = RM4.50。

敏感性：

| 情形 | 人均看卡 | 配捐比例 | 预期筹款/月 | 成本/月 | 成本占筹款 |
|---|---:|---:|---:|---:|---:|
| 保守 | 1.0 | 15% | RM 429 | US$6.25 | 6.6% |
| 基准 | 2.5 | 30% | RM 1,211 | US$6.25 | 2.3% |
| 乐观 | 4.0 | 50% | RM 2,236 | US$6.25 | 1.3% |

说明：这组“预期筹款”来自合成捐赠日志的模型期望，只能作为规划假设，不是收入预测；上线后应以真实曝光/转化/客单价替换。

---

## 4. 评分 Rubric 对应得分点

| 维度（权重） | 评委看什么 | 我们的对应证据 | 当前状态 |
|---|---|---|---|
| **Data Science & Modeling（30%）** | ML 解决真实产品问题；Notebook 端到端；合理基线、扎实验证、诚实误差分析 | 4 个模型分别驱动 Charm/紧急度/智能定额/风控；Notebook 含 5 折 CV、多数类/均值/flag-only 基线、混淆矩阵、分桶残差、长留概率校准；明确报告合成数据与局限 | ✅ 代码/Notebook 完成；可再训练更强视觉 backbone 提高 RMSE |
| **Impact & Viability（30%）** | 能实际筹到钱；谁付钱、钱怎么到救助人；防刷 | Guess & Give + 智能定额 + 配捐池 + 模拟结账/账本/回执 + 三类付费方（捐赠者/赞助商/Rescue Pro）+ 硬规则与风险模型 + 审计日志 | ✅ MVP 闭环；公网 demo 与真实支付沙箱待接 |
| **Functionality & UX（20%）** | 新输入稳定可用、体验直观、和 Notebook 模型一致、边界处理 | 本地 Web 全流程：上传照片实时评分、Photo Coach、猜时游戏、模拟支付（含验证步骤/拦截提示/幂等）、发布活动、队列、赞助池、模型卡、成本计算器；移动端适配；9 个 API 测试 | ✅ 本地跑通；待公网部署供评委点测 |
| **Operating Cost & Margin（10%）** | 比筹款便宜；优先经典模型/缓存/端侧 | 20 MB 视觉 backbone + 3 个 scikit-learn 模型，CPU 推理，SQLite，模板文案，无逐请求 LLM；应用内可调成本计算器与三档敏感性 | ✅ 有数字、有公式、有可调计算器 |
| **Writeup & Demo Video（10%）** | 讲清问题/方法/成本/验证/局限；≤3 分钟直白演示 | `WRITEUP_DRAFT.md`（≤1,500 词）+ `VIDEO_SCRIPT.md`（≤180 秒分镜）；Notebook 已执行带输出 | 🟡 草稿已完成；视频未录、Writeup 未提交 |

### 分类奖对应方向（加分项，非主赛道）
- **Budget Deployment Award**：成本页 + 合成日志/经典模型 + 无 LLM 方案，直接对应“便宜可落地”。
- **Community Engagement Award**：Guess & Give 把“猜领养等待时间”变成可分享的 10 秒互动，配捐进度条与分享链接。
- **Premium Feature Award**：Rescue Pro RM29/月纯数字订阅（自定义页、捐赠者导出、批量 Photo Coach）；演示中只做展示与文案，未接真实订阅计费。

---

## 5. 工作区文件

```
petfinder/
  README.md                 # 本文件
  RULES_AND_RUBRIC.md       # 规则/时间线/提交要求/主办方澄清/报名状态
  EXPERIMENTS.md            # 本地实验记录（含失败与修正）
  WRITEUP_DRAFT.md          # Kaggle Writeup 草稿（≤1,500 词）
  VIDEO_SCRIPT.md           # ≤3 分钟演示脚本
  requirements.txt
  run.sh
  ml/train_all.py           # 4 个模型训练 + 指标 + 产物
  ml/export_web.py          # 导出浏览器/Worker 用模型（ONNX + JSON）与种子状态
  cloudflare/               # 在线 demo：Worker + KV + 静态资产 + ONNX 模型
  notebook/
    build_notebook.py       # 生成并执行自包含 Notebook
    pawpledge_ml_notebook.ipynb  # 已执行，25 cells
  app/
    server.py               # 标准库 HTTP + API + 静态文件
    engine.py               # 模型加载/推理/Photo Coach/ask/风控/成本
    service.py              # 活动/捐赠/赞助池/看板业务逻辑
    db.py / seed.py / features.py
    model_store/            # 模型与指标（含 20MB EffNet-B0 权重）
    static/                 # 前端（index.html / app.js / styles.css / photos）
    data/                   # 运行时 SQLite 与上传（gitignore）
  data/raw/                 # 下载的两份官方旧赛数据（gitignore）
  tests/test_api.py
```

---

## 6. 下一步（提交前剩余动作）

1. **在线 demo**：✅ 已部署 `https://pawpledge.jiamu970214.workers.dev`（Cloudflare 免费 Worker + KV + 静态资产，浏览器端 ONNX 推理）。需保持在线到评审结束（约 2027-04-30）；本地 `server.py` 仍可离线复现。
2. **演示视频**：✅ 已上传 YouTube `https://youtu.be/aOGHEeF9Maw`（2:47，Public，英文口播 + 线上 demo 截图）。
3. **公开 Kaggle Notebook**：✅ 已发布 `https://www.kaggle.com/code/jeromeleto/pawpledge-data-science-modeling`（公开，状态 COMPLETE，T4 GPU 端到端复现全部指标）。
4. **Kaggle Writeup**：✅ 已正式提交 `https://www.kaggle.com/competitions/petfinder-ai-fur-good/writeups/pawpledge-ai-micro-fundraising-for-petfinder-my`（7/7 checklist，附 Notebook 文件、视频、截图、demo/GitHub/Notebook 链接；截止前可修改重交）。
5. **公开 GitHub 仓库**：✅ 已建并推送 `https://github.com/Jeromelll/pawpledge-ai-fur-good`（MIT 代码；公开仓库不含大赛原始数据行与 starter 照片，演示照片为 Wikimedia Commons CC 许可）。
6. **可选增强**（不影响当前可用性）：
   - 视觉模型换更大 backbone 或轻量微调，把 Pawpularity RMSE 从 18.3 往下压；
   - 接 Stripe test mode 做真实沙箱 Checkout（当前为内置模拟收银台，规则允许）；
   - 上线后收集真实曝光/捐赠日志重训 donor 与 bot 模型；
   - 加 PWA/分享卡片图，提升传播转化；
   - 为分类奖单独写一段“为什么适合该奖”的说明。

---

## 7. 合规自查

- ✅ 未抓取、未请求 PetFinder.my 线上站点或生产接口；只下载了两份官方旧赛 Kaggle 数据集（在 `jiamu970214@gmail.com` 账号下接受了两个旧赛规则后下载，用于非商业比赛研究，符合 Rules B.4/B.6）。
- ✅ 不付费：没有开通任何付费 API、云服务或数据订阅；在线 demo 用 Cloudflare Workers 免费层，模型与推理全本地/浏览器端。
- ✅ 演示页面明确标注模拟支付、mock 赞助商、合成/演示数据来源与模型局限。
- ✅ 没有任何凭据写入文档或代码；`.gitignore` 排除原始数据与运行时数据库。
- ✅ 公开 GitHub 仓库已含 MIT LICENSE；文档按 CC BY 4.0 说明；公开仓库不含原始 starter 数据行/照片（模型权重可开源，主办方已澄清）。
