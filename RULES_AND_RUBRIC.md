# 规则、Rubric 与报名状态核对（PetFinder.my · AI Fur Good）

核对日期：**2026-12-20**（CST）。来源：Kaggle 竞赛页面 `Description / Timeline / Rules / Evaluation / Data` 与 Discussion topics，通过 Kaggle CLI pages API 与官方讨论 API 读取；账号设置页与比赛列表通过 Kaggle CLI / ego-browser 核对。

---

## 1. 报名与账号状态

| 项 | 核对结果 |
|---|---|
| 比赛 | PetFinder.my - AI Fur Good（`https://www.kaggle.com/competitions/petfinder-ai-fur-good`） |
| 报名状态 | **已报名**（`kaggle competitions list --search petfinder` 显示 `userHasEntered: true`） |
| 登录账号 | Kaggle 设置页显示邮箱 **`jiamu970214@gmail.com`**（与主人指定的比赛统一 Google 账号一致，未使用公司邮箱；无新建/重复账号） |
| 参赛队数（2026-12-20） | **121 队**（任务背景里写的“约 21 队”已过时，以本次查询为准） |
| 当前排名 | `userRank: 0`（尚未提交 Writeup，属于正常状态） |
| 本次额外操作 | 为下载官方两份旧赛 starter 数据，在同一账号（jiamu970214@gmail.com）下通过网页接受了 **PetFinder.my - Pawpularity Contest** 与 **PetFinder.my Adoption Prediction** 两个旧赛的 Late Submission 规则；未提交旧赛、未改账号信息 |

> 提醒：旧赛规则接受属于账号级操作，已记录在此，便于团队知情。

---

## 2. 时间线（UTC）

- **2026-12-15**：Start Date
- **2027-02-28 23:59 UTC**：Final Submission Deadline —— Writeup、所附 Notebook、线上 demo 链接都必须提交并在线
- **2027-04-30**：预计公布获奖（视提交数量可能调整；demo 需要持续在线到评审结束）

---

## 3. 奖金与赛道

总池 **US$50,000**：

- **Main Track（US$35,000）**：第一名 $20,000 / 第二名 $10,000 / 第三名 $5,000
- **Category Awards（3 × $5,000）**：Budget Deployment Award / Community Engagement Award / Premium Feature Award（规则未逐项给出评分细则；每个队只提交 1 篇 Writeup，是否同时参与三类奖由评委按内容判断）

---

## 4. 提交要求（必须全部满足才进入评审）

1. **Kaggle Writeup**：最多 **1,500 词**；每队只能提交 **1 篇**；截止前可取消提交、编辑再提交；**未提交的草稿不评审**。
2. **Media Gallery**：封面图、产品截图、**≤3 分钟 YouTube 演示视频**。
3. **Public Kaggle Notebook**：附在 `Project Files` 下，**可端到端运行**，包含系统背后的数据分析或模型。纯网站/App 没有数据科学或 ML 不合格。
4. **Public Project Link**：可访问的线上数字募捐系统（网站、移动 App 或可集成的组件/插件/服务），评审期间保持在线；如需保护付费 API，可做限流、硬性花费上限、demo 配额或 judge-only 访问。代码不在 Notebook 里时，还需提供公开 GitHub 仓库。
5. **Writeup 必须讲清**：
   - 谁付钱、钱如何到达 PetFinder.my / 收容所 / 个人救助人；
   - 哪些支付或赞助钩子是模拟的；
   - 如何在 Notebook 中验证模型；
   - 每 **1,000 活跃用户**的月度托管 + 推理成本估算，以及相对预期筹款的比较。
6. **Demo 凭据**：不要把 API key、密码等写进 Writeup 或公开 Notebook（截止后都会公开）。若 demo 需 judge-only 登录，把凭据放在单独私有 Notebook 并分享给评委 `andykoh`、`martynaplomecka`，正文附私有 Notebook 链接，不要作为附件（附件会公开）。

---

## 5. 关键限制

- **禁止抓取 PetFinder.my 线上站点**：不得 scrape、crawl 或向 live PetFinder.my 网站/App/生产接口发送自动请求，不得把线上挂牌数据复制进系统，违规取消资格。允许：两份官方历史 Kaggle 旧赛数据集、公开外部数据、有文档说明的合成交易日志/合成会员档案。
- **纯数字募捐**：不得涉及实物商品、仓储或物流配送。
- **团队**：最多 5 人；允许赛前合并（Team Merger Deadline 前，由队长操作）；合并前各自提交会被取消。
- **提交次数**：每队 1 次提交（一个 Writeup）。
- **外部数据/工具**：允许公开且对所有参赛者平等可得、或满足“合理性标准”（成本不超过奖金量级）的数据/模型/工具；禁止把比赛数据私有分享给外队。
- **数据使用**：仅限非商业的比赛参与、论坛与学术研究；不得向未参赛方传播原始比赛数据；获胜方案代码需以 OSI 许可（如 MIT/Apache 2.0）开源、文档 CC BY 4.0；输入数据/预训练模型若许可不兼容，可不授予开源许可。
- **支付**：不需要真实支付处理；可用 sandbox / 模拟支付让评委测试结账。主办方在讨论区确认：**Stripe test mode + mock sponsor dashboard 可以**，只要明确标注哪些是模拟的。
- **演示照片与模型权重**（讨论区主办方答复）：
  - 官方 starter 数据照片**仅在比赛演示/评审范围内**使用可以（不可商业再分发）；公开 UI 换成 CC 许可照片（如 Oxford-IIIT Pets）同时用 starter 数据训练也完全可以。
  - **训练好的模型权重可以开源**（无原始行/图片）；获奖代码/提交按 CC BY 4.0 开放。
  - 可用**虚构赞助商品牌**，不要用未授权的真实品牌 logo。
  - 匿名交互日志（少量朋友试玩）+ 有文档的合成 bot 生成器可以；bot/滥用过滤可作为数据科学部分。
  - 确认截止 2027-02-28 23:59 UTC，demo 保持在线到评审结束是好的。

---

## 6. 评分 Rubric（100 分）

每个维度 0–4 分，再按权重折算（分数 ÷ 4 × 权重）。例如 Data Science & Modeling 得 3 分 → 22.5 / 30。

| 维度 | 权重 | 评委看什么 |
|---|---:|---|
| **Data Science & Modeling** | 30% | 数据科学/ML 解决产品真实部分而非外挂；Notebook 有合理基线、扎实验证、诚实误差分析；方法合适（经典 ML、统计、CV、推荐、LLM 均可） |
| **Impact & Viability** | 30% | 能实际筹到有意义的资金；从用户行为到资金链路可行；用户/宠物主/赞助商有真实付费理由；有防 bot/滥用的实际保障 |
| **Functionality & User Experience** | 20% | 新输入上稳定可用；体验直观；与 Notebook 的模型/分析衔接干净；边界情况不崩 |
| **Operating Cost & Margin** | 10% | 收容所/救助人负担得起；每 1,000 用户托管+推理成本 vs 预期筹款；便宜经典模型、缓存输出、端侧推理得分更高；昂贵 API 链得分低 |
| **Writeup & Demo Video** | 10% | 清楚解释问题、方法、成本、验证结果与局限；≤3 分钟直白演示；花哨剪辑不加分 |

**0–4 分档标准**：

- 4（Excellent）：强定量验证、新输入上可靠可用的系统、现实的成本数字
- 3（Good）：扎实代码与验证、可用单位经济性、仅小缺口
- 2（Average）：能跑，但验证薄（未测启发式/未基准化 prompt）或收入与成本假设有明显漏洞
- 1（Poor）：分析外挂、demo 不稳、筹款算术不现实
- 0（Fail）：缺必需证据、demo 坏了或无真正分析工作

**评审流程**：先看 demo 视频筛出 Top 100 做技术检查，再按五维打分。

**评委**：Andy Koh（PetFinder.my 创始人兼 CEO）、Martyna Plomecka（Google DeepMind 研究科学家）、Kelvin Cheah（SPCA Selangor 总经理）、TP Lim（Jane Goodall's Roots & Shoots Malaysia 创始人兼主席）、Benjamin Minixhofer（PetFinder.my AI Task Force）。

**Eligibility 四条硬门槛**：

1. 可测试新输入的线上募捐系统（付费 API 可 judge-only + 视频）；
2. 附端到端可运行的公开 Kaggle Notebook，含背后数据科学/模型；
3. 纯数字募捐 + 绝不抓/查 PetFinder.my 线上站点；
4. 截止前提交 Writeup（≤1,500 词），含 ≤3 分钟演示视频与每 1,000 用户成本 vs 预期筹款估算。

---

## 7. 对本项目的合规结论

- 数据：只用了官方 Pawpularity（9,912 张照片）与 Adoption Prediction（14,993 条档案）starter 数据；没有抓 PetFinder.my 线上站点；外部/合成数据仅在本地合成日志与 mock 赞助商，且已标注。
- 演示：本地 Web 系统可跑通新输入（新照片、新表单、新活动、模拟捐赠）；所有支付为模拟，赞助商为虚构品牌，演示宠物档案为合成，页面有明确说明。
- 待补：公网在线 demo、≤3 分钟 YouTube 视频、公开 Kaggle Notebook、公开 GitHub 仓库与许可、Kaggle Writeup 正式提交（每队仅 1 篇）。
