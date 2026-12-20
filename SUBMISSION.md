# PawPledge — 提交记录与链接（PetFinder.my · AI Fur Good）

最后核对：**2026-12-20**（CST / UTC）。账号：Kaggle / GitHub / Cloudflare / YouTube 均为 `jiamu970214@gmail.com` 对应账号（Kaggle 用户名 `jeromeleto`，GitHub `Jeromelll`）。

| 项目 | 链接 / 位置 | 状态 |
|---|---|---|
| 在线 demo | https://pawpledge.jiamu970214.workers.dev | ✅ 已上线（Cloudflare Workers 免费层 + KV + 静态资产；浏览器端 ONNX Runtime Web 评分） |
| 演示视频（2:47，≤3 分钟） | https://youtu.be/aOGHEeF9Maw | ✅ 已上传 YouTube，Public；英文口播 + 线上 demo 截图 |
| 公开 GitHub 仓库 | https://github.com/Jeromelll/pawpledge-ai-fur-good | ✅ Public，MIT LICENSE；含代码/模型/Notebook/Cloudflare demo；不含原始 starter 数据行或照片 |
| 公开 Kaggle Notebook | https://www.kaggle.com/code/jeromeleto/pawpledge-data-science-modeling | ✅ Public，状态 **COMPLETE**（Kaggle GPU T4 x2；端到端运行并复现全部指标） |
| Kaggle Writeup | https://www.kaggle.com/competitions/petfinder-ai-fur-good/writeups/pawpledge-ai-micro-fundraising-for-petfinder-my | ✅ **已正式提交（Submitted!）**，Main Track；截止 2027-03-01 07:59 GMT+8（= 2027-02-28 23:59 UTC）前可撤回修改重交 |
| 附件 | Writeup 的 Project Files 已附 `pawpledge_ml_notebook.ipynb`；Media Gallery 含 YouTube 视频与产品截图；Card/Thumbnail 已设；Project Links 含 demo、GitHub、Kaggle Notebook | ✅ 7/7 checklist 完成 |

## 关键数字（已在线与 Notebook 复现）

- 照片吸引力：EfficientNet-B0（冻结 ImageNet）+ Ridge，5 折 CV **RMSE 18.33**（均值基线 20.59），MAE 13.53，R² 0.208，Spearman 0.404；仅 12 个 flag 的 R²≈0。
- 领养速度：HistGradientBoosting，准确率 **0.413**（多数类 0.280），macro-F1 0.325，QWK 0.350，长留 AUC 0.708；逐类召回 0.03 / 0.33 / 0.41 / 0.22 / 0.66。
- 捐赠倾向（合成日志 80,000）：AUC 0.751，Brier 0.0125，校准 0.0128 vs 0.0128；智能定额期望 RM 372.7/千次曝光 vs 固定 RM25 的 RM 352.5（+5.7%）。
- 风控（合成会话 40,000）：AUC 0.899，Brier 0.051；阈值 0.60 时 FPR 0.77%、召回 61.9%。
- 成本：每 1,000 活跃用户/月 US$6.25（≈RM 28.1），对应预期筹款 RM 1,211（≈US$269），成本占比 **2.32%**，43× 筹款/成本。

## 合规与模拟声明

- 支付、打款、赞助商、Rescue Pro 订阅均为模拟 / mock；页面明确标注。
- 演示宠物档案为合成；公开演示照片为 Wikimedia Commons CC0 / CC BY / CC BY-SA 图片（`PHOTO_CREDITS.md`），不再分发官方 starter 照片。
- 模型使用官方 PetFinder.my Pawpularity（9,912）与 Adoption Prediction（14,993）starter 数据训练；未抓取 PetFinder.my 线上站点或生产接口。
- 公开仓库代码 MIT；文档按 CC BY 4.0；Kaggle Writeup 已按规则以 CC BY 4.0 发布。

## 核验方式

```bash
curl https://pawpledge.jiamu970214.workers.dev/api/health
curl https://www.youtube.com/oembed?url=https://youtu.be/aOGHEeF9Maw&format=json
kaggle kernels status jeromeleto/pawpledge-data-science-modeling   # KernelWorkerStatus.COMPLETE
```
