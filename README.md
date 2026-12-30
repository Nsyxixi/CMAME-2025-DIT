# 稀疏观测物理场重构 · 扩散模型骨干网络对比实验

[查看报告](backbone/REPORT.md) · [下载独立 HTML](https://github.com/Nsyxixi/CMAME-2025-DIT/releases/download/backbone-10k-v1/CMAME2025-backbones.html) · [下载 Obsidian 笔记包](https://github.com/Nsyxixi/CMAME-2025-DIT/releases/download/backbone-10k-v1/CMAME2025-Vault.zip) · [全部模型和原始预测](https://github.com/Nsyxixi/CMAME-2025-DIT/releases/tag/backbone-10k-v1)

这是去噪骨干对比的恢复分支 `restore/backbone-10k-v1`。固定标签 `backbone-10k-v1` 对应实验快照 `5f1868d96451e14d8927579c2399c653fe03d744`。旧的条件编码消融不在此版本内。

## 给助手的恢复提示词

> 请从 GitHub 的 Nsyxixi/CMAME-2025-DIT 固定标签 backbone-10k-v1 恢复骨干实验。在新目录读 RESTORE.md，执行 tools/restore.py --scope all --download，校验 9 个正式模型并复算指标。不重训，不覆盖已有数据。

## 在线恢复

Git 中包含源码、配置、数据重建素材、日志、图表和报告。模型及预测文件由恢复脚本从同一标签的 GitHub Release 获取并核对 SHA-256。在新目录执行以下命令。

```bash
git clone --branch backbone-10k-v1 --single-branch https://github.com/Nsyxixi/CMAME-2025-DIT.git CMAME-restore
cd CMAME-restore
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python tools/restore.py --scope current --download
.venv/bin/python tools/verify_models.py
.venv/bin/python tools/check_results.py
```

`current` 下载约 2.51 GiB，可复核最终结果。改用 `all` 下载约 12.53 GiB，包含 45 个中间 EMA 和 9 个筛选 EMA，建议预留 35 GiB。查看报告无需下载模型。仅有 EMA 推理权重，缺少 AdamW 和非 EMA 训练状态，不能精确续训。

如需离线恢复，请按 [RESTORE.md](RESTORE.md) 组织 Git bundle 和 assets 文件夹。固定标签中的离线说明写于发布前，线上附件按 [ASSETS.json](ASSETS.json) 核验。

## 资料索引

- [研究要求](backbone/CMAME2025-brief.md) · [实验报告](backbone/REPORT.md) · [方法与复现](backbone/README.md) · [数据生成说明](DATA.md)
- [候选参数](backbone/architectures.json) · [筛选表](backbone/search.csv) · [选择记录](backbone/locked.json) · [实验协议](backbone/protocol.json)
- [逐种子结果](backbone/metrics_seeds.csv) · [完整精度表](backbone/metrics.csv) · [开销表](backbone/costs.csv)
- [离线 HTML](backbone/CMAME2025-backbones.html) · [Obsidian 笔记包](backbone/CMAME2025-Vault.zip)

## 已完成的阶段

七配置预跑、分阶段筛选、三模型各三个种子的 10,000 步正式训练和四种观测布局评估已经完成。采用再生成的周期浅水场，按整条轨迹 180/20/50 划分。均为 Voronoi + 掩码 FiLM 原条件编码器、EDM、20 步 Predictor-Corrector、4 个成员、100 个测试帧。表中 nRMSE 为三档随机观测的等权平均及三个训练种子的样本标准差。

|标识|骨干|参数量|nRMSE|训练秒|
|---|---|---:|---:|---:|
|A|官方 U-Net|49,931,011|0.5272 ± 0.0140|511.24|
|B_balanced|DiT 17 层，宽 320|50,124,208|0.4863 ± 0.0008|220.05|
|C_wide|多尺度 DiT 2/2/3/2/2 层，宽 256/384/512/384/256|49,006,768|0.5120 ± 0.0018|155.20|

三模型共用训练种子 42、43、44。B 的整体 nRMSE 最低，C 的计算开销最低，A 在 122 点和规则 40 点布局上平均 nRMSE 最低。不同深宽和尺度同时变化，结论仅适用于本次数据与预算。

## 代码来源

`official/` 包含 [DiffusionReconstruct 固定版本](https://github.com/tonyzyl/DiffusionReconstruct/tree/36ae40fe2f72507ac2a9d0625d3ac5752e6cde01) 的运行依赖，保留 [Apache 2.0 许可证](official/LICENSE)。`official/utils/attn_utils.py` 使用等价切片支持 CUDA Graph，并加注变更说明。[补丁](cuda_graph.patch) 仅供追溯，已应用，无需重复执行。上游 YAML 内的数据路径由本项目的 [config.json](config.json) 覆盖。VIVID 求解器的版本和独立下载方式见 [DATA.md](DATA.md)。
