# 恢复到骨干对比实验第 10,000 步的评估阶段

版本 `backbone-10k-v1`，分支 `restore/backbone-10k-v1`。本地备份由 `CMAME-2025-DIT.bundle`、`assets/`、`RESTORE.md` 和 `BACKUP.sha256` 组成。请整目录保存。单独的 bundle 足够查看报告、恢复数据和复建代码，不含大型权重或逐成员预测。

## 可直接给助手的提示词

> 请从 exerciseCMAME2025/recovery-v1 的本地备份恢复 CMAME 骨干实验 backbone-10k-v1。读 RESTORE.md，在新目录恢复全部数据和检查点，校验九个正式模型并复算指标，不重训、不覆盖旧结果。报告差异后等我指示。

只需恢复上下文时可以说“读取 CMAME-2025-DIT 的 RESTORE.md、backbone/REPORT.md 和 backbone/locked.json，总结 10k 阶段，不改文件、不训练”。

## 在新目录恢复

从备份目录运行以下 Linux 命令。若备份已移动，进入新位置再执行。完整恢复额外需要约 14 GiB，建议留足环境和缓存空间。没有 NVIDIA GPU 也可以复核已有模型与已保存结果。

```bash
sha256sum -c BACKUP.sha256
git clone --branch restore/backbone-10k-v1 CMAME-2025-DIT.bundle restored-CMAME
cd restored-CMAME
git rev-parse HEAD
git rev-parse backbone-10k-v1^{commit}
python3 tools/restore.py --scope report
```

上述两个提交号应一致。在原服务器上可直接使用已存在的 Python 3.10 环境。新机器按以下方式准备依赖。先查阅 [依赖版本](requirements.txt)，训练环境为 PyTorch 2.5.1+cu124。

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

从克隆后的项目根目录执行。下列命令将核对每个压缩包及其内容的 SHA-256。已存在的不同内容会触发停止。只使用本地资产，无需 GitHub 凭据。

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv/bin/python tools/restore.py --assets ../assets --scope all
.venv/bin/python tools/verify_models.py
.venv/bin/python tools/check_results.py
git status --short
```

| 恢复范围 | 内容 |
|---|---|
| report | 只校验 Git 快照，查看报告，无需大文件和深度学习环境 |
| data | 用第一条轨迹和中心表还原完整 NPY，校验哈希 |
| test | 36 个原始预测 NPZ，用于复算指标 |
| final | 完整数据与九个最终模型 EMA |
| current | 完整数据、九个最终 EMA、所有原始预测，约 2.51 GiB 的压缩包 |
| all | current 加 45 个中间 EMA 和 9 个筛选 EMA，共 14 个包、约 12.53 GiB |

模型核对使用 CPU、严格键匹配和有限输出检查，不做优化更新。结果复核在临时目录重算并比较十张 CSV，采用数值容差。应有 9 个正式运行、每个 6 个 EMA、9 个筛选 EMA、36 个测试 NPZ、14,400 个生成场。实际训练参数和划分以 backbone/protocol.json、backbone/run.py、backbone/locked.json 为准。不要把父目录中条件编码器消融的 A/B/C 误当作这里的骨干 A/B/C。

## 能恢复到什么状态

保存的是 EMA 推理权重、日志、配置、训练与验证历史、输入数据、逐成员预测和全部汇总表。可复算报告、重新推理、分析或以 EMA 初始化新的实验。没有非 EMA 训练权重、AdamW 动量、优化器步状态和完整随机状态，无法精确无缝续训。若要增加训练预算，应另开目录并明确是重新训练还是从 EMA 开始的新阶段。不要覆盖原结果。完整复跑方法见 backbone/README.md。

如需未来发布，先确认仓库写权限和公开范围，再推送分支与固定标签。只有当同名 GitHub Release 已经具备完全匹配的 14 个资产时，才可在恢复命令中使用可选的 --download 参数。当前本地备份无需此选项。
