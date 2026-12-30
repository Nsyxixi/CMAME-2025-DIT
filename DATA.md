# 数据来源与逐字节恢复

## 数据及适用范围

* 已查阅 [官方仓库](https://github.com/tonyzyl/DiffusionReconstruct/tree/36ae40fe2f72507ac2a9d0625d3ac5752e6cde01)、[模型库](https://huggingface.co/tonyzyl/DiffusionReconstruct/tree/main) 和作者 Colab。仓库中的 [配置文件](official/configs/shallow_water_xattn_config.yaml) 指向集群上的 `uvh_unrolled.npy`，公开示例提供 Darcy 和 Diffusion Reaction。此次没有取得原始 250 条轨迹。没有引入其他浅水数据集。
* [generate.py](generate.py) 直接调用 [Cheng 等人文献 50 的 shallow 类](https://github.com/DL-WG/VIVID/blob/d72b980ad4c13fe538de29e1587ba941457b42bf/shallow_water.py)，求解器按下文固定版本获取。周期边界、中心空间差分、显式 Euler 时间更新，50 mm × 50 mm，64²，静水深 1 mm，圆柱额外高度 0.1 mm，半径 4 mm。源码按平方距离判断半径，所以输入 R=(4×64/50)²。随机抽取 250 个互不重复的网格中心，数据种子 2025。
* 初速在 CMAME 附录 B.2 与正文式 (22)–(23) 有冲突。依据正文、[文献 50 第 4.1 节](https://arxiv.org/pdf/2310.16187) 及其代码，采用 u=v=0，0.1 m/s 为速度单位。系数 g=1、b=0 采用源码 shallow 默认值。采用参考代码的数值时间步 0.0001，网格步长从 50 格的 0.01 按相同区域缩放为 0.0078125。沿用文献 50 的 10,000 次更新，假定每 200 次取一帧，共 50 帧，不取零速初帧。文献 50 提到物理步长 10⁻⁶ s，未给出与该源码默认时间尺度的完整转换。这些选择无法保证与 CMAME 的私有运行参数一致。
* 周期均匀网格上的整数平移与每次 FTCS 更新可交换。先积分一条中心轨迹，再对每条模拟按初始位置周期平移。脚本还对第一个随机中心独立积分 10,000 次，逐帧验证完全相等，并检查水深、总质量和有限值。不同轨迹的差异来自位置，不能由此推断跨水柱高度、半径或物理参数的泛化。

### 恢复已有数据

默认执行 `python tools/restore.py --scope data`。仓库中的第一条轨迹与 250 个中心坐标足以精确恢复该组周期平移，恢复过程会逐字节核对原始 NPY 的 SHA-256。无需下载外部求解器。数据清单的旧 train 字段只描述历史 200/50 划分，骨干实验实际严格采用 backbone/protocol.json 中的 180/20/50。

### 独立重新模拟

如果需要审查求解器，请在独立副本执行以下命令。模拟代码会写入 data 目录。VIVID 的原始文件按固定版本下载，不随本快照重新分发。

```bash
curl -fL https://raw.githubusercontent.com/DL-WG/VIVID/d72b980ad4c13fe538de29e1587ba941457b42bf/shallow_water.py -o shallow_water.py
echo '11bfbab5f16e934a46704e878a77ce2348a53766bf782caebc1e2b1df9910c43  shallow_water.py' | sha256sum -c -
.venv/bin/python generate.py
```
