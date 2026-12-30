"""Regenerate all numeric tables in the report."""
from check import *
import pandas as pd
metrics=pd.read_csv(root/'metrics.csv').set_index(['model','layout'])
cost=pd.read_csv(root/'costs.csv').set_index('model')
complexity=pd.read_csv(root/'complexity.csv').set_index(['model','layout','band'])
search=pd.concat([pd.read_csv(root/f'{x}.csv') for x in ['search','reference']])
summary=pd.read_csv(root/'final.csv')
time=pd.read_csv(root/'time_aligned.csv')
def pm(row,k,d=4):
    return f"{row[k+'_mean']:.{d}f} ± {row[k+'_std']:.{d}f}"
def pair(x,d=4):
    return f'{x.mean():.{d}f} ± {x.std():.{d}f}'
def table(header,rows):
    def line(r):
        return '| '+' | '.join(map(str,r))+' |'
    return '\n'.join([line(header),line(['---']+['---:']*(len(header)-1))]+[line(r) for r in rows])+'\n'
def macro(spec):
    return table(['指标','A · U-Net','B · DiT','C · Multi-scale DiT'],
                 [[title]+[pm(metrics.loc[(m,'macro')],key,n) for m in 'ABC'] for title,key,n in spec])
parts=['''# 浅水场稀疏重构的去噪骨干对比

## 实验范围

比较官方 U-Net、单尺度 DiT 和多尺度 DiT。三组都保留 Voronoi、掩码 FiLM、二维位置编码和官方条件编码器。均使用 EDM 和 20 步 Predictor-Corrector，无额外同化。下文 A、B、C 只指骨干类型。

作者原始数组未取得。沿用依据论文附录 B.2 和文献 50 重生成的 250 条周期浅水轨迹，训练、验证、测试按整条轨迹划分为 180、20、50 条。每条轨迹的 50 帧为 64×64 的 u、v、h。初始水柱中心改变，动力学参数相同。结论限于此平移分布。

每个正式模型从头训练 10,000 步，批量 8，一张 A100 80GB，BF16 混合精度。每个种子固定末步 EMA。三组共享种子 42、43、44，表中 ± 为训练种子的样本标准差。测试覆盖全部 50 条留出轨迹，共 100 帧，每帧 4 个生成样本全部纳入。论文使用 10 万步、批量 128、1000 测试帧和 25 个生成样本。所以下表用于相对比较，不能据此推断论文全预算下的排序。
''']
if (root/'findings.md').exists():
    parts.append((root/'findings.md').read_text())
parts+=['''## 三档随机观测的等权平均

计算物理量误差前先对同一条件的四个生成样本取均值。RMSE、MAE、nRMSE、相对 L2 和 cRMSE 只评估未观测区。nRMSE 先按每个通道的真值范数归一化。拼接相对 L2 易受水深背景值主导。梯度和频谱采用按训练标准差缩放后的完整场。
''',macro([('RMSE','RMSE',6),('MAE','MAE',6),('nRMSE','nRMSE',4),('相对 L2','relative_L2',6),
            ('cRMSE','cRMSE',7),('梯度相对误差','grad_rel',4),('径向频谱误差','spectrum_rel',4),
            ('高频复系数误差','HF_rel',4),('均值场高频能量比，目标 1','HF_power_ratio',4),('单成员平均高频能量比','member_HF_ratio',4),('单成员平均 RMSE','member_RMSE',6),
            ('传感器 RMSE','sensor_RMSE',2)]),
'''传感器处由采样器强制保留实测值，零误差只能验证钳制生效。高频指径向波数 ≥16。径向频谱误差比较壳层能量的平方根，复系数误差另包含相位。能量符合不保证结构出现在正确位置。

## 观测稀疏程度与布局

随机位置按 0.3%、1%、3% 向下取整得到 12、40、122 点。grid40 为固定 5×8 规则阵列，单独测试布局变化，未计入前面的等权平均。
''',table(['布局','模型','RMSE','nRMSE','梯度误差','频谱误差','高频误差'],
[[layout,m]+[pm(metrics.loc[(m,layout)],k,d) for k,d in [('RMSE',6),('nRMSE',4),('grad_rel',4),('spectrum_rel',4),('HF_rel',4)]]
 for layout in p['test_layouts'] for m in 'ABC']),
'![观测密度与三类误差](figures/sparsity.png)',
'![集成均值场径向功率谱，虚线为真值，阴影为高频区](figures/spectrum.png)',
'![40 点下单成员平均功率、四成员均值场功率与真值功率](figures/spectrum_members.png)',
'''## 结构复杂度

将真值高频能量占比按中位数分两组，下表为 nRMSE。这是同一物理过程的不同时段，复杂度与时间相关。分组仅用于描述。
''',table(['传感器','高频占比','A','B','C'],
[[n,{'low':'低','high':'高'}[b]]+[pm(complexity.loc[(m,n,b)],'nRMSE') for m in 'ABC'] for n in p['test_layouts'] for b in ['low','high']]),
'''## 不确定性与校准

每个条件仅有一份真实场，缺少直接测量条件标准差误差所需的重复真值。下表分别报告物理场空间统计量和集成分散程度。四成员最小值到最大值的区间，在与真值连续可交换的假设下，覆盖率参考值为 60%。分散度差为校正有限集成后的标准差与同帧合并通道 RMSE 的绝对差。四个成员给出的校准证据有限。
''',macro([('空间均值绝对偏差','mean_bias_abs',7),('空间标准差绝对偏差','spatial_sd_MAE',6),
            ('集成分散度','ens_spread',6),('分散度差','spread_gap_abs',6),('经验 CRPS','CRPS',6),
            ('区间覆盖率','coverage',4),('覆盖率绝对差','coverage_gap',4)]),
'''## 实测开销与训练曲线

单步前向包括条件编码，统计主要卷积、线性层和注意力乘法，乘加按两次浮点操作估计。单次完整采样调用网络 39 次。时延测量用 40 个随机传感器，批量 1，含条件构造。每个种子预热两次，七次测量取中位数。训练秒排除验证、图捕获和存盘。分配峰值在 CUDA Graph 重放时低估临时内存，另报首次验证前包含缓存和图池的保留峰值。
''',
table(['指标','A','B','C'],[['参数量']+[f"{int(cost.loc[m,'params_mean']):,}" for m in 'ABC']]+
    [[title]+[f"{cost.loc[m,k+'_mean']:.2f}" for m in 'ABC'] for title,k in [('单前向 GFLOPs','GFLOPs'),('单次完整采样 GFLOPs','PC20_GFLOPs')]]+
    [[title]+[pm(cost.loc[m],k,d) for m in 'ABC'] for title,k,d in [('训练 GPU 秒','train_s',2),('单次完整采样 ms','one_ms',1),
        ('单帧四成员并行 ms','four_ms',1),('批量 25 帧四成员折算 ms/帧','throughput_ms',1),('训练分配峰值 GiB','train_GiB',3),
        ('训练保留峰值 GiB','reserved_GiB',3),('单成员推理分配峰值 GiB','infer_GiB',3)]]),
'![推理时间、训练时间、计算量与重构精度](figures/efficiency.png)',
'![验证误差随更新步数和共同训练时间变化](figures/convergence.png)',
'![三个训练种子的损失曲线](figures/loss.png)',
'验证集三档平均 nRMSE 如下。末行用各条曲线共同覆盖的最晚训练时间作线性插值，只作描述。',
table(['进度','A','B','C'],[[step]+[pair(summary[(summary.model.str[0]==m)&(summary.step==step)].nRMSE) for m in 'ABC'] for step in p['final']]+
      [[f'{time.seconds.max():.1f} GPU 秒']+[pair(time[(time.model==m)&(time.seconds==time.seconds.max())].nRMSE) for m in 'ABC']]),
'''## 架构筛选记录

先统计 A 的参数及注入点，再选与 A 参数量最近的三档宽度。所有候选先独立预跑 100 步。正式筛选种子 21，所有候选都经过 500、1500 和 3000 步。下表为各阶段验证 nRMSE、累计训练 GPU 秒和末阶段三档验证采样总秒数。验证集每档 20 帧，每帧两个成员。额外 A 复跑用于衡量基线波动。每类均有 9000 次筛选更新，只有 B、C 各有三种架构可选。全部固定相同优化超参数。
''']
rows=[]
for (name,seed),g in search.groupby(['model','seed']):
    r=g.iloc[-1]
    rows.append([name,seed,r.depths,r.widths,f'{r.params/1e6:.3f}',f'{r.GFLOPs:.2f}']+
                [f'{v:.4f}' for v in g.nRMSE]+[f'{r.train_s:.2f}',f'{r.val_s:.2f}'])
parts+=[table(['配置','种子','分段层数','宽度','参数 M','GFLOPs','500','1500','3000','训练 s','验证 s'],rows),
'''A 按下采样、中部和上采样的残差块计数。B、C 按 Transformer Block 计数。三种骨干都用 11 个 8 头 Cross-Attention，K/V 均来自 256 个 384 维原始条件 Token。A 的查询分辨率为 32²、16²，B 始终为 16²，C 为 16²→8²→4²→8²→16²。B、C 在同深度下完全对齐注入层序号。A 保留官方残差块的时间调制，B、C 用 AdaLN-Zero。宽度、空间分辨率、跳连和输出头存在差异，无法仅归因于某个模块。

选择规则为同类 3000 步最优验证 nRMSE 的相对 1% 以内取验证推理最快者，未用测试结果选择。最终三组分别为 '''+'、'.join(read(root/'locked.json')['models'])+'。',
'![所有候选与固定基线的验证过程](figures/screening.png)',
'''## 同一样本的重构

预先固定轨迹编号 200、帧编号 25、训练种子 42。每行从左至右为稀疏观测、真实场、三组四成员均值、三组绝对误差。各通道分别统一物理场色标和误差色标。''']
for layout in p['test_layouts']:
    parts.append(f'![{layout} 个传感器](figures/fields_{layout}.png)')
parts.append('代码和指标细节见 [复现说明](README.md)。逐种子、逐帧数据和原始成员数组均保存在本实验目录。')
(root/'REPORT.md').write_text('\n\n'.join(parts)+'\n')
