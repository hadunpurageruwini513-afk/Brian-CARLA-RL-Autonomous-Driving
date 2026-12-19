> 历史记录 · 已脱敏。运行状态与方法描述以当时版本为准。评估口径与更正见 [当前说明](../../README.md)。

# CARLA Town07 长程能力方向复盘

## 结论

当前不稳定不是 `checkpoint_frequency`、`action_std` 或 `ppo_epochs` 某一个数值没有调准，而是三个结构问题叠加：

1. VAE 在每个状态上随机采样 latent，造成的策略动作均值抖动大于图像变化本身；
2. 单一前沿课程、稀疏 start0 和按 timestep 全批量更新，使每次 PPO 更新的数据分布剧烈变化；
3. 当前闭环路线不是论文的 750 m 路线，而是原路线后追加 399 个 waypoint，三圈验收距离增加约 52.4%。

因此，继续微调原有三个参数只能改变症状，不能形成稳定的 start0 长程策略。

当前 `ppo_epochs=3` 候选已停止并保留在完整更新边界：`episode=6620`、`update=662`、`timestep=2155482`。没有启动正式评估。

## 证据 1：VAE 随机 latent 是目前最强的根因信号

`VariationalEncoder.forward()` 每次都执行：

```python
sigma = torch.exp(self.sigma(x))
z = mu + sigma * Normal(0, 1).sample(mu.shape)
```

`eval()` 不会关闭这一步，因此同一张语义图在训练和评估时都会得到不同状态。策略的确定性 mean action 也并不真正确定。

使用 2.112M 安全检查点、20 张静态测试图、每张重复编码 64 次，固定全部外部特征后得到：

| 指标 | 结果 |
|---|---:|
| encoder sigma mean / median | 0.3989 / 0.4995 |
| 同图两次 latent 的 L2 距离 mean | 6.1656 |
| 同图导致的 actor mean steer std | 0.4137 |
| 同图 actor steer 的 p95-p05 范围 | 1.2846 |
| 不同图使用确定性 mu 时 actor steer std | 0.1702 |

同图编码噪声造成的动作变化约为不同图像确定性变化的 2.4 倍。外层 `action_std=0.15 -> 0.10` 只改变高斯动作噪声，无法消除约 0.414 的状态诱发 steer 抖动。这直接解释了为什么降低 `action_std` 后仍只有偶发长回合。

VAE 的 KL 写法还会把 sigma 推向非零值：

```python
sigma**2 + mu**2 - log(sigma) - 1/2
```

按 sigma 求导时其独立最优点为 `sqrt(1/2)`，所以该模型不是在推理阶段会自然接近确定性编码的结构。论文确实描述了采样 z，因此这不是简单的“偏离论文”；但对长程闭环控制，它是必须单独验证和修正的论文设计弱点。

## 证据 2：PPO 每次更新的训练分布在剧烈摆动

当前每 10 个完整 episode 更新一次 PPO，所有 timestep 合成一个 batch，全局标准化 Monte Carlo returns，然后每个 epoch 对整个 batch 更新。没有按 episode、起点或路段平衡权重。

在 episode 6461-6580 的 12 次更新中：

- 7 次更新完全没有 start0；
- 含 start0 的更新中，start0 占 timestep 的比例在 9.6%-72.8% 之间；
- 单个最长 episode 可占一次更新 68.3%-72.8% 的样本；
- 前两个最长 episode 最高占一次更新 81.0%；
- `progress_reward_scale=5` 的估算 shaping reward 占每次更新总 episodic return 的约 65.4%-78.3%。

这意味着相邻更新可能先几乎只优化某个局部 checkpoint，下一次又被一条很长的 start0 轨迹主导。策略表现为“某段突然学会、旧段随后忘掉”正是这种采样权重摆动的预期结果。

`route_start_replay_frequency=30` 不是旧轨迹 replay；它仍是当前策略在线采样，因此保持 on-policy。但每三次更新才保证一个 start0，无法提供稳定的全路线约束。

论文正文写的是从 T 个样本随机抽取 `M <= T` 的 minibatch，而 Appendix A 又把 `T / Batch size M` 写成 10 个 episode 长度之和，存在内部歧义。当前实现采用 `M=T` 的全批量特例；即使它未必违反 Appendix，也确实失去了随机 minibatch 和分层采样的稳定作用。

## 证据 3：当前训练/验收路线比论文路线长 52.4%

对 CARLA 0.9.8 Town07 运行作者原始路线生成逻辑，并与 `route-cycles.json` 逐点比较：

| 项目 | 结果 |
|---|---:|
| 作者原始路线点数 | 751（750 段） |
| 当前路线前 751 点不一致数 | 0 |
| 前 750 段几何长度 | 754.257 m |
| 当前闭环路线 | 1150 点、1149.518 m |
| 追加闭环段 | 399 waypoint、395.261 m |
| 论文长度三次 | 2262.772 m |
| 当前闭环三圈 | 3448.555 m |

作者代码在到达原路线末端后直接结束 episode；该末端离起点 142.728 m，并不是闭环。论文则写 Town07 单圈 750 m、三圈为成功。这说明论文文字和开源代码本身就存在协议冲突。

当前追加的 399 点是合理的“连续闭环压力测试”适配，但不能再把 3448.6 m 连续运行直接称为论文原始基线。它还引入了论文原始训练没有覆盖的额外路段。

## 证据 4：状态仍可能在路口不可辨识

当前状态只有 VAE latent、throttle、归一化速度、上一 steer、带符号横向距离和带符号航向误差。它没有路线进度、路口命令、前视目标或记忆。

论文要求路口直行、没有直路时左转，并在结论中承认 160x80 语义图加外部特征可能不足，建议使用循环网络或更多传感器。当前闭环新增路段使这种感知别名风险更高。

不过，在解决 VAE 随机编码和训练分布失衡前，不应直接上 LSTM 或增加传感器；否则无法判断收益来自哪里。

## 为什么三个近期候选没有解决问题

- `checkpoint_frequency ~= 200`：只延长了局部课程段，无法稳定约束 start0；因此短期局部推进变好，延长后仍遗忘。
- `action_std 0.15 -> 0.10`：只减小外层动作采样，VAE 内层引起的 steer 均值抖动约 0.414，主噪声没有改变。
- `ppo_epochs 7 -> 3`：ratio 已从异常上界收紧到约 0.955-1.085，但 start0 仍为 131、580、400；它证明优化过猛是放大器，不是主因。

## 新方向

### 第一阶段：先做不训练的因果诊断

1. 给 encoder 增加显式 `sample` / `mu` 模式，并把模式写入 checkpoint 和 run manifest，禁止静默切换。
2. 在同一个 2.112M checkpoint 上做配对诊断：路线、seed、动作随机语义完全相同，只比较 VAE sampled-z 与 mu。该测试只用于选方向，不作为正式评估。
3. 把论文原始 750 m 路线和当前 1149 m 闭环路线拆成两个明确协议，输出不能混用。

如果 mu 不能显著降低跨 seed 方差和早期 offroad，停止该方向，再检查路口可辨识性；如果能，则进入第二阶段。

### 第二阶段：重做训练分布，而不是继续调一个频率

每个 PPO update 固定 10 个 on-policy episode，但按起点分层，例如：

- 4 个 start0；
- 3 个当前困难前沿；
- 3 个从已覆盖路段分层抽样。

同时使每个 episode/起点层对 loss 的总权重近似相等，避免长 episode 按 timestep 数量垄断更新。旧动作轨迹不复用，因此仍满足 on-policy。

PPO 部分建议改为：

- GAE + 正确处理 timeout/truncation bootstrap；
- 只标准化 advantage，不对不同长度、不同起点混合后的 value target 每批重新全局缩放；
- 随机 minibatch，并按起点层保持配额；
- 记录 clip fraction、approx KL、explained variance 和各层有效样本权重。

### 第三阶段：降低 reward shaping 的支配程度

不要直接把 `progress_reward_scale=5` 改成另一个拍脑袋数。先把它调整到估算 shaping 只占总正向回报约 20%-30%，或改为有界的 potential-based progress shaping，再用固定分层数据比较。

### 第四阶段：必要时再扩展状态

只有在确定性 mu 和平衡采样后仍在相同路口稳定失败，才加入一个最小路线信息变量，例如前视路线切向/turn command；若仍存在历史依赖，再考虑 GRU/LSTM。这个顺序能区分“表示噪声”“训练遗忘”和“真正的部分可观测性”。

## 建议的验收层级

1. **论文对齐主指标**：原始 750 m start0，作者随机动作语义，连续 3 个独立 episode 成功；
2. **扩展压力测试**：当前 1149 m 闭环路线，start0 连续三圈；
3. 两者分别报告，不用扩展压力测试失败否定论文基线，也不用论文基线通过冒充闭环三圈通过。

由于改变 VAE 状态语义、路线和 PPO 采样语义后，继续保留旧 optimizer/RNG 并称为 full resume 是不成立的。正确做法是新建隔离实验：旧 checkpoint 仅用于配对诊断或明确标注的 warm start，正式训练需要新的协议标识和独立输出目录。

当前总体状态仍为 `PARTIAL`。
