# Brian CARLA · 风险自适应驾驶策略

**Risk-adaptive VAE–PPO for CARLA Town07** · [复现实验](docs/REPRODUCE.md) · [方法与项目导览](docs/METHODS.md) · [逐回合数据](runs) · [模型与录像](https://github.com/hadunpurageruwini513-afk/Brian-CARLA-RL-Autonomous-Driving/releases/tag/v1.0.0) · [MIT](LICENSE.md)

在 Town07 的第 270 个路标附近，先模仿仿真专家、再做 PPO 微调的策略连续 10 次出界。这个项目从两个位置研究同一个问题：**在训练时调整策略对专家的依赖，和在行驶时直接纠正动作，对过弯和车道保持各有什么影响？**

![Town07 闭环中心线、WP 270 弯道和 WP 300–475 直道，以及五组策略的平均偏移和路线进度](docs/town07.svg)

左图按 [路线坐标](a0_modern/reproduction/routes/route-cycles.json) 绘制，橙色为 WP 230–300，绿色为 WP 300–475。右图展示历史记录的分组均值。两列分别比较车道居中和路线进度，刻度独立。

## 本项目的三项设计

| 设计 | 实现方式 | 如何验证 |
|---|---|---|
| **A-v2 · 风险自适应 KL 约束** | 前看 10 个路标，结合道路航向变化、车身航向误差和横向偏移，逐步调整 PPO 相对冻结 BC 策略的 KL 惩罚。默认权重随风险从 0.5 增至 1.5。 | [风险计算](a0_modern/train_a0_modern.py) · [损失函数](a0_modern/networks/on_policy/ppo/agent.py) · [单元测试](a0_modern/test_innovations_contracts.py) |
| **B · 执行端双流仲裁** | 将策略动作与几何跟踪控制器的建议按风险混合。可选护栏在偏移超过 2.2 m 时替换原始转向并限制原始油门。复用已有策略，无需为 B 单独训练。 | [控制逻辑](a0_modern/simulation/environment.py) · [评估开关](a0_modern/evaluate_a0_modern.py) |
| **A+B · 训练与控制分开验证** | 分别在 G2 和 A-v2 的同一份策略权重上切换执行端仲裁，用检查点哈希区分策略变化和控制器变化。 | [A-v2](runs/eval_a_adaptive_kl_seed0_v2/eval_results.json) · [联合组](runs/eval_branch_ab_joint/eval_results.json) |

另有一条独立的 [分段课程训练线](a0_modern/reproduction/manual_balance_from_ep180_v1.json)。每轮 20 个直道回合中，8 个分给曾反复出界的 WP 300–475 区域。弯道阶段包含 15 个区段，最后从 WP 0 开始全程训练。各阶段由操作者在 PPO 更新边界切换。课程段通过率和下表的全路线进度分开统计。

## 评估结果

历史记录包含 8 组、每组 10 回合，评估种子为 1000–1009。每回合从起点出发，最多 7,500 步。路线进度按最终路标索引除以三圈目标索引 3,448 计算。每行名称链接到对应的原始 JSON。

| 实验组 | 平均 WP | 平均进度 ↑ | 平均偏移 m ↓ | 平均奖励 | 终止情况 |
|---|---:|---:|---:|---:|---|
| [G1 · 纯 PPO](runs/eval_g1_ppo_seed0_432747/eval_results.json) | **496.8** | **14.41%** | 1.3500 | 3081.82 | 9 出界，1 停滞 |
| [G2 · BC → PPO](runs/eval_g2_bc_to_ppo_seed0_432747_v1/eval_results.json) | 270.0 | 7.83% | 0.8922 | 2011.46 | 10 出界 |
| [A-v1 · 早期版本](runs/eval_a_adaptive_kl_seed0_432747_v1/eval_results.json) | 270.0 | 7.83% | 0.7642 | 2029.06 | 10 出界 |
| [A-v2 · 自适应 KL](runs/eval_a_adaptive_kl_seed0_v2/eval_results.json) | 268.1 | 7.78% | 0.2586 | 1983.68 | 10 出界 |
| [G2 + B](runs/eval_branch_b_g2/eval_results.json) | 346.4 | 10.05% | 0.2695 | 6797.40 | 10 超时 |
| [G2 + 仲裁，关闭钳位](runs/eval_branch_b_g2_no_clamp/eval_results.json) | 347.9 | 10.09% | 0.2682 | 6804.04 | 10 超时 |
| [G2 + 仅打开钳位标志](runs/eval_branch_b_g2_clamp_only/eval_results.json) | 270.0 | 7.83% | 0.8156 | 5560.83 | 10 出界 |
| [A-v2 + B](runs/eval_branch_ab_joint/eval_results.json) | 337.8 | 9.80% | **0.1464** | 6505.12 | 10 超时 |

**观察与局限**　A-v2 + B 的记录偏移最低。G1 的路线进度最高。给 G2 加入双流仲裁后，10 回合都通过了 WP 270，随后达到步数上限。80 回合均未完成三圈。

- 各组平均控制频率相差较大，约为 11.59–82.10 Hz。相同步数对应的运行时间不同，奖励还会随步数累积。当前数据无法单独归因于某个模块。
- 双流关闭时，当前代码也会跳过钳位。启用完整 B 的记录中钳位触发数为零，独立作用仍待验证。
- 数据来自单一训练种子和仿真专家。尚无跨训练种子的优势证据、真人风格量化或外部 SC 对比。详见 [实验复核](docs/history/CARLA_TOWN07_ACADEMIC_AUDIT_REPORT_ZH.md)。

## 用一条命令复核结果

克隆后，在项目根目录运行。只依赖 Python 标准库，无需 GPU 或 CARLA。

```bash
python tools/audit_town07.py
```

脚本逐回合重算表中均值，检查路线哈希、种子、终止分布、检查点配对及记录里的钳位次数。[运行指南](docs/REPRODUCE.md) 另含资产校验、离线测试、示范采集、BC、PPO 训练与闭环评估命令。

**资产范围**　[Release v1.0.0](https://github.com/hadunpurageruwini513-afk/Brian-CARLA-RL-Autonomous-Driving/releases/tag/v1.0.0) 含本地保存的编码器、早期 PPO 检查点、VAE 图像和历史演示。上表对应四个 SHA-256 的原始策略权重、专家轨迹和分段课程恢复点未在本地找到。可以复核统计或重新训练，尚不能直接重放这 80 个回合。演示录像只对应各自的历史运行。

## 来源与许可

基于 Idrees Razak 的 [Autonomous Driving in CARLA using Deep Reinforcement Learning](https://github.com/idreesshaikh/Autonomous-Driving-in-Carla-using-Deep-Reinforcement-Learning)。原项目提供 VAE、PPO、DDQN 和 CARLA 接口，保留 [原项目说明](UPSTREAM_README.md) 和 [MIT 许可](LICENSE.md)。本项目在 [a0_modern](a0_modern) 中实现上述实验设计及其验证工具。这里的贡献指相对上游新增的工作，学术首创性仍需独立文献审查。本项目只用于仿真研究。
