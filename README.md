# Brian CARLA · Town07 风险自适应驾驶策略

[方法与代码](docs/METHODS.md) · [实验与校验指南](docs/REPRODUCE.md) · [数据更正记录](docs/history/CARLA_TOWN07_ACADEMIC_AUDIT_REPORT_ZH.md) · [原始记录](reproduction_artifacts) · [模型与演示](https://github.com/hadunpurageruwini513-afk/Brian-CARLA-RL-Autonomous-Driving/releases/tag/v1.1.0) · [MIT](LICENSE.md)

在 CARLA Town07 上，我们研究两个问题。训练时，PPO 应该在什么场景下更依赖仿真专家？执行时，能否用几何跟踪控制器纠正偏离车道的动作？本仓库提供实现、对照实验入口和可核对的历史记录。

> **2026-12-19 数据更正**　旧版对照表已撤下。当前保留两组早期 PPO 评估，共 20 回合，均以出界结束。A、B 及联合方案仍需按统一协议补测。请勿引用旧版排名或用演示录像代替评估。

![Town07 闭环路线和课程配置。蓝色为直道区间，橙色为弯道区间，绿色为起点。](图表/Town07_课程路标地图全景标注图.png)

[固定路线](a0_modern/reproduction/routes/route-cycles.json) · [课程区间](a0_modern/reproduction/curve_straight_curriculum_v1.json) · [交互地图](图表/Town07_课程路标交互式地图.html)（下载后用浏览器打开）

## 上游实现与本项目工作

Idrees Razak 的 [原项目](https://github.com/idreesshaikh/Autonomous-Driving-in-Carla-using-Deep-Reinforcement-Learning) 提供 CARLA 接口、VAE、PPO 和 DDQN。根目录保留相关代码、[原项目说明](UPSTREAM_README.md) 和 [MIT 许可](LICENSE.md)。本项目在 [a0_modern](a0_modern) 中迁移至 CARLA 0.9.16，并加入下列研究设计。

| 本项目新增工作 | 实现和验证入口 |
|---|---|
| **A · 风险自适应 KL 约束** | [训练器](a0_modern/train_a0_modern.py) 根据前视转角、航向误差和横向偏移估计风险。[PPO 更新](a0_modern/networks/on_policy/ppo/agent.py) 随风险增大而提高相对冻结 BC 策略的 KL 权重。 |
| **B · 执行端双流仲裁** | [控制器](a0_modern/simulation/environment.py) 混合策略和几何跟踪动作，可在偏移超限时钳位。用[评估开关](a0_modern/evaluate_a0_modern.py) 切换 B，无须单独训练。 |
| **A+B · 训练与执行的联合检验** | 分别在普通 BC→PPO 和自适应 KL 权重上切换仲裁，固定权重、起点与评估种子。见[对照方案](docs/REPRODUCE.md)和[实现测试](a0_modern/test_innovations_contracts.py)。 |
| **分段课程** | 按直道、弯道、全程的顺序训练。另有[调整采样次数的方案](a0_modern/reproduction/manual_balance_from_ep180_v1.json)。区间颜色仅指课程安排。 |

这些是相对上游的新增工作。有关学术首创性、风格保留或安全性提升的结论仍需独立证据。示范采集器使用 CARLA BehaviorAgent，不能据此声称学到了真人驾驶风格。

## 可核对的历史评估

每行对应 10 条原始记录，评估种子为 1000–1009。WP 是终点路标索引。三圈平均进度按每回合终点索引除以 3,448 后取平均。两组的整条路线成功次数都是 0。

| 记录 | 评估权重 SHA-256 前缀 | 平均 WP | 三圈平均进度 | 平均奖励 | 平均偏移 m | 终止情况 |
|---|---|---:|---:|---:|---:|---|
| [早期 PPO](reproduction_artifacts/a0_modern_baseline/eval_results.json) | `dcf6f740` | 12.2 | 0.35% | 76.72 | 0.8806 | 10 次出界 |
| [PPO V2](reproduction_artifacts/a0_modern_v2_lap/eval_results.json) | `d299c5f2` | 266.8 | 7.74% | 3119.84 | 0.2921 | 10 次出界 |

V2 从早期 PPO 初始化，两组并非独立训练重复。历史评估文件没有逐回合起点字段和完整仿真帧序。表内只复算已有字段，无法据此证明闭环过程已被独立复现，也不能把这里的 PPO 与已撤下的 G1 混用。

## 离线核对

```bash
python tools/audit_town07.py
```

上述命令仅需 Python 标准库，检查原始记录哈希、训练日志、路线、评估统计和演示关联。下载 [v1.1.0](https://github.com/hadunpurageruwini513-afk/Brian-CARLA-RL-Autonomous-Driving/releases/tag/v1.1.0) 的五个 ZIP 后，可运行 `python tools/audit_town07.py --assets-dir 下载目录` 核验全部压缩包和成员。见[逐文件清单](docs/evidence.json)和[具体核验范围](docs/history/CARLA_TOWN07_ACADEMIC_AUDIT_REPORT_ZH.md)。项目仅用于仿真研究。
