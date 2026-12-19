> 历史记录 · 已脱敏。运行状态与方法描述以当时版本为准。评估口径与更正见 [当前说明](../../README.md)。

# Town07 A0-modern 训练进度、Reward 与驾驶效果核对表

> 本地归档核对时间：2026-10-06 00:54（北京时间）；实时云端核对时间：**2026-10-06 01:02**。依据原始 `run_manifest.json`、`episode_metrics.json`、`train.log`、`eval_results.json`、`demo.json` 和本次只读 SSH 检查。  
> 用户现指定唯一服务器：`TRAINING_HOST`。该端点本次连接成功；历史端口 PORT 不再使用。实时状态是 01:02 的快照，训练会继续变化。

## 0. 2026-10-06 01:02 实时快照

| 项目 | 现场读数 |
|---|---|
| 主机与任务 | `TRAINING_INSTANCE`；`train_a0_modern.py` PID 34026 正在运行，参数含 `--resume .../a0_modern_formal_seed0/latest.pt`；CARLA 进程也在运行 |
| 正式训练进度 | 日志最新 `episode=752, timestep=310529`；目标 2,200,000 步，约 **14.1%** |
| 最近完整 PPO 更新 | `update=75, episode=750, timestep=310178`；`latest.pt` 修改时间 00:54:56，约 7.3 MB |
| 最近回合 | episode 752、Reward **423.801**、start waypoint 800、路线完成度 **0.2500**、`offroad`；这是课程起点回合，不能代表 start0 完整驾驶效果 |
| 异常与恢复 | 同一日志出现一次 `environment step failed without a transition`，随后训练进程以 `--resume` 运行；日志中 episode 751/752 有重复记录。分析正式曲线时须按 checkpoint 边界和运行段去重，不能直接把重复行计作独立回合。 |
| 数据盘 | `/root/autodl-tmp` 50 GB，总使用 38 GB、可用 13 GB（现场 `df` 取整值） |

## 1. 现在训练到哪里

| 工作项 | 最后可核验进度 | 目前判断 | 证据 |
|---|---:|---|---|
| A0-modern 第 1 阶段 `a0_modern_seed0` | 28,469 步；90 回合；9 次 PPO 更新 | 本地日志有预算完成标记 | [训练日志](reproduction_artifacts/a0_modern_baseline/train.log)、[逐回合指标](reproduction_artifacts/a0_modern_baseline/episode_metrics.json) |
| 第 2 阶段 `a0_modern_v2_lap` | 70,345 步；80 回合；8 次 PPO 更新 | 本地日志有预算完成标记；从第 1 阶段选中策略启动新运行 | [训练日志](reproduction_artifacts/a0_modern_v2_lap/train.log)、[运行清单](reproduction_artifacts/a0_modern_v2_lap/run_manifest.json) |
| 第 3 阶段 `a0_modern_v3_full_lap` | **159,573 步；180 回合；18 次 PPO 更新** | 本地日志末尾为 `PAPER_PROTOCOL_TRAINING_TARGET_REACHED`；设定 150,000 步，在下一个完整更新边界结束 | [训练日志](reproduction_artifacts/a0_modern_final_baseline/train.log)、[逐回合指标](reproduction_artifacts/a0_modern_final_baseline/episode_metrics.json) |
| 后续 2,200,000 步正式运行 `a0_modern_formal_seed0` | **现场最新 310,529 / 2,200,000 步（约 14.1%）；752 回合；75 次已完成更新** | 2026-10-06 01:02 在新端点确认训练进程存活；尚未完成预算；本地尚无该运行的完整归档 | [预注册协议](A0_MODERN_PROTOCOL.md)、[启动脚本](a0_modern/launch_formal_2m2.sh)、现场 SSH 日志与进程 |

第 2、3 阶段的 `initial_policy` 分别指向上一阶段的 `best.pt`，且各自 `resume=null`。表中的步数是**各运行自己的计数**，不能把三个数相加后称为一条连续的预注册训练曲线。第 3 阶段使用单个训练 seed `0`。

## 2. 三阶段训练过程

| 阶段 | 起始策略 / 课程安排 | 训练噪声设置 | 训练 Reward：start0 / 其他起点 | 训练驾驶效果 | 结束情况 |
|---|---|---|---|---|---|
| v1：从随机策略开始 | 全部 90 回合从 waypoint 0 出发；每 10 回合更新一次 | action std `0.20 → 0.15`，切换阈值 10,000 步 | start0 平均 **245.83**（90 回合） | 平均 316.3 步、平均到 waypoint 24.3、最好到 58；终止：超速 54、离路 35、碰撞 1 | 28,469 步，9 次更新 |
| v2：长路线探索 | 加载 v1 `best.pt`；42 个 start0、38 个课程起点回合；每 10 回合更新一次 | `0.15 → 0.10`，切换阈值 25,000 步 | start0 平均 **1,554.10**；其他起点平均 **333.33** | start0 平均 1,364.5 步、平均到 waypoint 130.9，最好到 266；终止：离路 79、碰撞 1 | 70,345 步，8 次更新 |
| v3：继续长路线训练 | 加载 v2 `best.pt`；60 个 start0 回放、120 个课程起点回合；课程主要从 waypoint 250 出发；每 10 回合更新一次 | `0.10 → 0.08`，切换阈值 50,000 步 | start0 平均 **2,915.19**；其他起点平均 **197.67** | start0 平均 2,231.8 步、平均到 waypoint 266.9，最好到 268；180/180 均因离路结束 | 159,573 步，18 次更新 |

这里的 Reward 是训练回合回报。课程起点距第 266–268 号 waypoint 很近，回合通常较短，因此 v3 课程回合平均 Reward 约 198、start0 回合约 2,915；将两类回合混成一个均值（1,103.51）不适合描述 start0 驾驶效果。三阶段之间还修改了起点分布、噪声和训练预算，Reward 的变化不能单独归因于 PPO 更新。

## 3. v3 训练中的 Reward 走势（原始 180 回合分段统计）

| 回合范围 | 该段结束步数 | start0 回合数 | start0 平均 Reward | start0 平均步数 | start0 平均到达 waypoint | 课程回合数 | 课程平均 Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1–30 | 28,315 | 10 | 3,003.2 | 2,368.7 | 266.6 | 20 | 206.3 |
| 31–60 | 55,037 | 10 | 2,916.4 | 2,233.7 | 266.7 | 20 | 199.3 |
| 61–90 | 80,010 | 10 | 2,821.5 | 2,116.0 | 266.8 | 20 | 183.0 |
| 91–120 | 106,267 | 10 | 2,861.2 | 2,200.4 | 267.0 | 20 | 196.3 |
| 121–150 | 132,874 | 10 | 2,928.6 | 2,232.8 | 267.1 | 20 | 198.8 |
| 151–180 | **159,573** | 10 | **2,960.3** | **2,239.3** | **267.0** | 20 | **202.4** |

最后一个训练回合（episode 180）从 start0 出发：**2,238 步、Reward 2,945.73、到 waypoint 267，因 `offroad` 结束**。这些数据显示策略在前约 267 个 waypoint 维持了较长行驶，但 v3 各分段的到达位置基本停在 266–268，不能据此说已学会完整一圈或已经稳定收敛。

## 4. 独立测试与录像：实际跑得怎样

| 证据 | 使用的 checkpoint | Reward / 步数 | 路线进度 | 终止与含义 |
|---|---|---|---|---|
| v1 独立评估，10 回合 | v1 `best.pt` | 平均 Reward **76.72**；平均 **225.2 步** | 平均 waypoint **12.2**；三圈配置完成度约 **0.35%** | 10/10 `offroad`；与训练回合 Reward 不能混为一谈 |
| v2 独立评估，seed 1000–1009 共 10 回合 | v2 `best.pt`，SHA `d299c5f2…866573d` | 平均 Reward **3,119.84**；平均 **2,473.8 步** | 平均 waypoint **266.8**；三圈配置完成度 **7.74%** | 10/10 `offroad`，路线完成 0/10 |
| v3 归档中的 `eval_results.json` | **仍是 v2 `best.pt`**，与上一行 SHA 相同 | 与上一行完全相同 | 与上一行完全相同 | **这不是 v3 权重的独立测试**；不能据此填写 v3 正式评估成绩 |
| v2 演示 GIF（单回合） | v2 `best.pt` | Reward **3,067.42**；**2,435 步** | waypoint 约 **266**；三圈完成度 **7.71%** | `offroad`；保留 300 帧；单回合定性展示 |
| v3 演示 GIF（单回合） | v3 `best.pt`，SHA `fe12b543…72e56af7`；checkpoint 本身是 v3 第 20 回合、17,624 步的较早模型 | Reward **1,984.15**；**883 步** | waypoint **267**；三圈完成度 **7.74%** | `offroad`；保留 300 帧；不能代替 v3 的 10 回合独立评估 |

评估使用的是 actor 均值动作；演示元数据另记载 VAE latent 为 seeded reparameterized sample。路线共 1,150 waypoint，三圈目标索引 3,448。因此 waypoint 267 约等于**第一圈的 23.2%**、三圈目标的 **7.74%**，距离“完整一圈”仍很远。上述数值取自[各归档目录](reproduction_artifacts/)中的原始 JSON；v3 单回合信息见 [v3_demo.json](reproduction_artifacts/a0_modern_final_baseline/v3_demo.json)。

## 5. 目前需要留意的记录冲突

| 冲突 | 原始证据给出的结论 |
|---|---|
| [最终基线报告](reproduction_artifacts/a0_modern_final_baseline/BASELINE_REPORT.md)称“完整巡航”“零脱轨” | v3 逐回合指标为 **180/180 `offroad`**，最远 waypoint **268/1150**；报告中的完整巡航说法不能作为论文结论。 |
| 最终归档写有 v3 的 `eval_results.json` | 文件内的 `checkpoint` 路径和 SHA 均指向 **v2**；现有本地证据缺少 v3 `best.pt` 或 `latest.pt` 的独立 10 回合评估。 |
| [预注册协议](A0_MODERN_PROTOCOL.md)写了 2.2M 步、RTX 4090 D 和正式运行命令 | 现场现已确认正式运行达到 310,529 步；它与 159,573 步的 v3 归档是**不同运行**。本地尚未归档正式运行的完整日志、checkpoint 与评估。 |
| [既有状态简报](TRAINING_STATUS_UPDATE_ZH.md)称“安全收敛” | `TARGET_REACHED` 证明达到 v3 预设步数并退出；它不证明性能收敛。最后六段的 waypoint 基本无增长，正式独立评估仍需补。 |

已对本地 v3 的 `best.pt`、`latest.pt`、训练日志、逐回合指标、评估 JSON 与演示 JSON 重新计算 SHA-256，和 [CHECKSUMS.sha256](reproduction_artifacts/a0_modern_final_baseline/CHECKSUMS.sha256) 相符。这验证了本地文件内容一致性，不验证报告文字的正确性。

## 6. 云端恢复连接后的进度查看

以下命令**直接在新授权服务器 `TRAINING_HOST` 的 SSH 终端**执行；后续每次查看都以现场进程和日志为准：

```bash
date -Is
pgrep -af 'train_a0_modern.py|CarlaUE4' || true
ls -lh /root/autodl-tmp/carla-thesis/runs/a0_modern_formal_seed0/ 2>&1
tail -n 25 /root/autodl-tmp/carla-thesis/runs/a0_modern_formal_seed0/train.log 2>&1
```

每次记录最后一条 `TRAIN_EPISODE`、最后一条 `PPO_UPDATE_COMPLETE`、checkpoint 时间和 SHA，再更新本表“现在训练到哪里”。若后续 SSH 不可达，保持最后一次已核验快照的时间，不把它写成实时状态。
