> 历史记录 · 已脱敏。运行状态与方法描述以当时版本为准。评估口径与更正见 [当前说明](../../README.md)。

# Town07：直道平衡检查点回退并进入弯道阶段

状态：`CURVE_FORMAL_TRAINING_RUNNING`（2026-10-08 14:16 CST 已核对首轮更新）。唯一服务器 `TRAINING_HOST`。

## 回退点选择

直道平衡运行：`/root/autodl-tmp/carla-thesis/runs/ppo_manual_balance_from_ep180_seed0_v1`。第 281–300 回合弱区域 8/8 完成、其他段 12/12，按步数加权路中心偏移分别 0.442 m、0.307 m。第 321–340 回合同样 8/8、12/12，但偏移升至 0.495 m、0.419 m。因此在现有可用强检查点中选第 300 回合 `best.pt`，而非第 340 回合 `latest.pt`。两者都尚未做独立同种子闭环评估；训练窗口是在更新前采集，不能证明第 300 回合更新后的权重在总体意义上最优。

源检查点：`/root/autodl-tmp/carla-thesis/runs/ppo_manual_curve_source_ep300_v1/source_ep300.pt`，与原 `best.pt` 内容一致，SHA-256 `eaebba87d69d3f990343dfe8b74910c60759dfd4f271d5f7e61009a0096b5898`。元数据：第 300 回合、118,031 步、30 次 PPO 更新、六类 buffer 全空、阶段 `straight`。原直道运行由用户决定结束，精确训练进程收到 INT，输出退出码 134；这是手动中断，不是训练目标完成，也不应当把第 344 回合部分尾段当作可恢复检查点。原输出目录完整保留。

## 弯道分叉合同

- 独立远端源码：`/root/autodl-tmp/carla-thesis/worktrees/a0_modern_ppo_manual_curve_ep300_20261008_v1`。新训练器本地副本：[train_ppo_manual_curve_fork.py](a0_modern/train_ppo_manual_curve_fork.py)，SHA-256 `fb18abad050141b7694faf5719be5131bae4e1d58b5a0e95a46b4292d0b0d799`。
- 保留原路线、VAE、视觉/时序语义、PPO 超参数、action std 0.2 和课程 JSON。使用 `--fork-from` 完整恢复 policy、old-policy、optimizer、RNG、计数和课程状态；只在第 300 回合安全边界手动进入 `curve` 阶段。新 checkpoint 格式 `paper-protocol-ppo-manual-curve-fork-v4`，记录父检查点 SHA 和阶段事件。`curve` 第一段是 `early_sweep_0_90`；共 15 个弯道段。
- 正式输出目录：`/root/autodl-tmp/carla-thesis/runs/ppo_manual_curve_from_balance_ep300_seed0_v1`。后台 screen：`town07-ppo-curve-ep300-formal`，初始 PID `8488`。启动脚本：[run_town07_manual_curve_ep300.sh](.codex-tmp/run_town07_manual_curve_ep300.sh)，SHA-256 `136a98f428ee5115d6f902f203e407e7faa7b828d1f5d9769cd5cf5aee6324a3`。安全暂停点为累计 300,000 步（不是从第 300 回合再训练 300,000 步），不会自动进入 `full`。
- 正式训练与冒烟严格串行。冒烟输出 `ppo_manual_curve_ep300_smoke_v1` exit code 0，达到第 320 回合、累计 120,712 步、32 次更新；检查点 `curve` 状态、六类空 buffer、来源 SHA 和有限策略张量均核验通过。局部弯道回合有成功亦有出界，属于验证流程可运行，不代表弯道训练已收敛。

## 正式运行首轮核验

2026-10-08 14:16 CST，正式训练进程 PID 8488 在运行。第 301 回合从 waypoint 0 的 `early_sweep_0_90` 起步，并以 `curriculum_segment_complete` 到达 waypoint 90；第 302 回合从 waypoint 100 的 `early_sweep_100_245` 起步，至 waypoint 157 出界。首轮更新在第 310 回合、累计 119,231 步完成，生成 `latest.pt`；其元数据为 31 次 PPO 更新、`current_stage=curve`、`straight=300/curve=10/full=0`，六类 rollout buffer 全空，父检查点 SHA 与上文一致。此时仍有弯道出界回合，不能称为弯道已学会。

直接 SSH 终端可用 `tail -f /root/autodl-tmp/carla-thesis/runs/ppo_manual_curve_from_balance_ep300_seed0_v1/train.log` 观察进度；按 Ctrl+C 只退出日志查看，不终止 screen 后台训练。

## 待验收

后续需核对稳定性和第 300,000 步退出码。训练日志中的局部段完成率不是 start0 全路线成绩；弯道阶段是否结束仍由用户根据监测判断。正式完成后需同协议独立 start0 闭环评估。
