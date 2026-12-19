> 历史记录 · 已脱敏。运行状态与方法描述以当时版本为准。评估口径与更正见 [当前说明](../../README.md)。

# Town07 PPO 手动三阶段课程重训（2026-10-08）

## 目的与边界

本轮是新的纯 PPO 课程训练，不加载旧 PPO、BC、分支 A 或分支 B 权重。旧运行 `ppo_curve_straight_seed0_432747_v1` 原样保留。训练顺序固定为 `straight → curve → full`，但**何时切换只由用户决定**；程序不会按路段完成率、reward 或步数自动切换。

## 固定输入

- 唯一服务器：`TRAINING_HOST`。
- 远端隔离源码：`/root/autodl-tmp/carla-thesis/worktrees/a0_modern_ppo_manual_curriculum_20261008_v1`。
- 路线：`reproduction/routes/route-cycles.json`，SHA-256 `8bdb63fc818bf4ee96e77afbd4cf4bd7390c6571a275832cee717d06b9502a3f`，Town07 闭环 1150 waypoint。
- 课程：`reproduction/curve_straight_curriculum_v1.json`；内容格式 `town07-ppo-manual-curriculum-v2`，旧 v1 文件在旧隔离工作树保留。
- 控制文件：新输出目录内 `stage-control.txt`，初值 `straight`。仅在每 10 回合 PPO 更新边界读取，接受下一阶段，不能跳级。
- 新运行目录：`/root/autodl-tmp/carla-thesis/runs/ppo_manual_straight_curve_full_seed0_v1`。
- 训练步数 2,200,000 是安全上限，不是阶段切换条件；若一直未人工切换，到达该上限只会停止，不会自动进入下一阶段。
- 种子 0、PPO 每 10 回合更新一次、action std 固定 0.2、progress reward scale 5、3 圈路线配置、无动态交通。本轮预算上限和课程方案都与旧 432,747 步运行不同，不能把任意表现差异直接归因于课程顺序。
- 新训练脚本 SHA-256：`be22c56ee4eee494189bbd4b348eb7f4ef036bb6ae92656bb922397b23decad3`；新课程配置 SHA-256：`854ec64629526df41aa4f0a54325593b54f49b2299a9f49b798fa7c1674b66e1`。

## 路段几何依据

以固定路线 waypoint 的逐点 yaw 变化划分。第一阶段只选方向变化很小的直道核心：300–475、760–830（轻微弯曲）、940–995、1030–1050、1095–1120。第二阶段覆盖 0–245 的早期缓弯、被上轮遗漏的 230–300/245–295/255–285（WP 270 瓶颈）、WP 500、600、648、700、857、914、1010、1070、1137 等弯道及其接近/驶离段。第三阶段只从 WP 0 连续行驶，不传送到中途起点。

课程段从中途传送开始，到指定终点结束。局部段完成不是完整路线通过；评估必须另用独立 start0 闭环回合。训练记录中的 `curriculum_segment_complete` 表示到达局部段末，没有额外奖励。

## 监测与手动切换

SSH 连接：

```powershell
ssh -i SSH_KEY_PATH -p PORT TRAINING_HOST
```

进入服务器后看训练日志：

```bash
tail -f /root/autodl-tmp/carla-thesis/runs/ppo_manual_straight_curve_full_seed0_v1/train.log
```

看当前阶段、最近回合和已保存检查点：

```bash
OUT=/root/autodl-tmp/carla-thesis/runs/ppo_manual_straight_curve_full_seed0_v1
cat "$OUT/stage-control.txt"
tail -n 15 "$OUT/train.log"
ls -lh "$OUT/latest.pt" "$OUT/episode_metrics.json"
```

查看累计已记录仿真步数、累计完成回合、最新一回合平均路中心偏移（米）、每 20 回合非重叠窗口平均奖励及偏移，并按路段查看累计及最近 5 次完成数（只读，可重复执行）：

```bash
/root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124/bin/python \
  /root/autodl-tmp/carla-thesis/worktrees/a0_modern_ppo_manual_curriculum_20261008_v1/monitor_manual_curriculum.py \
  --output-dir /root/autodl-tmp/carla-thesis/runs/ppo_manual_straight_curve_full_seed0_v1
```

`recorded_sim_steps` 是最后一个**已结束回合**的累计仿真步数，不包含当前尚未结束回合的步数。`center_deviation_mean_m` 是单回合逐步距离路中心线的平均值；20 回合窗口里的 `center_dev_m` 按各回合步数加权。奖励窗口为 `1–20`、`21–40` 等不重叠区间；未凑满 20 回合时标为 `partial`，不可当作完整窗口。若想实时刷新，可以在 SSH 终端用 `watch -n 30 '上述 Python 命令'`。

用户决定切换时，应先通知 Codex，由 Codex 核对进程、检查点、当前阶段和输出后**原子更新** `stage-control.txt`。`straight→curve→full` 必须按顺序；不能直接跳到 full。下一次 10 回合更新边界会输出 `MANUAL_CURRICULUM_STAGE_CHANGED`，之后的新回合才使用新阶段。切换前保存当前检查点哈希和阶段统计，以便论文复盘。

## 验收口径

- 静态合同测试通过只是配置可解析；真实 CARLA 冒烟必须完成 10 回合、1 次 PPO 更新，检查点处于空 buffer 边界。
- 正式长训启动后先核对独立新目录、实际 PID、日志增长和阶段确为 `straight`；启动本身不等于训练完成。
- 阶段判断由用户作出，不替用户设 success/reward 门槛。每次切换记录时间、训练步数、回合数和 checkpoint SHA。
- 最终性能只由独立、同种子、同路线的 start0 CARLA 闭环评估确认，不从中途起跑训练日志推断。

## 2026-10-08 08:40 CST 进度

- 远端静态合同测试 4/4 通过。
- 真实 CARLA 冒烟训练 exit code 0；10 回合、4,039 步、1 次 PPO 更新；检查点格式 `paper-protocol-ppo-manual-curriculum-v2`，六类 buffer 全空，策略张量有限；阶段记录只有 `straight`。
- 正式全新运行已启动于 `08:40 CST`；Python PID 最初为 `112608`，控制文件内容 `straight`。截至 `08:41:50 CST` 已完成 10 回合、4,087 步、1 次 PPO 更新，`latest.pt` 已生成；首个正式检查点的六类 buffer 全空，阶段记录只有 `straight`。此时仅可称为“正在训练”，不得称训练完成。
- 正式启动脚本：`/tmp/run_town07_manual_curriculum_20261008.sh`；screen：`town07-ppo-manual-curriculum-20261008`。
