> 历史记录 · 已脱敏。运行状态与方法描述以当时版本为准。评估口径与更正见 [当前说明](../../README.md)。

# Town07 纯 PPO 弯道→直道课程重训记录

状态：`RUNNING`（2026-10-08 04:23 CST）。本文件只记录已经验证的事实；正式评估结果尚未产生。

## 目的与对照

旧纯 PPO 冻结检查点：`/root/autodl-tmp/carla-thesis/runs/a0_modern_formal_seed0/latest.pt`，SHA-256 `34ea4371cce81601618cf042ac08b1566874788de6d884569f107f0c7f952d4a`。在 Town07 start0、评估种子 1000–1009 的 10 回合中，平均到达 waypoint 496.8，最大 498；9 次 offroad、1 次 stall，均未通过约第 500 点的急弯。

路线 `route-cycles.json` SHA-256 为 `8bdb63fc818bf4ee96e77afbd4cf4bd7390c6571a275832cee717d06b9502a3f`。路线 waypoint 490–510 之间的朝向急剧变化：在第 500 点向前 10 个 waypoint 的朝向变化约 81.2°。这使第 495 点附近成为可检验的课程目标。

## 新实验

- 组别：仍为纯 PPO，从随机初始化开始；无 BC、KL 正则或分支 B。
- 运行代码副本：`/root/autodl-tmp/carla-thesis/worktrees/a0_modern_ppo_curve_straight_20261008_v1`。原 dirty 工作树、旧权重和旧评估未被覆盖。
- 训练脚本 SHA-256：`c1b529b038a5e49dd7bef79a74cb58d88f971a00fc3ec8bf95cb121d5b397ae7`。
- 课程计划 SHA-256：`d7cb775a2dfa31ea93124032cc0c1a3a4516e8f31481117967542ec1f15779a7`。
- VAE SHA-256：`6e765f9e373451b26072f2aea903841951547ff81cbebc7dccadd2ce4b64a4a4`。
- 目标预算：432,747 次 CARLA 环境交互；每 10 个完整 episode 进行一次 PPO 更新，在更新边界达到或超过目标时停止。实际最终步数须以检查点为准。
- 第一阶段：前 120,000 步，反复从急弯前的固定位置起跑，在目标弯道出口结束训练片段。包括第 500 点瓶颈及其他弯道。
- 第二阶段：直道路段训练，并穿插 start0 完整回合及弯道复习，避免第一阶段所得弯道能力遗忘。
- 其余主要参数：seed 0、action std 0.2、gamma 0.99、PPO epochs 7、每更新 10 回合、progress reward scale 5、terminal penalty 10、route laps 3、无动态交通。训练使用 4 个 PyTorch CPU 计算线程。
- 训练输出：`/root/autodl-tmp/carla-thesis/runs/ppo_curve_straight_seed0_432747_v1`。
- 训练后自动串行评估：`/root/autodl-tmp/carla-thesis/runs/eval_ppo_curve_straight_seed0_432747_v1_latest`；使用最新检查点，start0、种子 1000–1009、10 回合、actor mean action、7500 步上限，不启用分支 B。

## 已验证门禁

1. 原纯 PPO 检查点和路线哈希核对通过；CARLA、GPU、VAE、磁盘、空闲训练进程核对通过。
2. 新源码在独立目录，原训练代码、环境代码和路线文件在复制时与主工作树字节一致。
3. 真实 CARLA 小测试的第一回合从 waypoint 475 开始，第二回合进入 start0 阶段；第 10 回合完成首次 PPO 更新，测试退出码 0。检查点格式为 `paper-protocol-ppo-curve-straight-v1`，六类 rollout buffer 均为空。
4. 正式训练已在 screen `town07-ppo-curve-straight-20261008` 启动；2026-10-08 04:23 CST 已有 13 个真实回合及第 1 次 PPO 更新，训练仍在运行。
5. 评估队列 screen `town07-ppo-curve-straight-eval-queue-20261008` 已启动，仅在训练退出码 0 且日志出现目标完成标记后执行。

## 验收口径

首先核验训练退出码、最终检查点格式/步数/空 buffer、评估退出码和 10 回合 JSON。核心比较使用与旧纯 PPO 相同的 start0 种子集合：平均 waypoint、越过第 530 点的回合比例、第一圈完成比例、三圈路线完成率和终止原因。即使越过单个弯道，也不能据此宣称整张地图已学会或论文方法整体优于其他组。由于新的课程改变了起点采样分布，论文表格须把它标为“纯 PPO + 弯道/直道课程”，保留旧纯 PPO 行。
