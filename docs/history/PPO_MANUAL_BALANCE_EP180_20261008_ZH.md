> 历史记录 · 已脱敏。运行状态与方法描述以当时版本为准。评估口径与更正见 [当前说明](../../README.md)。

# Town07 PPO 直道路段平衡训练：第 180 回合分叉

状态：`FORMAL_TRAINING_RUNNING`。唯一服务器 `TRAINING_HOST` 曾短暂拒绝连接，2026-10-08 13:17 CST 已恢复；重新只读检查后于 13:18 启动正式训练。

## 选择依据

原运行：`/root/autodl-tmp/carla-thesis/runs/ppo_manual_straight_curve_full_seed0_v1`。旧直道课程在五个路段各分配同样回合数，但 300–475 长 175 waypoint，实际末段训练难度高。第 180 回合检查点 `best.pt`：99,383 步、18 次 PPO 更新、六类 buffer 全空，SHA-256 `4fc101d2e52fe067d5e42ae28857365b8ab73a31f820da39e0bda1807391e646`。到该点时，300–475 最近 10 次只完成 4 次，其他四段各 10/10。第 190 回合弱段 5/10，第 230 回合 8/10；选择 180 是为了在其他段已熟练、弱段还明显落后时调整课程。没有独立评估，不能据此断定其他路段真正过拟合。

用户要求删除的 `/root/autodl-tmp/carla-thesis/runs/ppo_manual_balance_from_ep230_seed0_v1` 已核对只含第 230 回合回退副本及清单，已删除。原运行内 `best.pt`、`latest.pt` 和里程碑检查点均保留。

## 新课程与恢复合同

- 课程文件：[manual_balance_from_ep180_v1.json](a0_modern/reproduction/manual_balance_from_ep180_v1.json)，SHA-256 `fea7f266b6828c808d1b332548768ee3d673408dd44c79f26142171ccf28ade4`。每 20 回合：300–475 全段 4 回合、邻近瓶颈/后半段子段 4 回合、其他四段各 3 回合。与原有 10 回合/次 PPO 更新合同一致，曲线和全程阶段仍由用户手动切换。
- 分叉训练器：[train_ppo_manual_balanced.py](a0_modern/train_ppo_manual_balanced.py)，SHA-256 `622f514dbd0c4f6ad8539dd954f2d4e44e502ba6837030a2c5b62941376e9372`。`--fork-from` 完整恢复策略、old-policy、优化器、RNG、计数及课程状态；允许且记录课程方案/控制文件变化，其他协议参数保持不变。新检查点格式 `paper-protocol-ppo-manual-balanced-v3`，保留父检查点哈希和分叉位置。新运行首次选择最佳 checkpoint 时只用分叉后的回合，防止旧课程历史评分混入。
- 独立远端源码：`/root/autodl-tmp/carla-thesis/worktrees/a0_modern_ppo_manual_balance_ep180_v1`。正式输出：`/root/autodl-tmp/carla-thesis/runs/ppo_manual_balance_from_ep180_seed0_v1`，在最后一次成功检查时只含 `stage-control.txt=straight`。不能在断连后假定此状态仍未变化。
- 正式启动脚本本地版本：[run_town07_manual_balance_ep180.sh](.codex-tmp/run_town07_manual_balance_ep180.sh)，SHA-256 `f167c788b074980d18832df964de534d30b3350ca9bd0a98400929a9b4ade234`，已上传并校验。正式运行暂以**累计 200,000 步**为校准暂停点，不是弯道阶段自动切换点。

## 已完成验证

远端 PyTorch 合同测试通过：父检查点为第 180 回合、第 18 次更新、空 buffer；新课程在 20 回合轮转中弱段 8、维护段 12；不允许隐式改变 action std。

真实 CARLA 冒烟 `ppo_manual_balance_ep180_smoke_v2`：exit code 0；第 181–190 回合、累计 100,752 步、第 19 次 PPO 更新；新检查点六类 buffer 全空、策略张量有限、分叉哈希正确。分叉后 10 回合的弱区域训练 4 次仅完成 1 次，维护段 6 次完成 5 次。**这只是运行合同验证，不能证明采样比例已最优**。首次冒烟目录 `...smoke_v1` 在环境交互前因空日志保护逻辑误判失败，exit code 1，原样保留。

## 恢复后下一步

1. 只连接用户指定的 `:PORT`，核对 hostname、挂载、GPU、CARLA/训练/评估进程、正式输出目录、父检查点和三份源码/配置/脚本哈希。若仍有其他训练，保持串行，不启动本轮。
2. 上传本地最新启动脚本至隔离工作树；先运行 `bash -n` 并核对 SHA-256，确认正式上限 200,000 步。
3. 如果正式输出目录仍只有 `stage-control.txt`，用 `screen` 启动 `bash run_town07_manual_balance_ep180.sh formal`。不得覆盖已有日志/检查点；目录若有新产物，先审计再决定如何继续。
4. 核对 PID、`train.log`、`run_manifest.json`、分叉后的回合/步数、`latest.pt` 空 buffer。到 200,000 步暂停后，比较各段最近 10/20 次完成率、加权路中心偏移，并做独立 CARLA 闭环评估。直道转弯道仍只由用户决定，不能依据训练日志自动切换。

## 2026-10-08 13:19 CST 启动记录

- 重新检查：`/root/autodl-tmp` 挂载，空余约 12 GB；GPU RTX 4090 D；正式输出目录只含 `stage-control.txt=straight`；无其他训练/评估进程。父检查点、训练器、课程和启动脚本 SHA 与本文件相符。
- 新 CARLA/Xvfb 会话：`carla-balance-server-20261008`、`carla-balance-xvfb-20261008`，CARLA 端口 2000 就绪。CARLA 启动日志在 `/root/autodl-tmp/carla-thesis/logs/carla-manual-balance-20261008/`。
- 正式训练 screen：`town07-ppo-balance-ep180-formal`；初始 PID `3812`；输出目录 `/root/autodl-tmp/carla-thesis/runs/ppo_manual_balance_from_ep180_seed0_v1`。命令显示 `--fork-from .../best.pt` 与 `--total-timesteps 200000`。
- 13:19:32 CST 已实际完成第 182 回合、累计 99,656 步；第 181 回合从 WP300 出发撞车，第 182 回合 WP760–830 完成。此时还未达到首次 PPO 更新边界，不能宣称正式训练检查点已验证。
- 训练不会自动切到曲线阶段；若训练到 200,000 步会在完整 10 回合 PPO 更新边界停机。之后需用户判断是否继续直道或进入弯道。
- 13:21 CST 首个正式检查点已验收：第 190 回合、累计 100,710 步、19 次 PPO 更新、阶段仍为 `straight`；六类 buffer 全空，策略张量有限；父检查点 SHA、课程 SHA、训练器 SHA 均与上文一致。分叉后首 10 回合里弱区域 1/4 次完成，维护段 5/6 次完成；这些是训练采样记录，不是独立评估。
