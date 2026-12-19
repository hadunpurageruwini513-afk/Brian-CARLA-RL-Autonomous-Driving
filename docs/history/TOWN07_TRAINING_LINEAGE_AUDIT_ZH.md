> 历史记录 · 已脱敏。运行状态与方法描述以当时版本为准。评估口径与更正见 [当前说明](../../README.md)。

# CARLA Town07 原 2M 工作树训练全流程审计

审计时间：2026-09-05（远端当前快照）  
远端：`TRAINING_HOST`  
当前工作树：`/root/autodl-tmp/carla-repro/worktrees/paper-protocol-camera-curriculum-fix-v1`  
分支 / HEAD：`repro/paper-protocol-camera-curriculum-fix-v1` / `8095d795427895e9dc33f05024efced832db18e5`

## 1. 结论先行

1. **不是一次“代码和参数不变的 0→2M 训练”。** 真正产生后来约 2.1M–2.2M 策略的流程，经历了相机输入、时序、五维状态、奖励、课程起点、route-start replay、学习率、动作噪声、终止惩罚、lane/heading/speed 惩罚、课程间隔和 PPO epochs 等多轮修改。
2. **存在三种完全不同的继承方式：**
   - `RANDOM`：从随机策略、episode/timestep/update 全部从 0 开始；
   - `--resume`：完整继承 policy、old_policy、optimizer、RNG、计数、课程状态和历史指标；
   - 派生 checkpoint / `--initial-policy`：有意修改恢复不变量，或者仅提取策略后重建计数/课程。它不能被描述成“同一训练无缝继续”。
3. **当前效果主线的真正随机起点是 v6 + signed navigation + normalized speed + progress=5 的 100k 运行，** 不是最早的 strict-paper 2M 链，也不是 camera-v3 progress10 链。
4. **当前综合最好的安全点仍是 2,162,973 steps：** `episode6630/update663/action_std=0.15/LR=5e-6/replay30/command curriculum spacing=200`，start0 新样本为 `436/180/674/1000`，mean `572.5`、median `555`、max `1000`。但从该点不改参数继续到安全 `2,206,497` 后，新 start0 退化到 `135/400/49/234`，mean `204.5`、median `184.5`，说明它不是稳定收敛点。
5. **正式状态仍是 `PARTIAL`。** 训练中的 `route_complete` 大多从中后段课程起点出发；没有 start0、随机动作语义下连续三次完整路线的正式验收证据。
6. **当前没有 CARLA、训练或评估进程。** 本次审计没有启动任何运行。

## 2. 证据口径与重要限制

| 项目 | 本次采用的证据 | 解释 |
|---|---|---|
| 父节点 | `run_manifest.json` 的 `resume` / `initial_policy`，以及派生 checkpoint 文件名 | 比目录名更可靠；能区分完整恢复与策略初始化 |
| 训练起止 | `training.log` / `screen.log` 的首末 `TRAIN_EPISODE`，并以 `latest.pt` 的 episode/timestep/update 作为安全终点 | 日志可能比 latest 多出尚未完成 update 的若干 episode；表中优先写安全 latest |
| 实际参数 | manifest 参数 + checkpoint 的 `action_std`、optimizer param-group LR、environment checkpoint state | 解决 manifest 未记录 LR、命令 spacing 与有效 spacing 不一致的问题 |
| 结果 | `episode_metrics.json` 的 start、delta、reward、reason、route_complete，以及 `EXPERIMENT_RECORD.txt` | `delta` 是从该回合起点前进的 waypoint 数，不等同于 start0 总路线完成度 |
| 安全性 | 逐个读取当前工作树保留的 `latest.pt` | 本次读取到的 latest 全部五类 buffer 为空；关键 long-range 点另有 82 个张量有限性记录 |
| 代码版本 | Git commit + 当前 `git diff` + manifest 中 observation/camera/temporal semantics | **限制：** v4 系列 manifest 虽记录 HEAD=8095d7954，但运行时使用了未提交代码；仓库没有为每次 dirty patch 保存 hash，故不能证明每个 v4 节点的字节级代码完全一致 |

## 3. 全局基础设置与含义

若某行没有明确覆盖，下列设置保持：Town07、seed0、CARLA 0.9.8、异步模式、车辆/行人 0、无头显示、路线文件 SHA `8bdb63fc...a3f`、1150 waypoint 闭环、`route_laps=3`、目标 index 3448、episode step safety limit 7500、每 10 个完整 episode 一次 PPO、gamma 0.99、clip 0.2、value coefficient 0.5、entropy coefficient 0.01、默认 PPO epochs 7。

动作噪声参数在 `d10f99241` 后按标准差解释：`cov_var = action_std²`，所以传入 0.2 时实际高斯标准差是 0.2，而不是约 0.447；传入 0.1 时实际标准差是 0.1。

`replayN` 表示每第 N 个 episode 强制从 start0 采样；其他回合从当前课程 `frontier` 采样。`currN` / checkpoint frequency 是课程落点间隔；完成路线后代码会把该值 `+2`，所以命令值 200 可能在 checkpoint 中变成 204。`history` 只出现在后来已撤销的 stratified 独立分支中，不属于原 2M 主线。

## 4. VAE：PPO 的固定视觉前端也不是作者预训练权重

| 节点 | 初始化 / 参数 | 证据 | 判断 |
|---|---|---|---|
| VAE smoke-resume-equivalence-v3 | 连续与恢复训练一致性验证；seed0、LR1e-4 | `runs/paper-protocol/vae/smoke-resume-equivalence-v3/` | 仅验证恢复机制 |
| VAE formal-seed0-50ep-v2 | 从头训练；50 epochs、batch32、latent95、LR1e-4；自建 train/validation split，外部 test 2000 张 | validation best/final 519.736803；external test loss 524.285170；`vae_best.pt`/`vae_last.pt`/author-compatible 权重齐全 | 这是本项目训练的 VAE，不是作者发布的 VAE |
| PPO 实际使用权重 | 工作树中的 `autoencoder/model/var_encoder_model.pth` 是软链接 | 指向 `runs/paper-protocol/vae/formal-seed0-50ep-v2/author-compatible/var_encoder_model.pth`；SHA `e4235d63...3525` | 后续效果主线均依赖此权重；encoder 前向仍每帧采样 `z=mu+sigma*N(0,1)` |

## 5. 代码与协议演化大表

| 顺序 | Git / 状态 | 代码或协议变化 | 对训练语义的影响 | 证据与判断 |
|---:|---|---|---|---|
| C00 | 作者 `b8ea05822` | 作者原始环境、PPO、VAE 接口 | 尚无本项目运行适配 | 仅作为源基线 |
| C01 | `d10f99241` | 新增 paper protocol driver、强 checkpoint、固定路线；图像 `/255`；PPO covariance 改为 `std²` 且 `set_action_std` 刷新 covariance；评估可 deterministic；无车/无人/无头；1M 时噪声直接切 0.1；增加 NaN/ratio/gradient 诊断 | **代码明显修改**，已经不是作者源码逐字运行；但解决了标准差语义、恢复和环境部署问题 | 11 文件，新增约 25k 行（主要是路线 JSON）；早期 strict 2M 链使用它 |
| C02 | `395b986b5` | 修复从项目根目录外加载 VAE 的 import | 运行适配，不改策略数学 | 仅 `paper_vae_train.py +2` 行 |
| C03 | `a50a06461` | 五维状态改为 throttle/raw velocity/previous steer/normalized unsigned distance/signed angle；加入 progress、terminal、checkpoint 参数；步数截断写 done；按 route completion 选择 best；simulation-time timeout | **环境状态、奖励、episode 语义和 best 选择全部变化** | 3 文件，213+/28-；后续 sensitivity 与 camera 轨依赖 |
| C04 | `74ecdaeae` | 完整恢复参数契约与 buffer 边界校验 | 防止静默改变恢复语义 | 2 文件 +41 |
| C05 | `bcbcb8d73` | 新增 progress 0/1/10 串行 sensitivity runner | 不改核心算法，但创建三个独立随机训练候选 | 两个辅助脚本 |
| C06 | `3426bf583` | CARLA BGRA bytes 正确转 RGB HWC；VAE 输入改为 float32 CHW/255；checkpoint 写 camera contract | **相机输入坐标轴/通道发生决定性修复**；旧 2M 与新 camera 轨不可直接横比 | 6 文件，91+/24- |
| C07 | `8095d7954` | 新增 `route_start_replay_frequency`；强制 start0 时禁止课程 frontier 被该回合更新；记录 start/replay；best 优先看 replay window | **采样分布和 best checkpoint 选择改变** | 3 文件，146+/15- |
| C08 | 当前未提交 v4 patch | latest-only camera deque；等待控制确认后的新 world tick 与严格 post-action frame；状态改为 normalized velocity + signed distance；heading 用车辆朝向而不是速度向量；加入 speed/lane/heading penalty 参数；PPO epochs 变为命令参数；checkpoint contract 升 v4 | **时序、状态和可选奖励/算法参数变化**；这是后来 v4 效果主线的核心 | 当前源代码相对 8095d7954：475+/53-；manifest 写出明确 observation/temporal semantics |
| C09 | 当前未提交文件状态 | `parameters.py` 只有尾随空格变化；VAE 文件是指向正式权重的软链接；大量 `.pyc` 变化 | `parameters.py` 当前没有实质超参差异；`.pyc` 不是源代码依据 | 当前 worktree 仍脏，不能 reset/清理 |
| C10 | `fdc210457`（已移除工作树，分支仍在） | 新增 3 start0 + 3 history + 4 frontier 的固定 episode 数调度 | 独立实验；改变采样协议，不是原工作树继续 | 跑完 2 个 update 后在第三个 update 中被用户叫停；原工作树未合入 |

## 6. 最早 strict 2M 链：完整训练但协议/相机错误，且不是后来效果主线的祖先

| 节点 | 父 checkpoint / 方式 | 安全起止 | 参数或代码变化 | 训练证据 | 判断 |
|---|---|---:|---|---|---|
| S00 smoke 10+10 | RANDOM→完整 resume | 0→20 | episode length=1，只测 update/resume | 两个 update 均生成空 buffer checkpoint | 机制 smoke，不是效果训练 |
| S01 10k | RANDOM | 0→15,485 / ep10 | d10/395；std0.2、LR1e-4 | max delta17，10 collision | 失败但形成父 checkpoint |
| S02 50k | S01 `--resume` | 15,485→58,043 / ep40 | 参数不变 | 30 collision，max delta15 | 继续失败 |
| S03 700k | S02 `--resume` | 58,043→716,729 / ep330 | 参数不变；trajectory provenance 写 `protocol_changes=none` | 新290回合：201 collision、89 offroad，max delta51 | 仅局部进步 |
| S04 2M 首次启动 | S03 `--resume` | 716,729→日志736,307 | 参数不变 | ep331–336 后人为 KeyboardInterrupt；这些 partial episodes 被丢弃 | 非安全终点，不作为恢复源 |
| S05 2M 恢复 | 重新从 S03 安全 latest 完整恢复 | 716,729→2,014,276 / ep740/update74 | `protocol_changes=none`，1M 后 std0.1 | 全740回合 completion max 0.01479；245 collision、495 offroad；最终安全 checkpoint buffer空、policy/old policy有限 | **训练完成但明显失败**；根因后来定位为导航/相机协议错误 |
| S06 2M mean-action 事后诊断 | S05 final old-policy，只评估1回合 | delta47 / offroad | deterministic mean，不训练 | route completion 0.01363 | 不是正式评估；确认旧 2M 无效 |

## 7. camera-v3 / progress10 / replay5 过渡链：不是后来 v6 效果主线

| 节点 | 父 / 方式 | 安全终点 | 参数变化 | 结果证据 | 判断 |
|---|---|---:|---|---|---|
| K01 camera-v3 progress10 ck20 100k | RANDOM | 100,143 / ep220 | 正确相机；progress10；curr20；episode limit 200k | max delta17；194 collision、26 offroad | 效果差 |
| K02 camera-v3 best100k→300k | K01 `best.pt` 完整 resume | 302,472 / ep690 | 参数不变 | 新490回合 max delta19 | 未改善 |
| K03 replay5 smoke 110k | K01 best；改变 replay，使用新隔离目录 | 112,391 / ep240 | replay 0→5 | 40回合 max delta36；buffer空 | 调度机制通过 |
| K04 replay5 300k | K03 `--resume` | 301,280 / ep560 | 参数不变 | 新320回合 max delta106 | 有改善但仍远不足 |
| K05 replay5 700k extension | K04 `--resume` | 371,244 / ep670（未到700k） | 参数不变 | 新114回合 max delta165；start0 mean75.3 | 后被 camera frame trace 诊断取代 |

## 8. v4 效果主线建立前的每个结构诊断节点

以下全部位于当前原工作树输 出树中；它们多为相互独立的随机训练，不应串成同一个 checkpoint 链。

| 节点 | 初始化 | 安全终点 | 与前一结构假设相比的变化 | 证据 | 当时可得判断 |
|---|---|---:|---|---|---|
| D01 paper-params-100k-v2 | RANDOM | 110,018/ep80 | camera-v3；旧 raw velocity + unsigned distance；无 strict temporal | max delta19，全 collision | 失败 |
| D02 normalized-speed-100k | RANDOM | 104,805/ep70 | 仅 raw velocity→normalized velocity | max delta17，全 collision | 单独归一化无效 |
| D03 temporal-v4-100k | RANDOM | 88,709/ep250 | strict post-action temporal；raw velocity、unsigned distance | max delta59 | 有明显提升，继续 |
| D04 temporal-v4 resume | D03 latest | 105,271/ep280 | 参数/结构不变 | 新30回合 max delta117 | 继续有效 |
| D05 temporal-v4 2m-resume | D04 latest | 115,151/ep300 | 目标改2M，实际很快停止 | 新20回合 max delta89 | 未作为主线长训 |
| D06 temporal-v5 signednav 100k | RANDOM | 101,326/ep250 | unsigned distance→signed distance | max delta171 | 优于 v4，成为下一候选 |
| D07 v5 terminal30 | RANDOM | 15,792/ep80 | terminal10→30 | max delta27，全 collision | 失败 |
| D08 v5 curriculum20 replay5 | RANDOM | 29,933/ep150 | curr100→20；replay5 | max delta57 | 不如 signednav 基线 |
| D09 v5 lookahead10 reward | RANDOM | 33,847/ep100 | 加前视奖励实验 | max delta59 | 未继续；不属于主线 |
| D10 v5 LR5e-5 | RANDOM | 6,777/ep30 | LR1e-4→5e-5 | max delta36 | 早停 |
| D11 v5 100→150k | D06 latest | 150,083/ep380 | 参数不变 | 新130回合 max delta67 | 退化，未选 |
| D12 v6 normspeed 100k | RANDOM | 100,897/ep310 | signed distance 保留；raw speed→normalized speed；progress0 | max delta125 | 有效但弱于 progress5 |
| D13 v6 progress10 首次 | RANDOM | 1,673/ep10 | progress0→10 | max delta20 | 仅一次 update，随后恢复继续 |
| D14 v6 progress10 resume | D13 latest | 101,278/ep350 | 参数不变 | 整体 max delta149 | 可学，但不如 progress5 稳定 |
| D15 v6 progress5 100k | RANDOM | 101,986/ep260 | progress10→5 | max delta118；start0 mean44.3 | **成为后来效果主线的真正随机起点** |

## 9. 真正效果主线：从随机策略到约 2.2M 的逐节点谱系

表中“安全终点”均来自 `latest.pt`；`命令 curr→有效 curr` 用于显示 route_complete 后自动 `+2` 的行为。

| 节点 | 父 checkpoint / 继承方式 | 安全起点→终点（step / episode / update） | 本节点实际参数变化 | 本节点训练证据 | 判断 |
|---|---|---|---|---|---|
| M00 | D15 RANDOM | 0→101,986 / ep260/u26 | std0.2；LR1e-4；progress5；replay0；curr100；terminal10；epochs7 | max delta118 | 主线起点，但只学到前段 |
| M01 | M00 latest 完整 resume | 101,986→151,572 / ep450/u45 | 无 | 新190回合 max delta121；课程到300 | 继续 |
| M02 | M01 latest 完整 resume | 151,572→300,420 / ep1120/u112 | 无 | 新670回合 max delta264；课程到1000 | 继续 |
| M03 | M02 latest 完整 resume | 300,420→700,204 / ep2660/u266 | 无 | 新1540回合；课程推进到2800；末段 start2800 长期约4 delta/all offroad | **确认灾难性遗忘/前段覆盖丢失** |
| M04 | M03 策略权重 `--initial-policy` bootstrap | 0→69,730 / ep200/u20 | replay0→5；计数/optimizer/课程没有按 M03 完整继承，重新构造课程 | max delta434，start0 mean96 | 仅验证 replay 能重建课程；不是 M03 无缝续训 |
| M05 | M03 派生完整状态 checkpoint | 700,204→780,486 / ep2970/u297 | replay0→5；其余保留 | start0 mean约99.5/max351；课程到3300 | 有改善但 start0 弱 |
| M06 | M05 latest 派生 | 780,486→811,641 / ep3120/u312 | replay5→25 | start0 mean211.2/max369 | 改善，继续探索 |
| M07 | M06 派生源811,641 | 811,641→834,623 / ep3220/u322 | 当前 std0.2→0.3 | start0 mean255.6/max350 | 短期略升 |
| M08 | M07 派生源834,623 | 834,623→846,203 / ep3280/u328 | replay25→50 | start0 180；全局 max180 | 退化 |
| M09 | M08 派生源846,203 | 846,203→922,974 / ep3650/u365 | curr100→20；replay50/std0.3 保持 | 1 route_complete；start0 mean189/max351；普通 max534；有效curr22 | 课程更细可穿越局部，但 start0 仍弱 |
| M10 | M09 派生源922,974 | 922,974→1,002,675 / ep4040/u404 | curr20→10；1M 后自动 std0.3→0.1 | 2 route_complete；start0 mean69.9/max212；有效curr14 | start0 明显退化 |
| M11 | M10 派生源1,002,675 | 1,002,675→1,004,439 / ep4050/u405 | LR1e-4→1e-5；std0.1 | start0 delta53；普通也很短 | 过短且无收益 |
| M12 | M11 派生源1,004,439 | 1,004,439→1,024,561 / ep4140/u414 | curr10/有效14→命令50；LR1e-5 | start0 mean46/max46；普通 max173 | 仍弱 |
| M13 | M12 派生源1,024,561 | 1,024,561→1,047,965 / ep4250/u425 | replay50→10 | start0 mean43.5/max54 | replay减少未立即恢复 |
| M14 | M13 派生源1,047,965 | 1,047,965→1,097,357 / ep4470/u447 | LR1e-5→5e-6 | start0 mean43.8/max59；普通 max163 | 学习更稳但仍平台 |
| M15 | M14 派生源1,097,357 | 1,097,357→1,737,149 / ep6070/u607 | 当前/后续 std0.1→0.15；LR5e-6；replay10；命令curr50 | 11 route_complete；start0 mean205/max1002；课程多次贯通到3300 | **关键恢复节点；证明0.15帮助，但仍不稳定** |
| M16 | M15 派生1,737,149 | 1,737,149→1,753,199 / ep6100/u610 | replay10→30；heading penalty 显式0；有效curr72 | 30回合：start0 delta668；普通 max668 | 选为后续长训候选 |
| M17 | M16 latest 完整 resume | 1,753,199→1,858,720 / ep6300/u630 | 参数不变 | 3 route_complete；10个start0 mean452/max675 | 改善，继续 |
| M18 | M17 latest 完整 resume | 1,858,720→2,004,541 / ep6460/u646 | 参数不变 | 5 route_complete；start0 mean336/max990 | 高方差，继续观察 |
| M19 | M18 latest 完整 resume | 2,004,541→2,201,226 / ep6660/u666 | 参数不变；route complete 导致有效curr逐步96→104 | 8 route_complete；本段start0 mean约539.6/max1018；但后段有遗忘 | 这是“原 2M 后继续”的主干运行；用于抽取2.112M统一对照源 |

## 10. 1.737M 同源短候选：每一项都改了参数，均不是无缝同参主线

共同源：M15 的安全 `episode6070/timestep1737149/update607`，LR5e-6、std0.15、replay10、有效curr72、buffer空。下表结果为各自隔离运行；不能把它们累加成一条轨迹。

| 节点 | 唯一/主要改动 | 安全终点 | start0 / 其他证据 | 判断 |
|---|---|---:|---|---|
| B01 curr10-only | curr72→10 | 1,739,726/u608 | start0 179；普通 max494 | 失败 |
| B02 actionstd03 | std0.15→0.3 | 1,753,344/u611 | start0 mean408/max669 | 有短期增益，但未选长训 |
| B03 heading0.25 | 新增 heading penalty0.25 | 1,752,866/u610 | start0 mean658/max890 | 短样本很好，但引入奖励改动且未验证稳定性 |
| B04 heading0.5 | heading penalty0.5 | 1,751,379/u611 | start0 mean342/max519 | 不如0.25 |
| B05 heading1.0 | heading penalty1.0 | 1,752,220/u612 | start0 mean225/max398 | 退化 |
| B06 lane0.25 | lane penalty0.25 | 1,749,168/u611 | start0 mean248/max340 | 退化 |
| B07 LR1e-5 | LR5e-6→1e-5 | 1,746,490/u609 | 两个start0均值536.5/max672 | 样本过少，未选 |
| B08 replay30-heading0 | replay10→30；heading明确0 | 1,753,199/u610 | 一个start0=668；普通 max668 | **被选为 M16** |
| B09 terminal50 | terminal10→50 | 1,745,856/u610 | start0 mean232/max401 | 无明显收益 |

## 11. 1.737M 后另一条 lane/terminal/replay 分支

该分支曾训练超过 2.5M，但与 M16–M19 的 replay30 主线是并行关系。

| 节点 | 父 / 参数变化 | 安全终点 | 训练证据 | 判断 |
|---|---|---:|---|---|
| A01 std0.2 | M15；std0.15→0.2 | 1,759,137/u614 | start0 mean282/max920 | 短期高方差 |
| A02 terminal50 | A01；terminal10→50 | 1,803,288/u627 | start0 mean308/max778 | 稍升 |
| A03 lane1 | A02；lane penalty0→1 | 2,000,854/u650 | 6 route_complete；start0 mean358/max881；有效curr84 | 达2M但未通过start0验收 |
| A04 replay2+std0.1 | A03；replay10→2、std0.2→0.1 | 2,508,185/u684 | 17 route_complete；start0 mean489/max1065；有效curr118 | 更多 start0 覆盖，但仍未稳定完成全路线 |
| A05 terminal500+epochs3 | A04 内部2.205M派生；terminal50→500、epochs7→3 | 2,713,969/u697 | 50 route_complete；start0 mean475/max1065；有效curr184 | route_complete 多来自后段课程；重惩罚且未正式验收 |
| A06 replay1+terminal500 | A04 2.508M派生；replay2→1、terminal50→500 | 2,561,091/u686（日志还有partial） | start0 mean约496/max1018 | 未完成目标3M，未正式验收 |
| A07 speedmargin5+terminal100+epochs3 | M15；replay2、speed penalty5、terminal100、epochs3 | 1,805,008/u612 | start0 mean444/max908 | 同时改动过多，因果不可分 |

## 12. 统一 2.112M 源的 long-range 对照

统一源为 M19 的 `milestone-steps-2100000.pt`：episode6580/timestep2112041/update658，SHA `9bec3d0c...f5d`，LR5e-6、std0.15、replay30、有效curr96、82个策略/优化器张量有限、buffer空。

| 节点 | 从统一源的改变 | 安全终点 | start0 证据 | 普通回合 / route_complete | 结论 |
|---|---|---:|---|---|---|
| L01 actionstd01-only | 仅 std0.15→0.1；curr96/replay30保持 | 2,167,437/ep6620/u662 | mean485.25/max881 | 3 route_complete | 未达到预设 median/max 稳定门槛 |
| L02 curr200+replay10+std0.1 | curr96→200、replay30→10、std0.15→0.1 | 2,151,795/ep6610/u661 | 约131/216/437/130/1019，mean386.6、median216 | ordinary max746；1 route_complete | `FAILED`，同时改三项，只作组合筛选 |
| L03 curr200-only | **仅 curr96→200**；std0.15/replay30保持 | 2,162,973/ep6630/u663 | 436/180/674/1000；mean572.5、median555、max1000 | ordinary max685；2 route_complete；有效curr204 | `PASSED_SHORT`，当前综合最佳安全源，SHA `3c460e09...5c7` |
| L04 ppoepochs3-only | 仅 epochs7→3 | 2,155,482/ep6620/u662 | mean370.3/max580 | 2 route_complete | 不如 L03；已安全停止，禁止原样续训 |
| L05 L03 同参延长 | 参数不变 | 2,206,497/ep6660/u666 | 新135/400/49/234；mean204.5、median184.5 | ordinary max1135；2 route_complete | `FAILED_EXTENSION`，说明 L03 提升不稳定 |
| L06 L01 同参延长 | 参数不变 | 2,258,010/ep6690/u669 | 本段 mean393.7/max1009 | 4 route_complete | 仍高方差，未优于 L03 短窗口 |

## 13. 已撤销的 stratified 独立分支（不属于原工作树）

源为 L03，代码 commit `fdc210457`，固定每 update：3个 start0、3个覆盖全路线的 history、4个当前 frontier。它不是在原工作树直接修改，也不是原 2M 主线。

| 安全进度 | 证据 | 状态 |
|---|---|---|
| update664 / ep6640 / step2,176,248 | timestep 占比：start0 40.24%、history 19.70%、frontier 40.06%；ratio 0.9197–1.0958 | 第1 update 完整 |
| update665 / ep6650 / step2,195,002 | start0 32.13%、history 20.77%、frontier 47.10%；有1个 history 起点 route_complete | 第2 update 完整，latest安全 |
| ep6651–6656 | 第3 update 尚未凑满10回合时收到停止；最后在 wait_for_tick 处 KeyboardInterrupt，随后 driver 报 transition None | 非安全 partial，不纳入策略 checkpoint |

工作树已移除，分支和输出只读保留；原工作树没有合并该代码。

## 14. 其他历史独立参数/奖励候选（不属于当前效果主线）

这些运行主要从早期 progress-v2 的约70k best 分叉，或者从 RANDOM 启动。它们证明历史上确实频繁修改过代码/参数，但没有成为当前 v6 主线祖先。

| 节点组 | 变化 | 结果摘要 | 判断 |
|---|---|---|---|
| progress-v2 RANDOM | commit397491；在 driving reward 中提高 waypoint progress 权重 | 到107,703/ep186，max delta53 | 形成早期 best，但不是 v6 主线 |
| progress-v2 resume103k→500k | 同参续跑 | 到254,764，max delta56 | 无明显增长 |
| actionstd0.3 RANDOM | std0.2→0.3 | 到133,222，max delta18 | 失败 |
| stdswitch100k | 103k latest 后把切换点改100k | 到230,692，max delta56 | 无突破 |
| actionstd0.15 from70k best | 后续std0.15 | 到153,679，max delta50 | 无突破 |
| epochs3+std0.15 | PPO epochs7→3，std0.15 | 到157,695，max delta48 | 无突破 |
| std0.3 candidate | std0.3、epochs3 | 到164,018，max delta54 | 无突破 |
| update5+std0.22 | episodes/update10→5，std0.22 | 到163,838，max delta54 | 改算法批次，未改善 |
| update5 anneal0.1 | 上一节点 best 后 std0.22→0.1 | 到137,767，max delta46 | 早停/退化 |
| gamma0.999 | gamma0.99→0.999，epochs3 | 到205,335，max delta53 | 无突破 |
| clip0.3 | clip0.2→0.3，沿用 gamma0.999 | 到308,384，max delta53 | 无突破 |
| progress-v3/v4/v5 RANDOM | 多次重平衡 progress/terminal/offroad reward 的代码 commit | v3 max17；v4 max18；v5 max18 | 全部失败 |
| signed lane0.1/0.5 | 奖励中加入 signed lane shaping，epochs3/std0.15 | max48/49；0.5续跑到312,037 max51 | 无突破 |
| heading additive | heading reward 改为 additive | 到211,054 max48 | 无突破 |
| cost-only lane/heading | 直接惩罚 lane+heading | 到207,060 max47 | 无突破 |
| paper reward semantics | 调整 speed/heading reward 代码 | RANDOM到300,908，200 collision、max19 | 失败 |

## 15. 可以供你判断的回退候选（仅列证据，不自动选择）

| 候选 | 为什么值得回看 | 风险 / 不足 |
|---|---|---|
| R1 `700,204` / M03 | 第一个完整长训且参数简单：progress5、replay0、std0.2、LR1e-4；能清楚重做后续采样策略 | 已出现 start2800 灾难性遗忘；前段覆盖不足 |
| R2 `1,097,357` / M14 | LR已经降到5e-6，buffer空；是调高std0.15前的干净对照 | start0 约44 delta，策略尚未恢复 |
| R3 `1,737,149` / M15 | 经过长时间 std0.15 恢复，已有11个 curriculum route_complete 和 start0 max1002；是所有短候选共同源 | start0均值仅约205，高方差 |
| R4 `2,112,041` / L统一源 | 同时支持四个隔离 long-range 对照；checkpoint SHA、82张量有限、buffer空证据最完整 | 仍有遗忘；有效curr96已受历史 route_complete 改变 |
| R5 `2,162,973` / L03 | 当前短窗口综合最好：start0 median555/max1000；SHA `3c460e09...5c7` | 同参延长明确退化，因此不能假设继续训会改善 |
| R6 `2,000,854` / A03 | 已达到2M，lane1/terminal50/std0.2/replay10；6 route_complete | 参数较重，且后续并未通过 start0 全路线 |

## 16. 最终回答“训练流程是否改过代码或参数”

### 16.1 证据目录索引

为避免大表中的别名掩盖证据位置，下面给出主线和关键分支的精确目录。共同前缀为：

`/root/autodl-tmp/carla-repro/runs/paper-protocol-camera-curriculum-fix-v1/ppo/`

| 别名 | 前缀后的精确目录 |
|---|---|
| M00 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-100k-v1` |
| M01 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-resume100k-to150k-v1` |
| M02 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-resume150k-to300k-v1` |
| M03 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-resume300k-to700k-v1` |
| M04 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay5-bootstrap700k-to700k-v1` |
| M05 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay5-resume700k-to2m-v1` |
| M06 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay25-resume780k-to2m-v1` |
| M07 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay25-actionstd03-resume810k-to2m-v1` |
| M08 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay50-actionstd03-resume834k-to2m-v1` |
| M09 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay50-actionstd03-curr20-resume846k-to2m-v1` |
| M10 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay50-actionstd03-curr10-resume922k-to2m-v1` |
| M11 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay50-actionstd01-lr1e5-curr10-resume1002k-to2m-v1` |
| M12 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay50-actionstd01-lr1e5-curr50-resume1004k-to2m-v1` |
| M13 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay10-actionstd01-lr1e5-curr50-resume1024k-to2m-v1` |
| M14 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay10-actionstd01-lr5e6-curr50-resume1047k-to2m-v1` |
| M15 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay10-actionstd015-lr5e6-curr50-resume1097k-to2m-v1` |
| M16/B08 | `diagnostics/town07-short30-candidate-replay30-heading0-curr72-resume1737149-v1` |
| M17 | `diagnostics/town07-replay30-heading0-curr72-resume1753k-to1850k-v1` |
| M18 | `diagnostics/town07-replay30-heading0-curr72-resume1858k-to2000k-v1` |
| M19 | `diagnostics/town07-replay30-heading0-curr72-resume2004k-to2200k-v1` |
| B01 | `diagnostics/town07-short30-candidate-a-curr10-only-resume1737149-v1` |
| B02 | `diagnostics/town07-short30-candidate-actionstd03-curr72-resume1737149-v1` |
| B03 | `diagnostics/town07-short30-candidate-heading025-curr72-resume1737149-v1` |
| B04 | `diagnostics/town07-short30-candidate-heading05-curr72-resume1737149-v1` |
| B05 | `diagnostics/town07-short30-candidate-heading10-curr72-resume1737149-v1` |
| B06 | `diagnostics/town07-short30-candidate-lane025-curr72-resume1737149-v1` |
| B07 | `diagnostics/town07-short30-candidate-lr1e5-curr72-resume1737149-v1` |
| B09 | `diagnostics/town07-short30-candidate-terminal50-curr72-resume1737149-v1` |
| A01 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay10-actionstd02-lr5e6-curr50-resume1737k-to2m-v1` |
| A02 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay10-actionstd02-lr5e6-terminal50-curr50-resume1759k-to2m-v1` |
| A03 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay10-actionstd02-lr5e6-terminal50-lane1-curr50-resume1803k-to2m-v1` |
| A04 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay2-actionstd01-lr5e6-terminal50-lane1-curr50-resume2000k-to2500k-v1` |
| A05 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay2-actionstd01-lr5e6-terminal500-lane1-curr50-ppoepochs3-resume2205k-to2700k-v1` |
| A06 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay1-actionstd01-lr5e6-terminal500-lane1-curr50-resume2508k-to3000k-v1` |
| A07 | `diagnostics/town07-paper-params-temporal-v6-signednav-normspeed-progress5-replay2-actionstd015-lr5e6-terminal100-speedmargin5-lane0-curr50-ppoepochs3-resume1737k-to2200k-v1` |
| L01 | `diagnostics/town07-longrange-actionstd01-only-curr96-replay30-resume2112k-to2160k-v1` |
| L02 | `diagnostics/town07-longrange-curr200-replay10-actionstd01-resume2112k-to2160k-v1` |
| L03 | `diagnostics/town07-longrange-curr200-only-replay30-actionstd015-resume2112k-to2160k-v1` |
| L04 | `diagnostics/town07-longrange-ppoepochs3-only-curr96-replay30-actionstd015-resume2112k-to2160k-v1` |
| L05 | `diagnostics/town07-longrange-curr200-only-replay30-actionstd015-resume2163k-to2250k-v1` |
| L06 | `diagnostics/town07-longrange-actionstd01-only-curr102-replay30-resume2167k-to2250k-v1` |

早期 strict 2M 链共同前缀为 `/root/autodl-tmp/carla-repro/runs/paper-protocol/ppo/`，对应 `short-tests/town07-10k-formalvae-seed0-v1`、`short-tests/town07-50k-resume-from10k-seed0-v1`、`burn-in/town07-target700k-from50k-seed0-v1`、`formal/town07-2m-chain-seed0-v1`、`formal/town07-2m-resume-after-pause-v1`。

---

**改过，而且改得很多。** 可以精确确认的至少包括：

- 代码：路线协议、相机 BGRA→RGB/布局、VAE 输入归一化、动作 covariance 语义、强 checkpoint、恢复契约、五维状态字段、signed distance、normalized speed、heading 来源、严格 post-action 时序、progress reward、route-start replay、终止原因、可选 speed/lane/heading penalty、可配置 PPO epochs。
- 参数：progress `0/1/5/10`，replay `0/1/2/5/10/25/30/50`，action_std `0.1/0.15/0.2/0.22/0.3`，LR `1e-4/5e-5/1e-5/5e-6`，terminal penalty `10/30/50/100/500`，curriculum spacing `10/20/50/100/200`，PPO epochs `7/3`，gamma `0.99/0.999`，clip `0.2/0.3`，episodes/update `10/5`，以及 lane/heading/speed shaping。
- 恢复语义：既有完整 resume，也有改 checkpoint 不变量的派生 resume，还有只继承 policy 的 initial-policy bootstrap。

因此，任何后续回退都必须同时指定“checkpoint + 当时代码语义 + 当时参数 + 恢复方式”，不能只说“退回 2M”或“退回某个 latest.pt”。本审计到此停止，等待用户选择回退点或要求对某两个候选做更细的逐 tensor / 逐 update 比较。
