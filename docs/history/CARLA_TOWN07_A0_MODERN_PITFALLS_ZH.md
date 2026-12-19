> 历史记录 · 已脱敏。运行状态与方法描述以当时版本为准。评估口径与更正见 [当前说明](../../README.md)。

# CARLA Town07 A0-modern 复现注意事项：历史踩坑复盘与防重犯清单

> 2026-10-05。供新对话执行 [A0-modern 工作流](CARLA_TOWN07_A0_MODERN_EXECUTION_WORKFLOW_ZH.md) 时逐门核对。这里的“历史”主要来自 [训练谱系审计](TOWN07_TRAINING_LINEAGE_AUDIT_ZH.md)、[长程方向复盘](LONG_RANGE_DIRECTION_REVIEW_ZH.md)、[现代环境交接](CARLA_TOWN07_MODERN_A0_HANDOFF_ZH.md) 和 [旧基线交接](CARLA_TOWN07_BASELINE_HANDOFF_ZH.md)。远端旧实例已丢失，以下数值是历史证据，不代表新服务器现状。新目标是 CARLA 0.9.16 环境下重新训练的内部 A0，不是作者论文或旧 L03 的逐字节复跑；不要求三圈通过。

## 先看这六条“禁止直接跳过”的红线

1. **未锁定源码、相机/时序/状态契约，不跑长训。** 旧 strict 2M 跑到 2,014,276 step 后最大完成率只有约 1.48%，后来发现相机和导航协议问题；安装成功不等于输入正确。
2. **未做独立备份并验证恢复，不把唯一权重留在云盘。** 旧最佳 PPO、对应 VAE 与运行时 dirty worktree 已无法恢复；视频和 ZIP 不能替代 checkpoint/源码。
3. **不要把旧最终参数当作新随机起点。** 旧 2.163M 策略经历多次代码、奖励、课程和参数变化；`LR=5e-6/std=0.15/replay=30/curr=200` 是晚期状态，不是从 0 step 的配方。
4. **短窗口漂亮不等于策略稳定。** L03 的 start0 新回合 `436/180/674/1000`，但同参延长后变成 `135/400/49/234`。训练中课程起点的 `route_complete` 也不等于 start0 成功率。
5. **测试集不能用来挑 checkpoint；录像不能算统计回合。** 旧 924 waypoint 视频是单次 start0、actor mean、最终 `offroad` 的定性展示，不是新 A0 的验收线。
6. **现代 CARLA 是新实验变量。** CARLA 0.9.16/Python 3.10/Torch 2.5.1 的兼容与动力学必须重新实测；不能拿 0.9.8 的旧 smoke、旧 wheel 或 README 当已通过证明。

## A. 环境、来源和资产：开工前最容易返工的坑

| 编号与历史教训 | 证据等级、曾发生什么 | 新对话必须执行的防线；失败处置 |
|---|---|---|
| A01 混用论文旧栈与现代栈 | **已确认冲突。** 旧 README/`requirements.txt` 写 CARLA 0.9.8、Python 3.7、NumPy 1.21.1；本次用户明确选 CARLA 0.9.16、Python 3.10.22、Torch 2.5.1+cu124、NumPy 1.26.4。 | 环境 manifest 固定 server/client、解释器、Torch/CUDA、NumPy、GPU/驱动和 `pip freeze`。旧依赖文件逐项审查，不能直接 `poetry update` 或把旧平台 wheel 强装到 Linux。核心版本有变化就重做端到端 smoke。 |
| A02 目录名或 import 成功被当作 CARLA 可用 | **历史有启动/路径故障。** 严格论文轨 smoke v1 因错误 egg 路径无训练回合；Town07 需 Additional Maps。 | 检查实际 CARLA server/client 版本、Town07 加载、相机真实 RGB 帧、控制一步后的新观测。保留第一份完整启动日志；失败时先查包/egg/API/地图/端口，不动 PPO 参数。 |
| A03 本地代码并非完整旧工作树 | **已确认。** 旧最佳运行在 HEAD 之外还有未提交 v4 改动；本地 `.codex_temporal_fix_v1` 的 observation/temporal semantics 与最终运行时 v2 不同，本地项目根目录也没有可用 Git HEAD。 | 新建隔离源码仓库，建立“每个代码文件来自哪份快照/补丁”的表和首个 commit；对相机、时序、导航、奖励、终止、checkpoint 逐函数比对并测试。缺证据时标 `RECONSTRUCTED`，不能声称恢复旧代码。 |
| A04 把旧权重、作者权重和候选 VAE 混为一谈 | **已确认资产缺口。** 旧 L03 PPO、配套 SHA `e4235d63…3525` VAE 不在本地；`preTrained_models` 是作者权重，本地其他 VAE 候选不等于旧权重。 | 每个候选记录来源、完整 SHA、结构、latent 95、输入预处理和验证集表现；合格才复用，否则重训。PPO 必须随机初始化，不从作者策略或 smoke checkpoint 偷偷 warm-start。 |
| A05 只留云盘，最终无法恢复 | **已发生。** 旧云实例丢失后，最佳 checkpoint、dirty 源码和 VAE 无法重建；本地只有历史视频/资料和不完整 ZIP。 | 长训前先测试“数据盘外”备份：源码 commit/patch、route、VAE、PPO 完整 checkpoint、manifest、日志、评估原始表、环境锁各有 SHA。首个安全 update 后立即备份一次，按里程碑重复，最好做隔离 restore smoke；备份没验 SHA 不算完成。 |
| A06 过期 SSH、路径、磁盘快照被当成当前事实 | **已确认易漂移。** 旧 `:PORT` 曾连接拒绝；现代交接记录 `:PORT`、约 14 GB 空余只是 2026-10-05 历史快照。 | 只尝试当前用户授权的 `:PORT`，先 `hostname/date/findmnt/df/nvidia-smi/pgrep`；不猜旧端口、不扫描。目录/进程存在与否重新核；容量不足先解决持久备份/扩容，不边训练边赌。 |
| A07 PowerShell→SSH→Bash→Python 多重转义 | **操作经验风险。** `$()`、反引号、引号在本机 PowerShell 和远端 Bash 可能先执行或变形，导致命令与预期不同。 | 命令注明“直接在 SSH 终端执行”或“PowerShell-safe”；复杂逻辑存成受审查的远端脚本，不拼多层 `python -c`；执行前回显非敏感参数与实际解释器，不打印私钥。 |
| A08误动已有 CARLA/Xvfb/screen | **运行风险。** 现代环境曾用 Xvfb `:99` 和 RPC 2000；服务进程可能已有其他任务。 | 先按 PID、命令行、端口和日志确认归属；只停止本任务启动的进程。训练/评估/录像串行；启动后给用户单行 SSH 进度命令。 |

## B. 相机、时序和状态：最昂贵的训练前契约

| 编号与历史教训 | 证据等级、曾发生什么 | 新对话必须执行的防线；失败处置 |
|---|---|---|
| B01 BGRA/RGB、HWC/CHW、`/255` 错位 | **已证实影响训练。** 相机修复 `3426bf583` 正确处理 CARLA BGRA→RGB HWC、VAE float32 CHW/255；之前的 2M 与修复后实验不能直接横比。 | 固定像素级单测：已知 BGRA 四通道样本的预期 RGB、shape、dtype、数值范围；实机截帧保存并人工查看颜色、方向、非黑屏；VAE 入口断言 shape/range/channel。 |
| B02 观测来自上一动作之前的帧 | **已证实为关键方向。** 旧 temporal-v4 的 100k max delta59，继续到 max117；signed navigation 后 max171。最终 v4 语义包括 latest-only camera、确认新 world tick、严格 post-action frame、post-frame state/reward。 | 给每个 sensor frame、world tick、动作和状态打 frame/timestamp，断言动作后消费新帧且状态/奖励同一时间语义。CARLA 0.9.16 不自动等价旧异步实现；先做小规模可重复时序 trace，再训练。不能靠人为 sleep 代替契约。 |
| B03 五维外部状态符号和量纲错 | **已证实代码多次变更。** raw speed→normalized speed、unsigned→signed lateral distance、heading 来源由速度向量改车辆朝向；单独改速度不一定有效，组合语义影响明显。 | 对直路、左/右偏离、朝左/右转的合成场景做符号/范围/单位测试；manifest 精确写五维顺序。保存一段真实轨迹状态值，查 NaN/饱和；不能仅写“5D state”。 |
| B04 latent “eval() 就确定性”误解 | **已测量。** 原 VAE 在 eval 仍 `z=mu+sigma·epsilon`；20 图×64 次，同图使 actor mean steer std≈0.414，而图间 mu-action std≈0.170。 | manifest 明示 sampled-z 或 mu；训练/选模/正式测试/视频分别写模式和 RNG。静态同图重复编码、动作方差测试必做。若换 mu，视作**新状态协议**，不能悄悄使用旧 checkpoint 并称同一 A0。 |
| B05 把 `action_std` 当作全部探索噪声 | **已证实不成立。** 外层动作噪声降低并不消除 VAE 采样引起的策略均值抖动。历史修过 covariance 语义：`cov_var=action_std²`，刷新 schedule 后实际采样方差也要更新。 | 单测经验动作标准差是否接近配置值，验证 schedule 更新后 policy/old_policy 都同步；单独记录 latent 诱发和 actor 外层噪声。不要再只靠调 0.1/0.15/0.2 治疗状态随机性。 |
| B06 现代 CARLA API/动力学等价假设 | **待新环境实测，不是已确认故障。** 0.9.8 与 0.9.16 可能改变地图资源、传感器时序、交通/物理、Python API 和控制频率。 | 将相机位姿/FOV/resolution/sensor tick、world settings、物理 FPS、车辆 blueprint、动作缩放写清；做短轨迹和帧时序 trace。发现差异先记录为新 A0-modern 协议，不能宣称旧 A0 的直接比较。 |

## C. 路线、训练分布与奖励：防止“看似进步，实则换题”

| 编号与历史教训 | 证据等级、曾发生什么 | 新对话必须执行的防线；失败处置 |
|---|---|---|
| C01 750m 作者路线和 1149m 闭环混用 | **已量测。** 作者原 751 点/约754.257m；本地闭环 1150 点/约1149.518m，前 751 点一致，追加 399 点；三圈长度相差约52.4%。论文“三圈”和作者代码终点还互有冲突。 | A0-modern 预先只锁一个主路线及 SHA、point/长度、终点判据；另一条仅标独立诊断/压力测试。`delta waypoint` 必须带起点，不能当 start0 总完成率。用户不要求三圈，不能拿它作准入门槛。 |
| C02 `history/frontier/start0` 名称被误解 | **已确认代码语义。** 旧 `replay30` 不是旧数据 replay，而是每 30 回合用当前策略从 start0 在线采样；frontier 是当前课程前沿起点，history 是已覆盖路段抽样，仅在撤销的 stratified 分支出现。 | manifest 和每回合日志写 `start_type/start_index/current_frontier`；逐 update 统计 episode 数和 timestep 占比。不要把历史轨迹复用说成 on-policy，也不要以普通 frontier 回合替代 start0 指标。 |
| C03 episode 数固定不代表 PPO 样本平衡 | **已测量。** 12 次 update 中 7 次无 start0；有 start0 时 timestep 占比 9.6%–72.8%；单条长回合可占 68.3%–72.8%。 | 每个 update 记录各起点类别/每 episode 的样本比例、loss 权重、reward 和长度。若方法要改为分层或 episode 等权，先定义为新协议并隔离对照；不要静默把历史算法结构搬进 A0-modern。 |
| C04 课程完成造成参数隐性漂移 | **已确认。** 旧 `checkpoint_frequency`/课程 spacing 在 route_complete 后自动 `+2`；命令 curr200 可在 checkpoint 中成为有效 curr204。 | 每次启动与恢复同时记录“命令参数”和“运行时有效课程状态”；恢复时从 checkpoint 校验，不只看 CLI/manifest。课程变更前明确是否意图延续旧状态。 |
| C05 大 shaping reward 掩盖驾驶能力 | **历史估算。** progress scale5 占 episodic return 约65.4%–78.3%；不同奖励定义下累计 reward 不可直接横比。 | 分项记录 progress、lane/heading/speed、terminal 回报；评价主指标以 start0 路程/安全/终止为主，reward 次要。若更改 shaping，另开版本，不拿新旧 reward 数字直接证明提升。 |
| C06 只调频率、噪声、epochs，忽略结构原因 | **有短候选证据。** curr200 短期变好但延长遗忘；action_std0.1 未消除 latent 噪声；epochs3 限制 ratio 却未解决 start0。 | 先通过 B01–B05 和 C02–C05 的机制检查。新方案若要改 VAE、PPO 更新或奖励，明确研究假设、唯一变量和固定验证集；不再串联一堆短候选当作同一次训练。 |
| C07 路口状态别名被过早或过晚处理 | **仍是待检假设。** 旧状态没有路线进度/turn command/记忆；某些路口可能无法仅靠当前图像与五维状态辨识。 | 先排除相机/latent/训练分布问题。若相同路口重复失败，保存帧、状态、期望路线、动作与地图位置；再考虑最小前视路线命令，最后才考虑 GRU/LSTM。此类修改属于新方法，不悄悄混入 A0。 |

## D. 训练恢复、评估和科研表述：避免“产物存在但结论不成立”

| 编号与历史教训 | 证据等级、曾发生什么 | 新对话必须执行的防线；失败处置 |
|---|---|---|
| D01 `--resume`、派生 checkpoint、`--initial-policy` 混说 | **谱系已确认。** 旧主线三种继承方式并存；只继承策略的 bootstrap 会重建计数/课程，不是完整连续训练。 | 每个 run manifest 写 parent 文件 SHA、继承字段、重置字段；完整 resume 校验 policy、old_policy、optimizer、RNG、计数、action std 和课程；策略 warm start 单独标识，不能写 `protocol_changes=none`。 |
| D02 断在 update 中间，用 partial episode 恢复 | **已出现。** 旧 S04 中断后回合331–336没形成安全 update；撤销 stratified 第三次 update 在 ep6651–6656 中断，随后有 transition None。 | 只从完整 update 边界且 buffer 全空的安全 latest 恢复；逐 tensor finite，校验 checkpoint SHA 与 loader。首个错误日志保留，不覆盖失败目录；无安全 latest 则新目录随机重启。 |
| D03 只看 log，不看 checkpoint 实际状态 | **审计经验。** 日志末尾可能比 latest 多若干未完成回合；manifest 命令 curr 与有效 curr/LR/std 也可不同。 | 以 latest 中的 episode/timestep/update、optimizer LR、action std、environment state 为安全终点，辅以日志说明 partial；不可拿末行日志作为可恢复模型里程碑。 |
| D04 多次修改仍称一次 0→2M 同参训练 | **谱系已证实。** 效果主线经历相机、时序、导航、奖励、课程、replay、LR、std、惩罚与 PPO epochs 修改，早期 strict 2M 是另一条祖先链。 | 新 A0 采用**预注册的单一训练协议**；诊断或改参放隔离输出/版本，记录 parent 和 diff。论文方法段只描述最终新实验实际协议，不把旧多阶段试错改写为一次训练。 |
| D05 从课程起点 route_complete 推断 start0 能开完全程 | **已证实推断错误。** 旧训练有 route_complete，但多从中后段起步；最佳短窗口仍没有正式 start0 全程成功证据。 | 区分 `route_complete_from_curriculum` 与 `start0_complete`；正式测试固定 start0、记录 seed/起点/路线 SHA/动作语义。用户不要求满三圈，但必须如实报告未完成的距离和失败原因。 |
| D06 在 test 上挑最大 waypoint 或视频好看的 checkpoint | **历史存在选择偏差风险。** 旧 L03 是短窗口综合最佳，延长会退化；单次视频不是稳定评估。 | 训练前冻结 validation checkpoint 选择公式与 test seeds，测试前不查看 test 表现来择优。报告每个 seed/episode 的均值、方差、终止分布及最差案例；若仅单 seed/少回合，标探索性。 |
| D07 “deterministic mean action”误写为全系统确定性 | **已证实。** 视频 actor 取 mean，但 VAE 仍 sampled-z，因此同一画面仍可能产生不同 steer。 | 视频/测试 manifest 分别标 actor mean 或 stochastic、VAE sample 或 mu、随机 seed 和环境 seed。视频只作定性展示；检查 GIF 帧数、尺寸、首中尾非黑屏/非冻结和 SHA。 |
| D08 安装、smoke、视频成功被写成 baseline 成功 | **状态口径教训。** 单次旧视频 4,222 steps、924 waypoint、26.8% 完成、offroad；它不能给出新 A0 的稳定性或统计成功率。 | 按工作流状态逐门升级；只有新训练 checkpoint、预定验证选模、独立测试原始表、可恢复备份齐全才冻结 A0-modern。历史视频/指标标 `HISTORICAL_ONLY`，不得混入新论文结果表。 |

## E. 新对话启动与故障处置的最短清单

逐项打勾后才允许正式长训；每项必须有文件或命令输出，而非口头“应该没问题”。

- [ ] 唯一授权 SSH 端点重验；服务器/GPU/磁盘/已有进程和 CARLA 归属已记录。
- [ ] CARLA 0.9.16 + Town07 Additional Maps、Python 3.10.22、Torch 2.5.1+cu124、NumPy 1.26.4 的**实际**版本和 GPU 前向已验；环境导出已保存。
- [ ] 新源码 commit、来源映射、必要 dirty patch 的重建说明已完成；原目录、`preTrained_models`、旧 runs 只读。
- [ ] 路线、图像 split、候选 VAE 的 SHA/质量已重核；选中的 VAE 权重、latent 模式和图像预处理已冻结。
- [ ] 相机像素、post-action frame/world tick、五维状态、动作 std/协方差、奖励/终止、课程和 checkpoint 的单测及 CARLA 实机 smoke 已通过。
- [ ] 训练协议写明预算、seed、超参日程、起点分布、validation/test 分离、选模公式、正式指标；用户确认重大选择。
- [ ] 完整 update smoke 的 buffer 全空、张量有限、optimizer/RNG/课程恢复正确；与正式 runs 分目录。
- [ ] 磁盘容量及数据盘外备份足够；首个安全 checkpoint 能下载并核 SHA，最好能隔离加载。
- [ ] 训练、评估、录像串行；启动时给用户能直接在 SSH 终端执行的进度命令。

任何一项失败：先保存**首个完整日志**与当前配置/源码 SHA，判定是来源、依赖/ABI、CARLA API、传感器时序、数据、CUDA、资源还是算法问题；只改一个可验证原因，跑最小失败测试和已过门槛回归。严禁用“换个参数再跑一轮长训”掩盖工程缺陷。若更改观测、VAE、路线、奖励、PPO 更新或评估定义，建立新的协议版本和新目录，不把旧 checkpoint 当同协议完整续训。

## 资料优先级与证据边界

1. 新实验的 commit、配置、原始日志、checkpoint/哈希和逐回合指标，高于任何历史口头总结。
2. 旧训练节点/改动以 `TOWN07_TRAINING_LINEAGE_AUDIT_ZH.md` 的 manifest、checkpoint 和审计表为准；但旧 v4 dirty patch 没有逐节点文件 SHA，**不能**证明每个节点字节级代码相同。
3. VAE 噪声、PPO 分布和路线长度的量测来自 `LONG_RANGE_DIRECTION_REVIEW_ZH.md`，是旧 CARLA 0.9.8/旧 checkpoint 的机制证据；它提示新实验要查什么，不预言 CARLA 0.9.16 的新数值。
4. 现代环境、资产缺失和端点来自交接快照，均需重新核验；任何旧端口、旧路径和旧容量不是当前事实。
5. 论文写作中应称“现代 CARLA 环境重新构建并训练的内部 VAE-PPO 基线 A0-modern”；不能称“恢复旧 L03”“严格复现作者论文”或用一次视频证明稳定驾驶。
