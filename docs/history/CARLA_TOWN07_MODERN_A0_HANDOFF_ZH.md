> 历史记录 · 已脱敏。运行状态与方法描述以当时版本为准。评估口径与更正见 [当前说明](../../README.md)。

# CARLA Town07：现代环境下重建论文内部基线 A0 交接文档

> 更新日期：2026-10-05  
> 状态：`OLD_A0_UNRECOVERABLE / MODERN_A0_NOT_TRAINED`  
> 用途：交给新的 Codex 对话继续建立一个可复现、可审计的 Town07 内部基线，并为后续消融实验提供固定对照。  
> 本文件优先于旧版复跑指令。它不授权把新实验称作旧 checkpoint 复跑，也不要求完成原论文三圈。

## 1. 任务结论和边界

用户已明确确认：旧云端数据找不回来。历史最佳 L03 PPO checkpoint、承载关键未提交代码语义的 dirty worktree、对应旧 VAE 权重均无法恢复。因此：

- 旧策略的严格复跑、续训和逐字节重现均不可行；不再尝试从旧实例、旧路径或普通 `preTrained_models` 猜测替代物。
- 旧 A0 的历史记录仍可作为过程档案：旧 checkpoint SHA `3c460e096789125107a060bdf5dcfdd4e6c017ac917a95b398547cdea737d5c7`；首次展示视频为 seed 0、start0、4,222 steps、waypoint 924、route completion 26.80%、reward 6743.0736、`offroad`。这些数值不是新实验结果、验收线或可复现保证。
- 新工作应命名为 `A0-modern`（论文正式命名可在用户确认后调整），明确它是从可恢复本地资产重新构建的新内部基线，不是 `L03` 原样恢复，也不是严格复现作者论文最终指标。
- 当前目标是建立稳定、能和未来创新方法公平比较的实验平台；Town07 全路线/三圈完成不是准入条件。禁止把单次演示包装成成功率或收敛证据。
- 当前请求是制定交接计划；除非用户在后续对话明确要求执行且前置 gate 通过，本文件本身不代表已经启动训练。

## 2. 下一对话的启动提示

将以下内容复制到新对话：

```text
请先完整阅读 CARLA_TOWN07_MODERN_A0_HANDOFF_ZH.md、CARLA_TOWN07_A0_V2_RETRAIN_HANDOFF_ZH.md、TOWN07_TRAINING_LINEAGE_AUDIT_ZH.md 和 LONG_RANGE_DIRECTION_REVIEW_ZH.md。用户已确认旧云端数据不可恢复，因此不要尝试冒充复跑旧 L03，也不要覆盖任何旧视频、权重、数据或 runs。目标是基于可恢复本地资产，在现代环境重新构建论文内部基线 A0-modern，供后续创新方法作公平对照；不是严格复现作者论文，不以三圈完成为通过门槛。

用户此前选择可以采用较新的环境，不要求锁死作者时代的软件栈。当前可用实例曾经验证为 AutoDL 唯一指定 SSH 端点 TRAINING_HOST（不要尝试任何其他端口/主机）；Ubuntu 22.04.4、RTX 3080 Ti、CARLA 0.9.16 + Town07 Additional Maps、Python 3.10.22、PyTorch 2.5.1+cu124、NumPy 1.26.4，环境目录 /root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124，CARLA 目录 /root/autodl-tmp/carla-thesis/software/CARLA_0.9.16。实例和进程状态可能变化，先只读重验；不要假设仍在线。当前运行时历史检查显示数据盘约 50 GB、约 14 GB 可用，正式训练前先检查容量并解决持久备份方案。

先完成本地资产清点和代码/API 兼容审计，创建独立、有版本记录的新工作目录；原工作区不是 Git 仓库，不要声称它有可用 HEAD，也不要清理或覆盖原文件。验证 route-cycles.json 的哈希、数据集和所有 VAE 候选的结构/输入契约；候选 VAE 不合格才重训。PPO 从随机策略初始化。把相机、VAE latent、状态、动作、奖励、路线、终止条件、训练预算、评估 seeds、checkpoint 选择规则预先写入 manifest。先做不计入正式结果的工程 smoke，再给用户确认正式协议和存储/备份容量；确认后才训练。训练、评估、录像串行；checkpoint、源码、配置和日志定期复制到数据盘之外并校验 SHA。最终冻结 A0-modern，并报告每个 seed/episode 的实际指标、方差、终止分布和局限。

请同时把计划交给 AntiGravity 做只读架构/实验设计审查；AntiGravity 不接触 SSH 私钥，不直接改服务器/权重。Codex 负责落地、测试、训练和产物核验。未收到 AntiGravity 回复时如实标注“未审查”，不要声称已协作完成。每个 gate 的实际证据不足就停在该 gate 报告，不能用安装成功替代端到端验证。
```

## 3. 已核实的状态快照（有时效性，接手时重查）

### 3.1 当前可用的新环境

2026-10-05 最近一次验证记录：

| 项目 | 已验证值 | 说明 |
|---|---|---|
| 唯一授权 SSH 端点 | `TRAINING_HOST` | 用户强调只能连接此端点；不得探测旧端口或其他实例。连接/密钥状态接手时重验。 |
| OS | Ubuntu 22.04.4 | 现代实验环境，不是论文强制发行版。 |
| GPU | NVIDIA RTX 3080 Ti，驱动 580.76.05 | 不是论文报告硬件；论文中如需比较须披露。CUDA 运算曾通过。 |
| CARLA | 0.9.16，含 Town07 Additional Maps | `/root/autodl-tmp/carla-thesis/software/CARLA_0.9.16`；Town07 加载、116 个 spawn points、RGB 相机渲染曾通过。 |
| Python | 3.10.22 | `/root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124`。 |
| PyTorch | 2.5.1+cu124；CUDA 12.4 build | 曾通过 CUDA 运算检查。 |
| NumPy | 1.26.4 | 仅代表最近一次检查。 |
| 数据盘 | `/root/autodl-tmp`，约 50 GB；当时约 14 GB 可用 | 正式训练前重新检查。空间及云盘不等于备份；必须准备数据盘以外副本。 |
| CARLA 显示 | 曾用 Xvfb `:99`，RPC 2000 | 接手先检查现存 server/display，避免重复启动或误停其他进程。 |

不要在文档或论文里把历史快照写成当前仍在线的事实。新的训练环境可以继续采用此现代栈，但应先进行完整兼容性验证并将包版本锁定；若升级任何核心版本，要重新做 smoke 并登记差异。用户早先表示可以选现代环境，后续不应擅自退回 CARLA 0.9.8 / Python 3.7 / PyTorch 1.12，除非用户改变决定。

### 3.2 本地可恢复资产与缺失资产

| 资产 | 状态/已知信息 | 接手动作 |
|---|---|---|
| 本地代码 | 有原项目、多个 `.codex-*` 修复快照和审计资料；项目根目录没有 `.git` 元数据 | 只读比较来源，选定后复制到独立的新 Git 仓库/工作目录并记来源；不能声称恢复了旧 dirty worktree。 |
| Town07 闭环路线 | `tmp/strict-paper/route-cycles.json`，历史 SHA `8bdb63fc818bf4ee96e77afbd4cf4bd7390c6571a275832cee717d06b9502a3f` | 重新算 SHA、解析 waypoint 数、检查 Town/坐标和闭环后冻结。 |
| 相机训练数据 | `autoencoder/dataset/train/class1` 约 12,000 张，`test/class1` 约 2,000 张 | 逐文件清单、解码验证、重复/泄漏检查；不得把文件夹名直接视为有效 split。 |
| VAE | 本地有作者权重及若干候选，但都不是旧 A0 权重；候选需按结构、预处理、latent 维数和质量验证 | 做哈希与架构/输入检查。合格则冻结一个并披露来源；否则使用清洁 split 重新训练。不得冒称 SHA `e4235d63…3525`。 |
| PPO | 指定 L03 checkpoint 不存在；本地 `preTrained_models` 中的作者策略不是它 | A0-modern PPO 必须从随机策略初始化。作者策略仅可单独用于接口 smoke，不可初始化正式 A0。 |
| 首次旧 A0 demo | `reproduction_artifacts/town07_best2163k_start0_mean_video_v1/` | 作为历史演示存档；不得混入新测试指标。 |
| 录像器 | `.codex-tmp/record_best_checkpoint_demo.py`，历史 SHA `beaa5e6…345de2` | 需要按现代 CARLA/Python 重新审计和测试，不保证可直接运行。 |
| 打包副本 | `reproduction/packages/carla-project-local-archive-20260814.zip`，约 572 MB，无 Git 元数据 | 只作为补充来源，不是完整代码/模型备份。 |

正式开工前重新生成全部文件哈希。若路线、数据或所选 VAE 与记录不符，先判断原因并记录，不能静默替换。

## 4. 实验定义与论文口径

### 4.1 命名和可声明范围

建议名称：`A0-modern: VAE-PPO 内部基线（现代 CARLA 运行栈）`。若选择新训 VAE，可在版本名和 manifest 中注明；若沿用已验证候选 VAE，也须注明其确切哈希与来源。

可以声明：基于本项目保留代码/资产重建；在 CARLA 0.9.16 与固定 Town07 协议下训练并评估；为本文后续创新模块提供内部对照。

不可以声明：旧 L03 复跑或恢复、原仓库结果复现、原论文指标复现、达到 SOTA、单次视频证明策略稳定/收敛。CARLA 0.9.16 和新训练源导致结果是新实验，应在论文实验设置中明确。

### 4.2 建议固定协议（具体数值先进入 manifest，审阅后不可中途择优改）

- 地图 Town07；路线优先采用核验后的 `route-cycles.json`，记录路线 SHA、waypoint 数和目标长度。
- 背景交通固定为 0 车辆/0 行人，异步或同步模式须选定并记录；优先延续已验证 A0 相机—控制时序，但不可假定它在 CARLA 0.9.16 自动等价。
- 观测：CARLA BGRA → RGB HWC uint8 → float32 CHW/255；记录分辨率、相机 FOV、挂载位姿与 sensor tick。
- VAE：latent 95 维；明确冻结/训练方案以及 `mu` 或 reparameterized sample 语义。若 sample，固定并记录 latent RNG；不要将“actor deterministic”误写成整个系统确定性。
- 外部状态候选：`throttle, normalized_velocity, previous_steer, signed_normalized_distance, signed_normalized_angle`。实现与单位需测试并冻结。
- 策略动作：明确 actor mean 或 stochastic 评估；若用 mean，说明 actor policy deterministic 而 VAE 是否仍采样。训练 action std、协方差和环境动作缩放必须一致。
- 奖励和终止：固定 progress reward scale、terminal penalty、lane/heading/speed 项、collision/offroad/timeout/stall/route_complete 判据；逐项写进 manifest。
- PPO：记录 gamma、clip、epochs、episodes/update、LR 与 schedule、action std schedule、rollout/update 边界和 RNG/checkpoint 内容。正式训练只能用预先登记的一套参数，不从旧训练末段参数倒推起始设置。
- 路线课程/回放如启用，固定起点分布、spacing、start0 replay 比例；与未来各消融组相同。
- 训练 budget：推荐先规划至多约 2.2M environment steps 的正式上限作为估算参考，实际预算需结合新实例稳定性、存储和 smoke 结果由用户确认；不得把此参考值当成已经批准或已跑完。
- 训练 seed：论文正式比较建议至少 3 个独立 seed；资源紧张时可先做单 seed engineering/exploratory run，清楚标为探索性，不能单 seed 支撑泛化/显著性结论。
- 评估：checkpoint selection 的 validation seeds 与最终 test seeds 分离；建议每个训练 seed 最终至少 10 个 start0 回合，记录逐回合结果。正式训练多 seed 与 10 回合数都须先估时/估盘并经用户确认。
- GIF 仅用于定性展示，不能与指标回合混用；先完成训练，再串行评估/录像。

### 4.3 A0 后续消融锁定原则

A0-modern 冻结后，A1/A2/A3 每次只加入一个明确创新模块；Full 是预先规定的组合。固定地图/路线哈希、VAE 哈希（除非研究变量就是 VAE）、观测和时序语义、训练预算与 seed 集合、交通、评估 action semantics、checkpoint 选择规则、每个 seed 回合数。若某方法改变这些项目，必须显式声明为实验变量，不能仍宣称“其余条件完全相同”。

## 5. 完整阶段计划和停止门

任何阶段失败都保留日志、产物与失败目录；先定位具体门槛，不能自动改参数、替换权重或继续训练来掩盖失败。

| 阶段 | 工作 | 通过条件 / 输出 |
|---|---|---|
| P0 接管和安全 | 确认只连授权的 `:PORT`；只读检查实例、挂载、容量、GPU、进程、环境；核查 CARLA server 已存在还是未启动 | 带时间戳 preflight；确认无人训练/评估重叠；若端点不可达，转为本地工作并向用户报告，不扫描其他地址。 |
| P1 资产盘点 | 对本地代码快照、路线、图像、作者 VAE/候选 VAE、旧 demo 做只读盘点和 SHA；估算上传总量 | `asset_manifest.json`、数据清单和缺失项表；旧 L03 标为不可恢复。 |
| P2 新源码基线 | 选定能够表达旧 A0 核心契约的源码来源；在新目录建 Git 仓库，整理必要代码并逐项审阅，不碰原目录 | 首次 commit、source SHA、依赖锁、差异说明；图像转换/时序/状态/奖励/动作/checkpoint 单元测试通过。 |
| P3 数据与 VAE gate | 校验图片可读、去重和 split；检查所有 VAE 候选权重与模型结构；对固定样本跑重建、latent 范围与输入输出 smoke | 固定 train/validation/test 清单哈希；决定并说明复用哪个 VAE 或重新训练。选定权重不可再暗中更换。 |
| P4 环境端到端 smoke | 固定现代 Python/CARLA/Torch 版本；Town07 加载；camera RGB 帧；单个 action 后拿到新帧/新状态；GPU 前向与 checkpoint save/load | 输出 smoke manifest/log/视频帧；10-episode PPO update 仅在同一 A0 实现 ready 后做。Smoke 不计正式训练成绩。 |
| P5 协议预注册 | 写全训练参数、预算、seed、模型选择标准、最终评估集、容量/备份方案和停止规则 | `A0_MODERN_PROTOCOL.md`/manifest；用户确认后再开始正式训练。未确认时停止，不用“默认”代替重大实验选择。 |
| P6 PPO smoke | 从随机 policy 做至少一个完整 update；检查 buffer 边界、张量 finite、RNG/optimizer 恢复、日志字段和进程退出 | 独立 smoke checkpoint 与恢复证据；和正式输出目录分离。 |
| P7 正式训练 | 按锁定预算/seed 串行训练，不边跑边改协议；每个完整 update 保存安全 checkpoint；训练中不并行跑 CARLA eval | 每 seed manifest、完整 stdout/stderr、metrics、checkpoint SHA；定期做远离数据盘的备份和 SHA 校验。 |
| P8 选模和正式评估 | 按 validation 规则选 checkpoint；训练退出后才跑固定 test seeds，逐回合保存结果；需要视频时另外跑 demo | per-episode JSON/CSV、均值/标准差/终止分布、失败视频/截图；不得用测试集挑 checkpoint。 |
| P9 冻结 A0-modern | 冻结源码 commit、配置、VAE/PPO、route/data 清单、环境锁、评估和备份 | `A0_MODERN_BASELINE_LOCK.md`；至少一份数据盘外的完整可恢复副本，完成校验或隔离恢复 smoke。 |
| P10 创新消融 | 与用户确认创新模块后设计 A1…Full；保持 A0 不变 | 每次只改指定模块，写对照表和相同 seed/budget 协议；报告均值、离散度、失败类型及硬件/软件差异。 |

### 存储与备份风险

最近的远端快照约有 14 GB 可用空间，不足以未经估算就承诺存放 CARLA、数据、环境、日志与多 seed checkpoint。开始上传或训练前，先用 `du`、`df` 精确盘点并估算每个 checkpoint/视频的增长；由用户在云厂商界面扩容或选择持久卷（Codex 不假定拥有云控制台权限）。至少把代码快照、VAE、协议、checkpoint、日志、评估结果同步到数据盘之外的本地目录/备份介质，并复核 SHA。不可只在可回收容器内保存唯一权重。

## 6. AntiGravity 与 Codex 协作方式

AntiGravity 的职责是只读的架构审查和实验设计审查：检查源码来源、相机—动作时序、VAE 复用判据、PPO 参数/公平对照/统计设计，并指出风险与缺失证据。它不拿 SSH 私钥、不直接启动云端进程、不覆盖用户文件、不做训练。

Codex 的职责是本地资产审计、独立工作目录/版本控制、源码改动、单测和 smoke、用户确认后的云端训练/评估、哈希/备份与最终报告。每一轮把清晰的问题和最小必要材料发给 AntiGravity；收到回复后 Codex 核对可验证的技术事实，再决定是否采纳。提示词已发送不等于审查完成；无回复须登记为 `NOT_REVIEWED`。不把密钥、完整连接私密材料或不必要个人信息贴给 AntiGravity。

### 可直接发给 AntiGravity 的审查提示词

```text
请对 CARLA_TOWN07_MODERN_A0_HANDOFF_ZH.md 的 A0-modern 重建方案做只读审查，不要执行代码、连接服务器或修改文件。旧 L03 checkpoint、对应 dirty worktree 和 VAE 已确认无法恢复；新目标是以 CARLA 0.9.16 / Python 3.10 / PyTorch 2.5.1+cu124 为候选现代栈，重建论文内部 VAE-PPO 对照基线，而不是宣称严格复现原论文。请特别审查：(1) 本地候选 VAE 能否安全复用的证据门槛；(2) camera/post-action 时序契约如何测试；(3) PPO 从随机初始化的公平预算、seed、checkpoint 选择与评估设计；(4) 现代 CARLA 和旧代码 API 的兼容风险；(5) 存储与数据盘外备份是否足够。请区分已知证据、假设和待实测项，给出按优先级排列的阻断风险和建议，不要把一次短 smoke 说成策略性能结果。不要请求或接收 SSH 私钥。
```

## 7. 接手后的只读命令和行为约束

远端命令必须由用户授权的 SSH 会话直接执行；先只读，不要打印私钥、不探测其他端口。以下仅是接手核验草案，路径和状态以实际为准：

```bash
hostname
date -Is
findmnt /root/autodl-tmp || true
df -h /root/autodl-tmp
nvidia-smi
pgrep -af 'CarlaUE4|python|train|eval|record' || true
du -sh /root/autodl-tmp/carla-thesis 2>/dev/null || true
/root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124/bin/python -c 'import sys,torch,numpy; print(sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(numpy.__version__)'
```

接手时重新确定 SSH 端点可用性和实例 ID；只尝试用户授权的 `TRAINING_HOST`。本文件没有私钥位置或口令。已有 CARLA `screen`/Xvfb 进程需先通过 PID、命令行和日志归属确认；只有确认是本任务启动的实例后才可关闭。训练、评估、录像严格串行。

## 8. 最终交付要求

1. 带时间戳的服务器/GPU/磁盘/软件版本 preflight 与环境锁文件。
2. 新源码工作目录、commit、source hash、代码来源/改动说明和测试结果。
3. route、图像清单/split、VAE 来源/验证/权重 SHA。
4. 预注册的训练协议、各 seed manifest、训练日志、完整安全 checkpoint 和 SHA。
5. checkpoint 选择规则、每个测试 episode 的原始指标、均值/标准差和终止分布。
6. 录像的清晰标注（定性展示，不冒充统计结果）及帧数/尺寸/哈希/抽帧检查。
7. 数据盘以外备份及其哈希验证；条件允许时做隔离恢复测试。
8. `A0_MODERN_BASELINE_LOCK.md` 与论文可用的准确口径、限制和硬件/软件差异。
9. AntiGravity 是否审阅、审阅意见和采纳情况；若未完成，明确写 `NOT_REVIEWED`。

## 9. 交接给新对话的第一步

先重验本地文件与唯一授权服务器的当前状态，再完成 P1 资产盘点和 P2 源码来源审阅；旧 L03 复跑路线已经终止。不要第一步就启动训练。把发现的材料清单、存储缺口、VAE 候选判定和现代 CARLA API 不兼容点报告给用户，然后锁定协议、预算、备份和 seed 后再进入正式训练。
