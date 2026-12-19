> 历史记录 · 已脱敏。运行状态与方法描述以当时版本为准。评估口径与更正见 [当前说明](../../README.md)。

# CARLA Town07 A0-modern：从接手到跑出内部 baseline 的执行工作流

> 2026-10-05。状态：`WORKFLOW_READY / A0_MODERN_NOT_TRAINED`。本文件是执行路线，不是训练完成报告。以 [现代环境交接文档](CARLA_TOWN07_MODERN_A0_HANDOFF_ZH.md) 为配置来源；旧 [A0-v2 交接文档](CARLA_TOWN07_A0_V2_RETRAIN_HANDOFF_ZH.md) 的 CARLA 0.9.8 / Python 3.7 / Torch 1.12 环境条款不再适用。两份旧审计文档仅作历史证据，不作为新实验结果。

## 0. 任务定义和完成线

目标是在现代软件栈上，利用可恢复本地资产**重新训练** Town07 VAE-PPO，产出可冻结、可评价、可供后续创新方法公平比较的论文内部对照组 `A0-modern`。不恢复或冒充已丢失的旧 L03 PPO checkpoint、旧 dirty worktree 或旧 VAE；不要求原论文三圈，也不声称复现其最终指标。PPO 从随机策略开始。先评估本地 VAE 候选，合格才复用；否则重新训练 VAE。

“跑出 baseline”至少意味着：锁定的源码、环境、路线、VAE 和训练协议可追溯；预定预算完成且安全 checkpoint 可加载；按预注册规则选模；训练结束后对未参与选模的测试集进行逐回合评估，报告进度、成功/终止、奖励、安全指标及离散度；代码、权重、日志和配置有数据盘外备份。**不以任何单次视频、旧历史 924 waypoint 或三圈通行为成功门槛。** 即使结果较弱，也先如实冻结 A0，再由用户决定是否启动新版本；不能边看测试结果边改 A0。

状态只按证据推进：`ASSETS_AUDITED` → `ENV_VERIFIED` → `SMOKE_PASSED` → `PROTOCOL_LOCKED` → `TRAINING` → `TRAINED` → `EVALUATED` → `A0_MODERN_BASELINE_LOCKED`。任一步失败为 `PARTIAL`，记录首个完整错误；外部必要条件无法满足才报 `BLOCKED`。

### 一条主线跑到底：不要把防错清单当成循环调参

本文件后面的检查门只在**首次开工**时集中通过一次；不是每隔几万步重审、重写代码、重新训练。正常执行顺序是：资产/源码一次性整理 → 现代 CARLA 契约单测 → 一次完整 PPO update smoke → 冻结一份配置和训练预算 → 从随机策略正式连续训练 → 按预定规则选 checkpoint → 串行正式评估 → 备份并冻结。训练中只监控进程、磁盘、checkpoint 完整性和指标记录；某个窗口 start0 下降、碰撞多、暂时没有 route_complete，**都不是自动停训或改参的理由**。

故障只有两类处置：工程故障（崩溃、NaN、CARLA 失联、磁盘不足、checkpoint 损坏）保存首个日志并从同一 run 最近安全边界恢复，必要时修复代码后记录版本差异；模型表现不好但训练健康则按原预算跑完，形成真实 A0 结果。一次正式运行结束后再由用户决定是否做 A0-v2；不把结果差伪装成“工程失败”无限重启。

## 1. 锁定环境与安全边界

| 层 | 采用的配置 | 接手时必须复核 |
|---|---|---|
| 唯一已授权端点 | `TRAINING_HOST` | 仅尝试此端点；历史记录不证明实例仍在线。不要试旧端口或扫描主机。SSH 密钥/口令由用户安全提供，不写进仓库或日志。 |
| OS / GPU | 历史快照 Ubuntu 22.04.4 / RTX 3080 Ti / 驱动 580.76.05 | 运行时再次记录 `os-release`、`nvidia-smi`；不同硬件如实披露。 |
| CARLA | 0.9.16 + Town07 Additional Maps，历史路径 `/root/autodl-tmp/carla-thesis/software/CARLA_0.9.16` | 真实加载 Town07、相机采帧和 client/server 版本；不能只靠目录名。 |
| Python | 3.10.22，历史环境 `/root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124` | 实际解释器、包锁和 CARLA Python API 导入。 |
| PyTorch / CUDA / NumPy | 2.5.1+cu124 / CUDA build 12.4 / NumPy 1.26.4 | GPU tensor 前向、checkpoint 读写和环境导出。 |
| CARLA 服务 | 历史 Xvfb `:99`、RPC `2000` | 查 PID、进程归属、端口和日志后决定是否启动；不得误停他人进程。 |
| 存储 | 历史数据盘约 50 GB、余约 14 GB | 重新 `df`/`du`，估算权重、日志和视频增长；没有可核验的数据盘外备份，不启动长训。 |

旧仓库 `requirements.txt` 中的 NumPy 1.21.1 等属于作者旧栈，**不得在现代环境直接无审查执行 `pip install -r requirements.txt` 或 `poetry update`**。由接手者逐项解决现代兼容性，锁定实际成功版本；核心版本变化要重做 smoke。训练、评估、录像严格串行；`preTrained_models`、原本地目录、旧 runs 和旧视频只读，所有新产物进独立目录。

## 2. Gate 工作流

| Gate | 接手者要做的事 | 必留证据与通过标准 | 失败时 |
|---|---|---|---|
| G0 只读 preflight | 只连授权端点；记录主机、时间、磁盘/GPU、环境、已有 CARLA/训练/评估进程。先查是否存在本任务进程，禁止训练/评估重叠。 | `preflight.md`、完整命令输出和时间戳；确认容量、任务归属和唯一运行者。 | 端点不可达则只做本地审计，告知用户；不换端口。 |
| G1 本地资产 | 对代码快照、路线、12k/2k 图像、VAE 候选、旧报告/视频做清单、SHA、解码/重复检查。核对 `tmp/strict-paper/route-cycles.json` 历史 SHA `8bdb63fc818bf4ee96e77afbd4cf4bd7390c6571a275832cee717d06b9502a3f`，重新解析地图、点数、长度。 | `asset_manifest.json`、缺失表、每类资产来源；旧 L03 checkpoint 明确记为不可恢复。 | 若哈希或内容不符，分析后再定路线/数据；不静默替换。 |
| G2 源码重建 | 在**新目录**从本地原仓库及 `.codex-*` 修复快照筛选必要代码，建立 Git 仓库。逐项审计 CARLA 0.9.16 API、相机 BGRA→RGB HWC→CHW/255、相机/动作时序、五维外部状态、VAE latent、动作缩放、路线课程、奖励、终止、PPO rollout/update、checkpoint 恢复。 | 首次 commit、来源映射和 diff、输入输出契约单测；不得宣称恢复旧 dirty worktree。 | 保存失败测试和第一错误；一次只修一类不兼容，复测所有已通过契约。 |
| G3 VAE 选择 | 审计所有本地候选的来源、SHA、网络结构、95 维 latent、输入范围/通道顺序和相同验证集重建质量。固定 `sampled-z` 或 `mu` 语义；训练与评估一致或明示差异。 | `vae_selection.md`、验证样本/指标、选中权重 SHA。合格候选可复用；无合格候选才启动独立 VAE 训练并冻结其数据 split、seed、权重。 | 不把作者权重或其他候选冒充旧 A0 VAE；不能仅凭能加载即判合格。 |
| G4 现代环境 smoke | 安装/锁定依赖；Town07 真正加载；相机连续取帧；一步动作和对应观测/状态时序检查；VAE/PPO GPU 前向；checkpoint 保存并重新加载；短回合诊断。 | `environment.lock`、`smoke_manifest.json`、原始日志、帧/状态断言、CPU/GPU 有限值检查。Smoke 目录与正式 runs 分离，不计论文成绩。 | 先保留首个完整日志，再定位 API、ABI、显存、时序或语义错误；不直接跳正式训练。 |
| G5 协议预注册与备份 | 填写第 3 节全部字段；估算训练时长/费用/盘占用；建立并验证至少一份数据盘外副本。把预算、随机种子、选模和测试集送用户确认。 | `A0_MODERN_PROTOCOL.md`、只读配置快照/哈希、用户确认记录、一次备份 SHA 复核。 | 关键字段未定或容量不足时停在此处，不用旧训练末段参数猜起始设置。 |
| G6 PPO update smoke | 用最终实现从**随机 PPO** 做最小完整 update（例如 10 完整 episode，实际数须与锁定实现相符）；检验每项 buffer 清空、policy/old_policy/optimizer 有限、RNG 和课程可恢复。 | 独立 smoke checkpoint、恢复前后计数/采样状态一致，日志可由 CLI 读取。 | 不得把 smoke checkpoint 当正式随机初值。 |
| G7 正式训练 | 用已确认的唯一协议从随机 PPO 开始，给每 seed 独立空目录；不加载作者 PPO/旧 smoke。每个完整 update 留安全 checkpoint、manifest、日志和 SHA；定期同步至数据盘外。 | 进度可报告 seed/episode/step/update、start0/history/frontier 采样与占比、路程、reward、终止原因、课程和 action std；训练全程无并行 CARLA 评估。 | 技术中断仅从**同次正式运行**已验证的安全 checkpoint 恢复完整 policy/optimizer/RNG/计数/课程；不覆盖坏目录或从别的候选偷续。 |
| G8 验证选模、测试和录像 | 训练全退出后按锁定 validation 规则选 checkpoint；固定独立 test seeds 做评估；录像另跑，不混入统计回合。 | 每回合原始 CSV/JSON、checkpoint SHA、汇总均值/标准差/终止分布、失败样例、视频元数据。测试结果不能反向选模型。 | 若性能弱，照实完成报告；改方法须建 `A0-modern-v2` 新实验和新预注册协议。 |
| G9 冻结交付 | 把实验定义、版本、全部原始结果、方法差异、限制及可恢复备份固化。 | `A0_MODERN_BASELINE_LOCK.md`、代码 commit、环境锁、VAE/PPO SHA、路线/数据清单、训练和测试 manifest、备份校验或隔离恢复证据。 | 缺权重或证据时只称 `PARTIAL`，不称 baseline 已复现。 |

G0 至 G6 通过并获用户确认后，新对话应**实际启动** G7，而不是再次只写计划。G7 至 G9 要继续跟进到产生可审计的 baseline，除非出现需要用户决定的协议变更、资源/权限阻断或技术故障。启动任何长训时，给用户一行可在 SSH 终端直接执行的进度命令和输出目录；不能把模板命令冒充已验证命令。

## 3. G5 必须填完的预注册协议

下列是必填字段，不是已经选定的实验数值。沿用历史 A0 语义需要源码和可恢复证据支持；找不到证据的地方由接手者明确列选项和代价，请用户决定，而不是暗填“原论文默认”。

| 类别 | 必填记录 |
|---|---|
| 身份/资产 | `A0-modern` 版本、源码 commit、CARLA/client 版本、环境锁、route SHA/长度/waypoint 数、图像 split 清单 SHA、VAE SHA/来源。 |
| 世界与观测 | Town07、天气/交通/行人、同步或异步、FPS/固定步长、camera 位姿/FOV/分辨率/sensor tick、BGRA→RGB→CHW/255、post-action 帧和状态对应关系。 |
| 模型和动作 | VAE latent 95、`mu` 或 sampled-z、latent RNG；五维状态定义/量纲；actor 输出及环境 steer/throttle/brake 映射；训练和测试的随机动作语义。 |
| 奖励/终止 | 各奖励项及权重、progress shaping、terminal penalty、碰撞/越线/离路/超时/停滞/route-complete 判据、最大步数。 |
| 课程/PPO | 起点分布、history/frontier/replay 规则；gamma、clip、LR/schedule、epochs、episode/update、batch/return 处理、action std/schedule、checkpoint 频率及完整恢复字段。 |
| 公平比较 | 每 seed 固定训练 step 上限与停止规则；训练 seeds；validation seeds 与选模公式；互不重叠的 test seeds、每 seed 回合数、报告指标及聚合规则。多 seed 是论文比较的首选；单 seed 只能标探索性。 |
| 资源与保全 | 估算时长/费用/峰值盘占、checkpoint/视频保留策略、数据盘外备份目的地和校验频率、故障恢复办法。 |

历史最佳训练约 2.163M step、旧视频 924 waypoint 只能作估时和方向参考，**不能**直接当新基线预算、评价阈值或选择规则。若资源只能支持单 seed，先产出带局限的探索性 A0，不用它声称统计显著性；后续论文定稿前补相同协议的独立 seeds。

### 建议的“一次性定稿”训练方案，不在运行中滚动改

下表是给 G5 使用的**明确草案**，不是旧 L03 的精确配方，也不是已经在 CARLA 0.9.16 上验证的最佳超参数。接手者先核对可恢复代码能否准确实现、估算时间/磁盘，然后把最终版本连同可能的一次修改交用户确认；确认后运行中不再择优调它。任何数值若被修改，须在正式训练启动前完成，不得事后把多个运行拼成一条。

| 项目 | 一条主线草案 |
|---|---|
| 训练对象 | 选定并冻结的 VAE + **随机初始化** PPO；不加载作者 PPO、旧 smoke 或旧 L03。 |
| Town07 场景 | 本地核验后的 `route-cycles.json` 一种路线；无动态车辆/行人；相机/动作时序按本次单测通过的实现锁定。三圈不作准入条件。 |
| 首次正式运行 | seed 0、最多 2.2M environment steps；每 10 个完整 episode 一个 update；gamma 0.99、clip 0.2、value 0.5、entropy 0.01、PPO epochs 7。 |
| 历史可参考的奖励 | progress scale 5、terminal penalty 10，额外 lane/heading/speed penalty 为 0；先核对代码分项和单位。与旧 A0 可比性有限，论文按新实现披露。 |
| 起点课程 | 将 start0 周期重访写入正式协议；建议从训练开始即每 10 回合至少 1 个 start0，其余按已审计的 frontier 课程。课程 spacing 初值建议 100 waypoint。**这是新预先确定的方案**，不是旧 L03 的复跑。 |
| 学习率与动作标准差 | 建议预先登记三段日程：0–700k：LR 1e-4 / std 0.2；700k–1.1M：LR 1e-5 / std 0.15；1.1M–2.2M：LR 5e-6 / std 0.15。仅在跨越完整 update 安全边界时按累计 step 切换，实际切换点写日志。该日程是为了可执行与可审计，**尚无新环境性能保证**。 |
| 选模 | 正式训练开始前固定候选 checkpoint 间隔、validation seeds 和以 start0 progress/安全终止为主的评分公式；同分规则也预先写明。不得用最终 test 或展示视频选模。 |
| 正式 test | 在训练退出后，用与 validation 不重叠的固定 seeds 做 start0 多回合测试；建议至少 10 回合/训练 seed，逐回合原始结果全部保留。录像最后单独跑，不算入测试。 |
| 论文级重复 | seed 0 先完成一整条工程+效果基线；若预算允许，**不改任何协议**再串行跑 seed 1、2，报告跨 seed 分散度。若资源不足，seed 0 结果只能称单 seed 内部基线，不作显著性主张。 |

这样安排避免复演旧主线 0→2.2M 中十余次回退、派生 checkpoint 和中途挑短候选的复杂流程。它也不承诺达到旧 924 waypoint；**顺畅训练**指流程连续、可恢复、结果可信，而不是预先保证效果。若用户更重视逼近旧效果而非固定实验的清晰度，应在 G5 启动前提出并一次性改成另一份版本化方案，不能训练后再改口。

### 正式运行的实际节奏

1. 开始前仅一次：跑 G0–G6；把所有预注册字段写入只读 manifest，确认备份目标和剩余空间。通过后创建从未使用过的 `formal/...-seed0-v1` 空目录，记录初始源码/环境/VAE/路线 SHA。
2. 启动时：确认没有评估或录像 CARLA client；打印正式命令和进度查看命令、screen/log 位置、预计停止条件。`--resume` 和 `--initial-policy` 在首次启动命令中都不得出现。
3. 每个完整 update：自动写 episode metrics、update 指标和安全 latest；latest 的 buffer 空、张量 finite、policy/old_policy/optimizer/RNG/计数/课程齐全。里程碑另存不可覆盖副本并做异地备份。
4. 日常监控只查：进程/CARLA 是否活着，日志是否继续增长，GPU/盘容量，episode/update/step 是否前进，checkpoint 是否完整，是否意外出现并行评估。10/20/50 回合的 start0/frontier 趋势只**记录**，不因此改协议。
5. 技术中断：先保存完整错误日志；只从同 run 的最后一个已校验空 buffer 安全 latest 恢复，核对恢复字段和新日志的起点；未完成的 partial episode 不纳入训练。若必须改实现，留下旧代码 SHA 和新补丁，标记恢复后的版本，不把变化藏在“同参”里。
6. 达到预算后：等待当前完整 update 收尾再停，保存 final 与 SHA；**先完全退出训练**，然后跑 validation 选模，再独立 test，再录像。汇总所有 episode，不剔除难看回合。
7. 锁定：下载并复核能加载的 PPO/VAE、源码、环境锁、路线、manifest、逐回合日志、测试表和视频；写 `A0_MODERN_BASELINE_LOCK.md`。后续创新/消融只在这个冻结 A0 之上设计，不能回头改 A0 成绩。

## 4. 报告与可执行检查

接手者每过一门保留四件事：`实际命令/配置`、`完整原始输出`、`产物路径及 SHA`、`通过/失败判断`。建议每个新实验目录至少有 `manifest.json`、`source_commit.txt`、`environment.lock`、`stdout.log`、`episode_metrics.jsonl`、`checkpoints/`、`checksums.sha256`；字段和文件名最终以实现为准，不覆盖历史目录。

在**已建立的 SSH 终端内**可先只读运行以下检查；不含安装或训练操作：

```bash
hostname
date -Is
cat /etc/os-release
findmnt /root/autodl-tmp
df -h /root/autodl-tmp
nvidia-smi
pgrep -af 'CarlaUE4|train|eval|record' || true
du -sh /root/autodl-tmp/carla-thesis 2>/dev/null || true
/root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124/bin/python -c 'import sys,torch,numpy; print(sys.version); print(torch.__version__,torch.version.cuda,torch.cuda.is_available()); print(numpy.__version__)'
```

路径不存在就记为环境快照过期，先定位；不要盲目新装或删除。对环境、源码、VAE、路线、正式输出使用独立哈希清单。服务器内 `/root/autodl-tmp` 不是数据盘外备份；备份到用户确认的本地/持久存储后，至少抽样或完整校验 SHA。绝不把私钥、口令或云服务 token 写入 manifest。

## 5. 给新对话的直接任务

```text
请以本项目 CARLA_TOWN07_A0_MODERN_EXECUTION_WORKFLOW_ZH.md 为执行工作流，以 CARLA_TOWN07_MODERN_A0_HANDOFF_ZH.md 为环境和资产来源，完成 G0→G9，直到 A0-modern 内部 baseline 有训练权重、正式评估和冻结交付。用户已经确定采用 CARLA 0.9.16 / Ubuntu 22.04.4 / Python 3.10.22 / PyTorch 2.5.1+cu124 / NumPy 1.26.4 的现代环境，不再按旧 A0-v2 文档的 0.9.8 栈实施。唯一授权 SSH 端点是 TRAINING_HOST；只读重验在线状态，不尝试其他端口。旧 L03 的 PPO/dirty worktree/VAE 均不可恢复，PPO 从随机策略开始；原目录、preTrained_models、旧 runs 只读。先利用本地资产检查 VAE 候选，合格则复用，不合格才重训。先过资产、源码、环境和端到端 smoke，再请用户确认预注册协议/预算/备份，然后实际串行训练、选模、评估和冻结。不要把三圈或旧视频当验收条件，不要把一次成功启动说成 baseline 已完成。遇到需要新权限或实质改变实验定义的选择时说明证据并询问；其余可逆工程工作继续做，不要每一步都等待指令。每个 gate 保存实际命令、日志、SHA 和判断；训练开始时给可在 SSH 终端执行的一行进度命令。
```

如要借助 AntiGravity，只发不含密钥的最小审查材料，让其做只读架构/实验设计审查；收到审查结果才记为已审查。AntiGravity 审查不能替代 CARLA 实测，也不构成启动正式训练的许可。
