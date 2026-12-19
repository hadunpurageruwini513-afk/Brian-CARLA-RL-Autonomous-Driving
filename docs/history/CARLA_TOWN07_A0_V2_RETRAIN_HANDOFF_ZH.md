> 历史记录 · 已脱敏。运行状态与方法描述以当时版本为准。评估口径与更正见 [当前说明](../../README.md)。

# CARLA Town07 A0-v2 从头重训交接

状态：`RETRAIN_REQUIRED`。用户确认旧云端训练数据无法恢复。本文档取代“加载旧 checkpoint 复跑录像”的操作计划；旧版 [CARLA_TOWN07_BASELINE_HANDOFF_ZH.md](CARLA_TOWN07_BASELINE_HANDOFF_ZH.md) 只作历史证据。目标是**尽量复用本地现有资产、少重做**，在论文报告的软件环境中重新建立用户自己论文的内部基线 A0-v2。这里的“论文环境”指 2022 年论文写明的 CARLA/Python/PyTorch 等环境要求；**模型方法仍是本项目的 A0 基线**，不把路线、奖励和训练协议改成作者源码。不以原论文三圈完成为验收条件。

## 1. 发给新对话的任务

```text
请阅读本地项目根目录的 CARLA_TOWN07_A0_V2_RETRAIN_HANDOFF_ZH.md、TOWN07_TRAINING_LINEAGE_AUDIT_ZH.md 和 LONG_RANGE_DIRECTION_REVIEW_ZH.md。用户确认旧云端 PPO checkpoint 无法恢复，授权重建自己论文的 CARLA Town07 内部基线 A0-v2。尽量复用本地代码、路线、图像及经验证可用的 VAE 权重，以减少工作量；PPO 权重缺失，因此策略必须重新训练。运行环境对齐 2022 年论文写明的软件版本：CARLA 0.9.8、Python 3.7、PyTorch 1.12.0+cu113；记录 GPU/CPU/RAM 是否与论文硬件相同或为兼容替代。保留本项目已验证的相机/时序、状态、奖励与课程协议，不改成作者源码。先审计并冻结有效代码，再决定是否需要重训 VAE；新 PPO 从随机策略开始。训练与评估严格串行，所有输出放独立新目录，定期把源码、VAE、PPO 安全 checkpoint、manifest、日志和哈希备份到本地。旧 2.163M checkpoint 和 924 waypoint 视频仅作历史证据。达到预先锁定的预算和评价门槛后冻结 A0-v2，报告实际指标，不追求原论文三圈通过。未获得当前 SSH 地址、服务器/数据盘状态前，先完成本地审计并向用户索取当前连接信息。
```

## 2. 目前能用什么，缺什么

本地项目根目录：

`PROJECT_ROOT`

| 资产 | 当前本地证据 | 对新训练的意义 |
|---|---|---|
| VAE 图像 | `autoencoder/dataset/train/class1` 12,000 张、`test/class1` 2,000 张 | 数据还在；先核数量、图像可解码性和文件清单哈希 |
| 路线 | `tmp/strict-paper/route-cycles.json`，SHA-256 `8bdb63fc818bf4ee96e77afbd4cf4bd7390c6571a275832cee717d06b9502a3f` | 可用于沿用旧 Town07 闭环协议；上传后再次核哈希 |
| 作者原权重 | `preTrained_models/ppo/Town07/`、`autoencoder/model/` | 这些存在，但不是丢失的 A0 PPO；PPO 从随机策略开始。作者 VAE 可作为节省训练时间的候选，但须检查输入契约和验证损失 |
| 本地 VAE 候选 | 几份 `var_encoder_model.pth`，哈希均非旧 A0 的 `e4235d63…3525` | 先逐个做架构/输入/验证集检查；合格者可作为 A0-v2 的冻结 VAE，登记其来源与 SHA；不合格才从本地图像重训 VAE |
| 旧 A0 PPO checkpoint | 本地项目与 2026-08-14 ZIP 中未找到目标 `latest.pt` | 无法直接续训/复跑旧策略 |
| 工程代码 | 原始项目、`reproduction/patches/`、`.codex_temporal_fix_v1/`、`.codex_remote_stage/` 和审计脚本 | 优先拼合、核验已有有效代码，补齐缺口；不能直接等同最终旧 v4 工作树 |
| 旧视频与指标 | `reproduction_artifacts/town07_best2163k_start0_mean_video_v1/` | 历史展示证据，不能作为新训练结果 |
| 本地项目 ZIP | `reproduction/packages/carla-project-local-archive-20260814.zip`，约 572 MB；无 Git 元数据 | 可迁移初始代码/图像；不是最终 A0 源码/模型备份 |

最后一次可访问旧实例时，最佳安全 checkpoint 为 timestep 2,162,973、episode 6,630、update 663、SHA `3c460e096789125107a060bdf5dcfdd4e6c017ac917a95b398547cdea737d5c7`。旧展示视频 seed0/start0/mean action 驾驶 4,222 步、前进 924 waypoint、因 offroad 结束。**这些是旧 A0 历史值，不是 A0-v2 的目标阈值或保证结果。**

## 3. 必须先解决的源码缺口

旧最佳策略依赖远端工作树 `paper-protocol-camera-curriculum-fix-v1` 的未提交 v4 改动。旧 HEAD `8095d795427895e9dc33f05024efced832db18e5` 本身不含全部运行时代码。本地 `.codex_temporal_fix_v1/paper_protocol_driver.py` 虽然标记 checkpoint v4，但其 `OBSERVATION_SEMANTICS` 仍是 `applied_throttle,velocity,applied_steer,normalized_distance,signed_normalized_angle`，`TEMPORAL_SEMANTICS` 是 `latest-only-camera+action-then-strict-new-frame+post-frame-state-reward-v1`；旧效果主线实际是 normalized velocity、signed distance、confirmed world tick 和严格 post-action frame 的 v2 语义。因此不得直接上传该快照后宣布与旧 A0 同协议。

新对话先在独立 Git 仓库/工作树中重建 A0-v2 源码，提交一个不可变 commit，并保存 source tree 哈希与 diff。至少逐项检查并测试：

1. CARLA BGRA bytes → RGB `uint8 HWC` → VAE `float32 CHW/255`。
2. 最新相机帧、控制确认后的新 world tick、严格 post-action frame，状态和奖励使用同一次后动作观测。
3. 外部状态：`throttle, normalized_velocity, previous_steer, signed_normalized_distance, signed_normalized_angle`；heading 依据车辆朝向。
4. VAE 冻结且训练/推理 latent 采样语义明确；不静默改成 `mu-only`。
5. PPO action std 与 covariance 语义一致；每 10 个完整 episode 更新；安全 checkpoint 包含 policy、old policy、optimizer、RNG、计数、课程状态，buffer 在边界为空。
6. route start0、curriculum、replay、终止条件和日志字段可由单测/短 smoke 检查。
7. 所有正式运行参数进入 manifest/checkpoint；加载时校验源码、路线、VAE 和协议哈希。

重建工作树的行为可以追求与旧流程一致，但由于旧 dirty patch 无完整快照，**无法宣称字节级重现旧 A0**。若重建时必须作新的设计选择，记录选择和原因，固定为 A0-v2 契约，再开始训练。

## 4. 论文环境要求与本项目基线协议

论文环境指论文实际写明的软硬件；A0 的路线、状态、奖励和训练流程仍按本项目协议：

| 层面 | 论文原文或作者源码证据 | A0-v2 的处理 |
|---|---|---|
| 软件与硬件 | 论文第 26 页写 Python 3.7、PyTorch 1.12.0+cu113、单张 Quadro P5000、4 核 CPU、12 GB RAM；第 31 页写 CARLA 0.9.8；未指定 Ubuntu 版本 | 软件版本作为新环境目标。若能获得 P5000/4 核/12 GB RAM，则硬件也完全对齐；否则记录实际硬件为兼容替代，不声称硬件相同 |
| 相机与时序 | 作者公开代码存在与本项目修复路径不同的图像/动作时序实现 | 本项目使用 BGRA→RGB、CHW/255、控制后的新帧和新状态/奖励 |
| 路线与交通 | 作者源码 Town07 原始 751 waypoint 路线一次结束；论文文字称约 750 m、三圈 | 本项目使用 1150 waypoint 自然闭环配置、异步 CARLA、0 车辆/0 行人；A0-v2 不要求完成三圈 |
| 状态与奖励 | 作者状态、奖励按其源码版本 | 本项目采用归一化速度、带符号横向距离和角度、progress reward scale 5，并使用课程起点与周期性 start0 replay |
| VAE 与 PPO | 作者提供自己的预训练权重和源码 PPO | 先检验本地 VAE 能否复用，合格可直接冻结使用；PPO checkpoint 已丢失，必须从随机权重重训，继续使用本项目更新和噪声语义 |

这里明确采用**论文报告的软件环境**，同时保留本项目 A0 的方法与协议。环境版本对齐不代表重新执行作者源码。论文未指定 Linux 发行版，因此不能把 Ubuntu 20.04 写成论文强制条件。

### 4.1 给新服务器的具体环境要求

| 类别 | 要求 | 依据与性质 |
|---|---|---|
| 操作系统 | Linux x86_64；优先已有兼容镜像，如 Ubuntu 20.04 | 论文未指定发行版；旧效果主线在 Ubuntu 20.04.4 运行过，故优先复用以省环境排错 |
| CARLA | 0.9.8 Linux server **及 Additional Maps 中的 Town07**；能无头离屏渲染并加载 Town07 | 项目运行兼容要求；仅有 server 主包、无 Town07 地图不够 |
| Python | 独立 Python 3.7 64 位环境；可沿用 3.7.16 | Python 3.7 来自论文；补丁版本 3.7.16 来自旧成功实例 |
| 机器学习框架 | PyTorch 1.12.0+cu113；配套 torchvision 0.13.0+cu113 | PyTorch/CUDA 构建来自论文；torchvision 是仓库/旧环境配套版本。本地 `poetry/pyproject.toml` 的 wheel URL 为 **Windows** 平台，Linux 不能照抄 |
| 基础 Python 包 | `numpy==1.21.1`、`pygame==2.1.2`、`Pillow==9.4.0`、`future==0.18.3`；其余按实际导入和已验证锁文件补齐 | 本地 `requirements.txt`；应记录完整 `pip freeze`，而非只保存这四项 |
| GPU/驱动 | 论文同款为单张 Quadro P5000；如不可得，选支持 CUDA 11.3 构建的 NVIDIA GPU，优先显存 ≥12 GB | P5000 是论文报告的硬件；12 GB 显存是兼容替代的保守建议，旧 RTX 3080 Ti 12 GB 曾运行成功。替代 GPU 要如实登记 |
| CPU/内存 | 论文报告 4 核 CPU、12 GB RAM；可采用 4 核、≥12 GB RAM 的实例 | 若使用更多资源，应记录差异；不要把 ≥16 GB 写成论文要求 |
| 存储 | 建议 ≥80 GB 可用持久空间，另有本地/异地备份空间 | 需要 CARLA+地图、14k 图像、环境、源码、训练日志和多个 checkpoint；80 GB 是规划余量，不是验证过的最低值 |
| 运行方式 | CARLA 异步；无头离屏渲染；训练时车辆 0、行人 0；训练和评估串行 | 本项目 A0-v2 实验协议，不是“作者环境原样” |
| 连接与持久性 | 可用 SSH、挂载的持久数据盘、可从云端复制模型到本地 | 避免再次只留下录像而丢失 VAE/PPO 权重 |

环境通过的实际判据是：`carla.Client` 可连接 0.9.8 server 并加载 Town07；Python 能导入 torch/torchvision/numpy/pygame/PIL；GPU 可运行小张量；相机能产生有效 RGB 帧；一个 10 回合 PPO smoke 更新成功且 checkpoint 完整。只看到 `nvidia-smi` 或安装命令返回 0 不代表环境已经可训练。

## 5. 新服务器的第一道门

旧 SSH `TRAINING_HOST` 在 2026-10-05 检查时连接被拒绝；不要继续使用它作为当前服务器地址。需要用户提供现用实例的 SSH host、port、身份文件和数据盘挂载状态。连接后先只读核查：

```bash
hostname
date -Is
pwd
findmnt /root/autodl-tmp
df -h /root/autodl-tmp
nvidia-smi
ps -eo pid,etime,stat,cmd | grep -E 'CarlaUE4|paper_protocol_driver|paper_fix_town07_eval|record_best_checkpoint_demo' | grep -v grep || true
```

确认 CARLA 0.9.8 + Additional Maps、Python 3.7、PyTorch 1.12.0+cu113、pygame 与 GPU 可用；记录 GPU 是否为论文 Quadro P5000，若为替代型号则单独披露。训练前确保磁盘容量足够容纳数据、日志、checkpoint 与本地/异地备份。

## 6. 从头训练的执行阶段

| 门 | 操作 | 通过证据 |
|---|---|---|
| G0 环境与备份 | 新实例、数据盘、CARLA、Python、CUDA、磁盘/进程核对；建立本地备份目标 | manifest、版本输出、无重叠进程、可用空间 |
| G1 源码冻结 | 由本地保留资料重建 v2 感知/时序契约；提交不可变 commit | 关键单测、Git commit、源码哈希、差异说明 |
| G2 数据冻结 | 核 12k/2k 图像与路线；建立新的 seed0 9,600/2,400 train/validation 划分，锁定索引和 SHA | 清单、索引、SHA；训练/验证/测试不交叉 |
| G3 VAE | 从随机权重训练 latent95；历史参考为 50 epochs、batch32、LR1e-4；冻结选定权重 | best/last、验证和测试 loss、权重 SHA、加载 smoke |
| G4 PPO smoke | 随机初始化策略、seed0、Town07；至少一个完整 10 episode update | 摄像头/状态正确；checkpoint buffer 空、张量有限、可恢复 |
| G5 PPO 正式 | 预先锁定单一 A0-v2 协议与训练预算，再训练；不借用作者预训练 policy | 连续训练日志、定期安全 checkpoint、本地备份、无并发评估 |
| G6 选择与评价 | 从预先规定的 checkpoint 规则选模型，在训练停止后运行固定 start0 评估集 | per-episode 结果、聚合指标、视频、终止原因 |
| G7 冻结论文基线 | 记录最终代码/数据/模型/协议/指标所有 SHA | `A0_V2_BASELINE_LOCK.md` 与独立备份可恢复 |

### 6.1 VAE 数据与训练

本地 `reproduction/remote_tools/paper_vae_train.py` 是可用的参考训练入口，要求 `--dataset-root`、`--train-indices`、`--validation-indices`、`--test-manifest`、`--output-dir`；默认 50 epochs、batch32、LR1e-4、latent95、seed0。其训练/验证划分索引和测试 manifest 在本地未发现现成副本，必须从已核验文件清单**重新确定性生成**，保存索引内容和 SHA，并先核对脚本期望的 JSON schema。新的 VAE 权重 SHA 几乎肯定不同于旧 `e4235d63…3525`；新 PPO 只使用新的已冻结 VAE。

### 6.2 PPO 协议应如何锁定

历史最佳 A0 是多次参数变动与恢复的产物：随机起点为 v6+signed navigation+normalized speed+progress5；后经历 replay、action std、LR、curriculum spacing 的多阶段变化。**不能把最终参数 `LR5e-6/std0.15/replay30/curr200` 从第 0 步直接使用并称为“重跑历史训练”。**

新对话应先选择并登记以下两种重训定义之一，之后保持名称与证据一致：

- `A0-v2-history-schedule`：按 [训练谱系审计](TOWN07_TRAINING_LINEAGE_AUDIT_ZH.md) 的 M00→M19→L03 阶段及转折点尽量重建；每阶段保存 checkpoint 与参数变更记录。缺少原代码精确快照，结果只能称“历史方案重建”。
- `A0-v2-fixed`：用重建的 v2 视觉/时序代码，预先固定一套从随机策略开始的 PPO 参数和训练预算，完整跑一遍。它更适合以后作为论文公平消融的统一 A0；不能把旧 924 waypoint 视频当作固定参数方案的预期结果。

推荐 `A0-v2-fixed` 作为论文内部基线：它容易对创新方法做同预算比较，且避免把历史试错过程误写成一次性实验。**正式训练启动前**，必须在 manifest 中写死：seed、总 timestep 预算、10 回合更新规则、action std 日程、LR、epochs、gamma、clip、progress reward、terminal penalty、curriculum spacing、replay frequency、路线哈希、checkpoint 选择规则、评估种子集合及 episode limit。历史值可作起点参考：gamma0.99、clip0.2、epochs7、progress5、terminal10、无额外 lane/heading/speed penalty、0 动态车辆/行人；LR/std/curriculum/replay 的新固定日程必须明确登记，不能由最终旧 checkpoint 倒推为“从头参数”。训练预算建议以原 2.2M timestep 为参考上限，最终值由新实例资源和用户论文预算共同确定。

所有训练从随机 PPO policy 开始，**不得**用本地作者 `preTrained_models`、旧不可得 checkpoint 或展示视频来初始化。新 VAE 与新 PPO 的关系要在 manifest 中指明。

### 6.3 训练中断和备份

- 每 10 完整 episode 的 update 边界保存 `latest`；里程碑另存不覆盖的 checkpoint。验证 policy、old policy、optimizer、RNG、计数/课程、buffer 空、全部 tensor 有限。
- 首个 update 成功后立即把源码 commit、VAE 权重、route/split manifest、`latest`、训练参数和日志备份到本地；之后按固定时间/里程碑备份。备份后核 SHA，必要时做一次隔离恢复 smoke。
- 训练/评估严格串行。发生故障先保留首个完整日志；只从同一协议下最后安全 checkpoint 恢复。若未形成安全 checkpoint，保留失败目录并新建 v2，从随机策略重启。
- 不覆盖 `preTrained_models`、旧视频、旧结果或原始图像。
- 新训练或诊断启动时，给用户一行可直接在 SSH 终端执行的进度命令，输出最近 episode 的 start、delta、reward、steps、reason 及 10/20/50 回合趋势。

## 7. A0-v2 的验收及论文口径

A0-v2 的目标是一个可审计、可重复执行、能作为后续创新方法对照的策略。无需跑满三圈。建议在训练前指定：固定训练预算、训练 seed、用于 checkpoint 选择的验证种子、最终测试种子、每组回合数和主要指标。验证与最终测试种子应分开，避免从测试集挑最好 checkpoint。至少报告 start0 waypoint progress、episode steps、collision/offroad/timeout/route_complete 分布；reward 为次要指标，因为 progress shaping 会影响其绝对值。录像只作质性展示。

初次 seed0 运行可以成为**探索性 A0-v2**。若论文要主张创新方法优于基线，A0 和改进组需要相同训练预算与评价协议；资源允许时采用至少 3 个独立训练 seed，并报告均值/离散度。用户尚未提供创新点，因此目前只建立 A0-v2，不设计 A1/A2/Full 的具体模块。

新论文中不要写“原 A0 已原样复现”或“旧 2.163M 权重已恢复”。应写“基于历史审计和本地保留资源重建并从头训练的 VAE-PPO 内部基线 A0-v2”，并引用**新训练**的实际代码 commit、模型哈希、预算及结果。旧视频可作为历史过程材料，不用于 A0-v2 的结果表。

## 8. 交付清单

新对话完成时应给出：

1. 当前服务器 SSH 身份、GPU、磁盘、环境锁和 CARLA 版本。
2. A0-v2 源码仓库/commit、关键语义测试结果与源码包 SHA。
3. 图像数据清单、train/validation/test 划分、路线及 SHA。
4. 新 VAE 的训练曲线、best/last、最终使用权重 SHA。
5. 从随机 PPO 开始的训练 manifest、完整日志、安全 checkpoint、每次参数改变或明确的固定日程。
6. 预先定义的 checkpoint 选择规则与最终选中模型 SHA。
7. start0 评价逐回合记录、聚合指标、视频及失败案例。
8. 至少一份独立于云数据盘的完整本地备份与校验记录。
9. `A0_V2_BASELINE_LOCK.md`，说明 A0-v2 何时冻结、哪些条件用于后续消融保持一致。

当前仅完成本地证据审计和本交接文档，**没有新服务器地址，也没有启动 A0-v2 训练**。
