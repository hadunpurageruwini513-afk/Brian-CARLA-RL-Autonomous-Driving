> 历史记录 · 已脱敏。运行状态与方法描述以当时版本为准。评估口径与更正见 [当前说明](../../README.md)。

# CARLA Town07 最佳效果基线：复跑与论文交接文档

> **历史文档，录像复跑方案已停用。** 用户确认旧云端模型和训练数据无法恢复；当前任务改为从头重建 A0-v2。请以 [CARLA_TOWN07_A0_V2_RETRAIN_HANDOFF_ZH.md](CARLA_TOWN07_A0_V2_RETRAIN_HANDOFF_ZH.md) 为新对话的执行交接。本文件以下内容只用于理解旧 A0 的证据与历史协议，不能照其命令启动“旧 checkpoint 复跑”。

> 文档日期：2026-10-05  
> 用途：交给新的 Codex 对话，在新/恢复的 AutoDL 实例上**重新运行一次当前最佳策略的 start0 驾驶录像**；随后将该方案固定为论文内部 baseline，并作为消融实验 A0。  
> 当前结论状态：`BASELINE_FROZEN`；视频演示 `DEMO_OR_TEST_PASSED`；训练短窗口候选 `PASSED_SHORT`。这已经满足用户将其作为论文内部 baseline/消融 A0 的要求。  
> 重要口径：这里的“baseline”是**本论文后续创新方法的内部对照基线**，不是“严格复现作者论文最终指标”。不要求按原论文跑满三圈，也不以全路线通过作为 baseline 合格门槛。

---

## 1. 给新对话直接复制的任务提示词

将下面整段复制到新对话。不要只发一句“继续跑 CARLA”。

```text
请先完整阅读项目根目录的 CARLA_TOWN07_BASELINE_HANDOFF_ZH.md 和 TOWN07_TRAINING_LINEAGE_AUDIT_ZH.md，再接管任务。

目标不是继续训练，也不是完成原论文三圈要求，而是严格复跑一次当前最佳效果 checkpoint 的 Town07 start0 驾驶录像，并把新产物保存在全新目录。不得覆盖旧 checkpoint、旧视频、旧 runs 或 preTrained_models；不得 git reset/clean；训练与录像/评估必须严格串行。

当前内部 baseline/A0 的唯一指定 checkpoint：
/root/autodl-tmp/carla-repro/runs/paper-protocol-camera-curriculum-fix-v1/ppo/diagnostics/town07-longrange-curr200-only-replay30-actionstd015-resume2112k-to2160k-v1/latest.pt
预期 SHA-256：3c460e096789125107a060bdf5dcfdd4e6c017ac917a95b398547cdea737d5c7
预期元数据：timestep=2162973, episode=6630, update=663, action_std=0.15, buffer全空。

上次工作树：
/root/autodl-tmp/carla-repro/worktrees/paper-protocol-camera-curriculum-fix-v1
HEAD：8095d795427895e9dc33f05024efced832db18e5
该工作树有重要历史未提交源码变化和 .pyc，禁止清理或重置。

复跑协议：Town07；start0；单回合；旧策略 old_policy；actor 使用 deterministic mean action；VAE 保持 seeded reparameterized sampled latent；route-cycles.json；route_laps=3；episode_length=7500；seed=0；录像 480x270、sensor_tick=0.1、最多保留900帧。`route_laps=3` 只是沿用现有环境配置，不是通过标准；新复跑只需成功执行一个回合并如实记录结果。

第一步先向我确认当前 AutoDL SSH 地址/端口，或测试我提供的新地址。旧地址 ssh -p PORT TRAINING_HOST 在 2026-10-05 已 Connection refused，不能当作当前可用地址。

连接后先只读 preflight：hostname/date、/root/autodl-tmp 挂载和剩余空间、nvidia-smi、工作树/HEAD/dirty 状态、checkpoint/route/VAE/recorder 的存在与 SHA、Python/CARLA/Torch 版本、现有 CarlaUE4/训练/评估/录像进程。任何关键路径不存在就停止并报告，不要重训替代。

确认无训练/评估重叠后，使用交接文档中的命令启动 CARLA 0.9.8，再把录像输出写到一个新的目录，例如：
/root/autodl-tmp/carla-repro/runs/paper-protocol-camera-curriculum-fix-v1/ppo/demo/town07-best2163k-start0-mean-video-rerun-v1

录像启动后给我一条可直接在 SSH 终端执行的进度命令。完成后核验 exit code、demo.json、GIF 非空、900帧/480x270/100ms、SHA，并抽取首/中/尾帧确认非黑屏非冻结；关闭本次启动的 CARLA；把 GIF、demo.json、demo.log 下载到本地新目录。最终汇报实际 steps、waypoint进度、route_completion、reward、终止原因，并与首次基线录像比较。无需跑满三圈或全路线；不要因为结果波动而自动训练或改参数。
```

---

## 2. 当前项目和基线的身份

### 2.1 项目

- 项目名称：Implementing a Deep Reinforcement Learning Model for Autonomous Driving。
- 原始技术路线：CARLA + VAE + PPO，连续状态与连续动作。
- 作者环境线索：CARLA 0.9.8 + Additional Maps、Python 3.7、Town07。
- 本地项目根目录：
  `PROJECT_ROOT`
- 本地目录不是当前可用 Git 工作树：2026-10-05 检查时没有 `.git`，不能从本地 `git status` 推断远端工作树状态。

### 2.2 论文内部 baseline / 消融 A0 的建议名称

中文建议：

> **A0：基于修正视觉—时序接口和课程回放的 VAE-PPO 基线**

英文建议：

> **A0: VAE-PPO Baseline with Corrected Visual-Temporal Interface and Curriculum Replay**

短标签：`A0 / VAE-PPO-CTR`。

“CTR”只作为表格短名，表示 Curriculum + Temporal + Replay；正文首次出现时必须展开，避免读者误解为标准算法名称。

### 2.3 不应使用的表述

不要写：

- “严格复现了作者论文最终效果”；
- “达到 SOTA”；
- “2.163M checkpoint 已稳定收敛”；
- “deterministic mean 视频等于正式随机策略成功率”。

可以写：

- “在统一项目协议下选择的当前最佳短窗口 checkpoint”；
- “作为后续创新模块的内部对照基线”；
- “在 start0 单回合展示中推进 924 waypoint 后因 offroad 终止”；
- “训练窗口中出现较高路线进度，但跨回合仍有明显方差和遗忘”。
- “本文不采用原论文三圈完成要求作为 A0 的准入条件，而以固定协议、可重复执行和相对对照为目标”。

---

## 3. 基线唯一 checkpoint 与不可变证据

| 字段 | 固定值 |
|---|---|
| 别名 | L03 / R5 / 当前综合最佳安全源 |
| checkpoint | `/root/autodl-tmp/carla-repro/runs/paper-protocol-camera-curriculum-fix-v1/ppo/diagnostics/town07-longrange-curr200-only-replay30-actionstd015-resume2112k-to2160k-v1/latest.pt` |
| SHA-256 | `3c460e096789125107a060bdf5dcfdd4e6c017ac917a95b398547cdea737d5c7` |
| checkpoint format | `paper-protocol-ppo-v4` |
| timestep | 2,162,973 |
| episode | 6,630 |
| PPO update | 663 |
| action std（训练状态） | 0.15 |
| optimizer LR | `5e-6` |
| buffer | 五类 rollout buffer 全空；处于完整 update 安全边界 |
| 张量健康 | 82 个 policy/old-policy/optimizer 相关张量有限 |
| 训练短窗口 start0 delta | 436 / 180 / 674 / 1000 waypoint |
| start0 统计 | mean 572.5，median 555，max 1000，n=4 |
| ordinary/curriculum 证据 | max 685；2 个 `route_complete` |
| 短窗口结论 | `PASSED_SHORT`，是当前综合最佳安全源 |
| 延长结论 | 同参继续后 start0 退化，`FAILED_EXTENSION`；不得把该点当作可无脑续训的起点 |

为什么选择它：它在统一的 2.112M 源上只改变 curriculum spacing，start0 中位数和最大值优于同源 action_std=0.1、curr200+replay10+std0.1、ppo_epochs=3 候选。

baseline 判定：L03 已被固定为 A0。它的作用是给后续创新方法提供同协议的相对对照，不承担原论文三圈复现任务。只有在讨论“是否完成原论文路线目标”时，才需要说明训练中的 `route_complete` 多数来自课程起点且不能代表 start0 三圈；这不影响 A0 作为内部 baseline 使用。

---

## 4. 代码、感知、环境和训练契约

### 4.1 远端工作树

| 项目 | 值 |
|---|---|
| 工作树 | `/root/autodl-tmp/carla-repro/worktrees/paper-protocol-camera-curriculum-fix-v1` |
| Git HEAD | `8095d795427895e9dc33f05024efced832db18e5` |
| 状态 | 历史 dirty worktree；包含未提交 v4 语义 patch 和 `.pyc` |
| 操作禁令 | 不得 `git reset --hard`、`git clean`、checkout 覆盖或删除工作树 |

HEAD 不能单独代表运行时代码。关键效果主线还依赖未提交 v4 patch：latest-only camera、控制确认后的严格 post-action frame、normalized velocity、signed distance、车辆朝向 heading、可配置 penalty/epochs，以及 v4 checkpoint contract。重跑应优先使用仍保存在数据盘上的原工作树，而不是只 checkout `8095d7954`。

### 4.2 感知与状态契约

- CARLA BGRA bytes → RGB `uint8 HWC`。
- RGB HWC → `float32 CHW / 255`。
- 相机语义：`latest-only-camera+async-control-confirmed-world-tick+strict-post-action-frame+post-frame-state-reward-v2`。
- 五维外部状态：
  `throttle, normalized_velocity, previous_steer, signed_normalized_distance, signed_normalized_angle`。
- VAE latent：95 维；前向仍执行 `z = mu + sigma * N(0,1)`。
- PPO policy 输入：VAE latent + 五维外部状态。
- 评估视频 actor：`old_policy` 的 deterministic mean action。
- 评估视频 VAE：仍为 seeded reparameterized sample，不是 `mu-only`。

### 4.3 VAE、路线和环境哈希

| 资产 | 值 |
|---|---|
| VAE 训练来源 | `runs/paper-protocol/vae/formal-seed0-50ep-v2/author-compatible/var_encoder_model.pth` |
| VAE SHA-256 | `e4235d63abad34730babb69e5393f916ae6b7ab69c720279b98179b563ed3525` |
| 路线文件 | 工作树内 `reproduction/routes/route-cycles.json` |
| 路线 SHA-256 | `8bdb63fc818bf4ee96e77afbd4cf4bd7390c6571a275832cee717d06b9502a3f` |
| 路线规模 | 1150 waypoint；三圈目标索引 `3×1150−2=3448` |
| 当前闭环几何长度 | 1149.518 m/圈；三圈约 3448.555 m |

注意：作者原始 751 waypoint 路线约 754.257 m；当前路线在前 751 点完全一致，之后追加 399 waypoint 闭环。当前三圈配置比“原始 750 m 路线走三次”长约 52.4%。论文写作只需明确 A0 使用当前闭环路线配置；无需追求作者论文的三圈完成条件，但不能把两个协议混写。

### 4.4 训练参数（A0 固定项）

| 参数 | A0 值 |
|---|---:|
| Town | Town07 |
| PPO gamma | 0.99 |
| clip | 0.2 |
| PPO epochs | 7 |
| episodes per update | 10 |
| optimizer LR | `5e-6`（L03 时） |
| action std | 0.15 |
| progress reward scale | 5 |
| terminal penalty | 10 |
| speed/lane/heading extra penalty | 0 |
| route-start replay frequency | 30 |
| curriculum spacing | 命令 200；checkpoint 有效 spacing 204 |
| route laps | 3 |
| episode safety limit | 7500 steps |
| dynamic vehicles/pedestrians | 0 / 0 |
| CARLA mode | 0.9.8，异步，无头 |

训练算法仍是 full-batch PPO：每 10 个完整 episode 更新一次；没有 GAE、随机 minibatch、RNN、分层 loss 或 episode 等权。不要在 A0 复跑时顺手加入这些改动。

### 4.5 历史环境证据

- CARLA 0.9.8 + Additional Maps。
- Python 3.7.16。
- PyTorch 1.12.0 + CUDA 11.3 build。
- pygame 2.1.2。
- 上次新服务器 GPU：RTX 3080 Ti 12 GB。
- Python：`/root/autodl-tmp/carla-repro/envs/carla098-py37/bin/python3.7`。
- CARLA：`/root/autodl-tmp/carla-repro/software/CARLA_0.9.8/CarlaUE4.sh`。
- CARLA egg：`/root/autodl-tmp/carla-repro/software/CARLA_0.9.8/PythonAPI/carla/dist/carla-0.9.8-py3.5-linux-x86_64.egg`。

这些是历史证据。新实例必须重新查询 GPU、磁盘、环境和路径；不能因为 SSH 能连就假设数据盘已挂载。

---

## 5. 首次最佳效果录像：已完成证据

### 5.1 本地可查看产物

目录：

`PROJECT_ROOT\reproduction_artifacts\town07_best2163k_start0_mean_video_v1`

| 文件 | SHA-256 / 说明 |
|---|---|
| `town07-best2163k-start0-mean.gif` | `08203b7eaeaaec08bb2474a0e7694be17cc2a56abf6b713c3a66e498235f744b`；80,415,715 bytes |
| `demo.json` | `b3ceeb6ab82dda081065a8ec6ecffa44f177c887472d938dd290e7f69e94d417` |
| `demo.log` | `3537587270085afedd2c89d131f4c10be659fb68a4c51494840892b2c1641d54` |
| `qa_frame_0000.png` | 首帧 QA |
| `qa_frame_0450.png` | 中帧 QA |
| `qa_frame_0899.png` | 尾帧 QA |

录像器本地副本：

`PROJECT_ROOT\.codex-tmp\record_best_checkpoint_demo.py`

录像器 SHA-256：`beaa5e6bf65efd9080ecd4310a8bdc1c1914ae1c21dbf38c7b14ea52cd345de2`。

### 5.2 首次录像协议与结果

| 指标 | 实际值 |
|---|---:|
| seed | 0 |
| 起点 | start0 |
| actor action | deterministic mean |
| VAE latent | seeded reparameterized sample |
| steps | 4222 |
| 当前 waypoint index | 924 |
| 三圈 route completion | 0.2679814385（26.80%） |
| 换算为第一圈进度 | 约 80.35%（924/1150） |
| reward | 6743.0736 |
| 终止原因 | `offroad` |
| center lane deviation（终止记录） | 0.63654 |
| 驾驶和捕获墙钟时间 | 242.77 s |
| camera callbacks | 2410 |
| 保留帧 | 900 |
| 丢弃的前段帧 | 1510 |
| 视频覆盖 | 完整回合的最后约 90 s，不是完整 242.77 s |
| GIF 参数 | 480×270，100 ms/帧，约 10 FPS |

首、中、尾三帧均人工检查：车辆、道路和场景正常；画面有明显变化；非黑屏、非冻结。

### 5.3 首次录像中的已知启动故障

第一次启动录像器时未设置 `CARLA_EGG_PATH`，误导入了同名空模块，出现：

`AttributeError: module 'carla' has no attribute 'Client'`

修复方式是显式设置：

```bash
CARLA_EGG_PATH=/root/autodl-tmp/carla-repro/software/CARLA_0.9.8/PythonAPI/carla/dist/carla-0.9.8-py3.5-linux-x86_64.egg
```

首个失败日志已在远端旧输出目录保留为 `demo-attempt1-egg-missing.log`。新对话不要再次省略该变量。

---

## 6. 当前连接状态与恢复门禁

### 6.1 历史 SSH

历史连接命令：

```powershell
ssh -i SSH_KEY_PATH -p PORT TRAINING_HOST
```

2026-10-05 实测：`Connection refused`。因此远端当前状态为**未知**，不能声称 checkpoint、工作树、环境或进程仍然存在。

### 6.2 新对话必须先向用户取得的信息

1. 当前 AutoDL 实例是否已开机。
2. 新的 SSH host/port；用户名仍为 root 时也要确认。
3. 原数据盘是否仍挂载到 `/root/autodl-tmp`。
4. 如果换实例，是否已把 `/root/autodl-tmp/carla-repro` 迁移过去。

### 6.3 阻断条件

如果远端找不到最佳 checkpoint、原 dirty 工作树、VAE 或路线文件，**不要用本地旧仓库重新训练来冒充复跑**。本地当前没有 `latest.pt`/VAE 权重备份，只有视频、日志、审计和录像器。此时状态应为 `BLOCKED`，需要用户恢复/挂载原数据盘或提供 checkpoint 备份。

---

## 7. 新实例只读 preflight

下面命令在**直接 SSH 终端**执行。先把新地址连上，再执行；不要嵌入 PowerShell 多层转义。

```bash
set -u
ROOT=/root/autodl-tmp/carla-repro
WT=$ROOT/worktrees/paper-protocol-camera-curriculum-fix-v1
CK=$ROOT/runs/paper-protocol-camera-curriculum-fix-v1/ppo/diagnostics/town07-longrange-curr200-only-replay30-actionstd015-resume2112k-to2160k-v1/latest.pt
ROUTE=$WT/reproduction/routes/route-cycles.json
VAE=$WT/autoencoder/model/var_encoder_model.pth
REC_OLD=$ROOT/runs/paper-protocol-camera-curriculum-fix-v1/ppo/demo/town07-best2163k-start0-mean-video-v1/record_best_checkpoint_demo.py

hostname
date -Is
pwd
findmnt /root/autodl-tmp || true
df -h /root/autodl-tmp
nvidia-smi
pgrep -af 'CarlaUE4|paper_protocol_driver|paper_fix_town07_eval|record_best_checkpoint_demo' || true
test -d "$WT" && echo WORKTREE_PRESENT || echo WORKTREE_MISSING
test -f "$CK" && echo CHECKPOINT_PRESENT || echo CHECKPOINT_MISSING
test -f "$ROUTE" && echo ROUTE_PRESENT || echo ROUTE_MISSING
test -e "$VAE" && echo VAE_PRESENT || echo VAE_MISSING
test -f "$REC_OLD" && echo RECORDER_PRESENT || echo RECORDER_MISSING
git -C "$WT" rev-parse HEAD
git -C "$WT" status --short
sha256sum "$CK" "$ROUTE" "$(readlink -f "$VAE")" "$REC_OLD"+/root/autodl-tmp/carla-repro/envs/carla098-py37/bin/python3.7 -V
```

预期哈希：

- checkpoint：`3c460e096789125107a060bdf5dcfdd4e6c017ac917a95b398547cdea737d5c7`
- route：`8bdb63fc818bf4ee96e77afbd4cf4bd7390c6571a275832cee717d06b9502a3f`
- VAE：`e4235d63abad34730babb69e5393f916ae6b7ab69c720279b98179b563ed3525`
- recorder：`beaa5e6bf65efd9080ecd4310a8bdc1c1914ae1c21dbf38c7b14ea52cd345de2`

只要 checkpoint/route/VAE 任一哈希不符，就停止；不要用“文件名一样”代替内容一致性。

---

## 8. 一次性录像复跑流程

### 8.1 约束

- 不启动训练。
- 无训练/评估/录像进程时才启动 CARLA。
- 使用新输出目录；如果 `rerun-v1` 已存在，则使用 `rerun-v2`，绝不覆盖。
- 使用同一个 checkpoint、route、VAE、seed 和 action semantics。
- 完成后关闭本次启动的 CARLA。

### 8.2 准备全新输出目录

直接在 SSH 终端执行：

```bash
ROOT=/root/autodl-tmp/carla-repro
OUT=$ROOT/runs/paper-protocol-camera-curriculum-fix-v1/ppo/demo/town07-best2163k-start0-mean-video-rerun-v1
test ! -e "$OUT" || { echo "OUTPUT_EXISTS: $OUT"; exit 2; }
mkdir -p "$OUT"
cp $ROOT/runs/paper-protocol-camera-curriculum-fix-v1/ppo/demo/town07-best2163k-start0-mean-video-v1/record_best_checkpoint_demo.py "$OUT/"
sha256sum "$OUT/record_best_checkpoint_demo.py"
```

### 8.3 启动 CARLA 0.9.8

直接在 SSH 终端执行：

```bash
ROOT=/root/autodl-tmp/carla-repro
OUT=$ROOT/runs/paper-protocol-camera-curriculum-fix-v1/ppo/demo/town07-best2163k-start0-mean-video-rerun-v1

if pgrep -af 'CarlaUE4|paper_protocol_driver|paper_fix_town07_eval|record_best_checkpoint_demo' | grep -v 'pgrep -af'; then
  echo 'BUSY: training/evaluation/CARLA process exists'
  exit 3
fi

screen -dmS town07-best2163k-rerun-carla bash -lc "exec runuser -u carla098runner -- env HOME=$ROOT/runtime/carla-home XDG_RUNTIME_DIR=$ROOT/runtime/carla-home/.runtime SDL_VIDEODRIVER=offscreen SDL_HINT_CUDA_DEVICE=0 $ROOT/software/CARLA_0.9.8/CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low -carla-port=2000 >>$OUT/carla.log 2>&1"

for i in $(seq 1 45); do
  if timeout 2 bash -c '</dev/tcp/127.0.0.1/2000' 2>/dev/null; then
    echo CARLA_READY
    break
  fi
  sleep 1
done
pgrep -af CarlaUE4
```

如果远端没有 `carla098runner`，先检查旧实例的启动约定和目录权限；不要直接改变为 root 运行并声称协议相同。

### 8.4 启动单回合录像

直接在 SSH 终端执行：

```bash
ROOT=/root/autodl-tmp/carla-repro
WT=$ROOT/worktrees/paper-protocol-camera-curriculum-fix-v1
CK=$ROOT/runs/paper-protocol-camera-curriculum-fix-v1/ppo/diagnostics/town07-longrange-curr200-only-replay30-actionstd015-resume2112k-to2160k-v1/latest.pt
ROUTE=$WT/reproduction/routes/route-cycles.json
OUT=$ROOT/runs/paper-protocol-camera-curriculum-fix-v1/ppo/demo/town07-best2163k-start0-mean-video-rerun-v1
PY=$ROOT/envs/carla098-py37/bin/python3.7
EGG=$ROOT/software/CARLA_0.9.8/PythonAPI/carla/dist/carla-0.9.8-py3.5-linux-x86_64.egg

screen -dmS town07-best2163k-rerun-video bash -lc "env PYTHONDONTWRITEBYTECODE=1 CARLA_EGG_PATH=$EGG $PY $OUT/record_best_checkpoint_demo.py --project-root $WT --town Town07 --checkpoint $CK --output-gif $OUT/town07-best2163k-start0-mean-rerun.gif --output-json $OUT/demo.json --track paper-protocol --route-file $ROUTE --route-laps 3 --episode-length 7500 --seed 0 --action-std 0.15 --width 480 --height 270 --sensor-tick 0.1 --max-frames 900 >$OUT/demo.log 2>&1; printf '%s\n' \"\$?\" >$OUT/exit-code.txt"
```

启动后立即给用户的进度命令（直接在 SSH 终端执行）：

```bash
tail -f /root/autodl-tmp/carla-repro/runs/paper-protocol-camera-curriculum-fix-v1/ppo/demo/town07-best2163k-start0-mean-video-rerun-v1/demo.log
```

`demo.log` 在驾驶阶段可能为空，因为 Python 输出缓冲；同时用下面命令判断健康，不要把空日志当成卡死：

```bash
pgrep -af record_best_checkpoint_demo.py
nvidia-smi
ps -C python3.7 -o pid,etime,pcpu,rss,stat,args | grep record_best_checkpoint_demo || true
```

### 8.5 完成验收

直接在 SSH 终端执行：

```bash
OUT=/root/autodl-tmp/carla-repro/runs/paper-protocol-camera-curriculum-fix-v1/ppo/demo/town07-best2163k-start0-mean-video-rerun-v1
cat "$OUT/exit-code.txt"
cat "$OUT/demo.log"
cat "$OUT/demo.json"
file "$OUT/town07-best2163k-start0-mean-rerun.gif"
ls -lh "$OUT/town07-best2163k-start0-mean-rerun.gif"
sha256sum "$OUT/town07-best2163k-start0-mean-rerun.gif"
```

验收条件：

1. `exit-code.txt` 为 `0`。
2. `demo.log` 有 `AUTHOR_POLICY_DEMO_COMPLETE`。
3. `demo.json` checkpoint SHA 为指定值。
4. `actor_action=deterministic_mean`。
5. `vae_latent=seeded_reparameterized_sample`。
6. GIF 非空，480×270，预计 900 帧、100 ms/帧。
7. 首/中/尾帧非黑屏、非冻结；帧间有明显差异。
8. 记录实际 waypoint、steps、reward、termination_reason；不要求与首次运行完全相同，因为 VAE/CARLA 存在随机性和异步性。

### 8.6 关闭本次 CARLA

先关闭 screen，再按实际 PID 处理残留。只能终止本次启动、命令行与上述路径一致的进程。

```bash
screen -S town07-best2163k-rerun-carla -X quit 2>/dev/null || true
sleep 3
pgrep -af CarlaUE4 || true
```

如果仍有残留，先用 `ps -o pid,ppid,pgid,sid,cmd -p <PID...>` 核对，再对精确 PID 发送 `TERM`。不要使用宽泛的 `pkill -9 python`。

---

## 9. 复跑后如何比较

建立下面的小表，不要只说“视频看起来不错”。

| 指标 | 首次 baseline 视频 | 新复跑 | 解释 |
|---|---:|---:|---|
| checkpoint SHA | `3c460e...5c7` | 待填 | 必须一致 |
| seed | 0 | 0 | 必须一致 |
| steps | 4222 | 待填 | 生存步数 |
| waypoint index/delta | 924 | 待填 | start0 前进距离 |
| 三圈 completion | 26.80% | 待填 | 分母 3448 |
| reward | 6743.07 | 待填 | 仅同协议内比较 |
| termination | offroad | 待填 | collision/offroad/timeout/route_complete |
| lane deviation | 0.6365 | 待填 | 终止记录 |
| camera callbacks | 2410 | 待填 | 录像覆盖证据 |
| retained frames | 900 | 待填 | 预计一致 |

单次复跑的目的：确认 artifact、环境和展示路径可重复运行，并再次获得 A0 展示结果。它无需跑满三圈；同时，单回合不能估计总体成功率或证明收敛。

---

## 10. 论文 baseline 的正式定义

### 10.1 可直接放入论文“基线方法”小节的草稿

> 为评估后续改进模块的有效性，本文首先构建基于 VAE-PPO 的内部对照基线。该基线在 CARLA 0.9.8 的 Town07 环境中运行，采用固定路线和连续控制。相机输出由 BGRA 格式转换为 RGB HWC，并归一化为 float32 CHW 输入冻结的变分自编码器；VAE 输出的 95 维随机潜变量与油门、归一化速度、上一时刻转向、带符号横向偏差和带符号航向误差组成策略状态。控制策略采用 PPO，训练阶段每 10 个完整回合执行一次更新，并结合课程起点与周期性 start0 回放缓解长路线上的局部过拟合和灾难性遗忘。为保证感知—动作时序一致性，基线使用控制确认后的新世界帧作为下一状态。该方案记为 A0，并作为后续各创新模块及其组合的统一对照。

这段是方法描述，不是结果结论；最终论文应在实验设置表中补上硬件、种子数、评估回合数和正式评价指标。

### 10.2 baseline 中包含的项目工程修复

A0 不是作者原始代码逐字运行，包含以下已验证修复/设计：

1. CARLA BGRA → RGB HWC。
2. VAE 输入 float32 CHW/255。
3. 五维导航状态字段修正与归一化。
4. 控制确认后的严格 post-action 相机/状态/奖励时序。
5. PPO 动作标准差与 covariance 的一致语义。
6. 完整 checkpoint：policy、old policy、optimizer、RNG、计数、课程状态和空 buffer 边界。
7. progress reward scale=5。
8. curriculum spacing=200（有效 204）。
9. 每 30 回合一次 start0 replay。
10. 无动态车辆/行人、无头 CARLA 运行适配。

因此论文中应称为“本文实现的工程化 VAE-PPO baseline”，不要称为“原作者 baseline”。如果需要作者源码结果，应另设 `Author` 行并用独立协议复跑。

### 10.3 作为消融实验 A0

后续用户给出创新点后，建议使用以下结构：

| 实验 | Baseline | 创新模块1 | 创新模块2 | 创新模块3 | 说明 |
|---|:---:|:---:|:---:|:---:|---|
| A0 | ✓ |  |  |  | 本文内部基线，即本交接模型 |
| A1 | ✓ | ✓ |  |  | 只加入模块1 |
| A2 | ✓ |  | ✓ |  | 只加入模块2 |
| A3 | ✓ |  |  | ✓ | 只加入模块3 |
| A4 | ✓ | ✓ | ✓ |  | 两模块组合 |
| Full | ✓ | ✓ | ✓ | ✓ | 完整方法 |

每个 A1/A2/A3 只能改变对应模块。必须固定：

- Town07 地图和 route SHA；
- VAE SHA（除非创新点本身就是视觉编码器）；
- 相机预处理和时序语义；
- 训练预算、种子集合和 checkpoint 选择规则；
- 动态交通数量；
- 评估 action semantics；
- 每个 seed 的评估回合数；
- 输出目录命名和不覆盖规则。

如果创新点改变 VAE、状态、奖励、采样分布或训练预算，表格必须把它作为显式变量，不能仍说“其余完全相同”。

---

## 11. 论文正式实验建议（尚未执行）

下面是建议协议，不是已有结果。

### 11.1 训练统计

- 至少 3 个独立训练 seed；资源允许时 5 个。
- 相同 environment、路线、训练 timestep 预算和 checkpoint 选择规则。
- 报告均值、标准差，以及单 seed 分布，不只选最好视频。
- 保存每个 seed 的完整 manifest、Git/source hash、环境 lock、checkpoint SHA。

### 11.2 评估统计

- 每个训练 seed 至少 10 个 start0 回合。
- baseline 和创新方法使用相同评估种子集合。
- 推荐 actor mean action；VAE sampled latent 需固定并记录 seed。
- 如果同时报告 stochastic policy，必须单列，不与 mean-action 混合。

### 11.3 主指标

1. start0 route completion（% 或 waypoint delta）。
2. 固定评估长度内的路线完成率；`route_complete` 率可作为可选补充指标，而非 baseline 准入门槛。
3. collision、offroad、timeout、stall 的终止分布。
4. 行驶步数或仿真时间。
5. 横向偏差和航向误差。
6. reward 作为次要指标，因为 A0 使用 progress shaping，不能跨奖励定义直接比较。
7. 推理速度、参数量或计算量（若创新点影响模型复杂度）。

### 11.4 后续正式统计仍需补充的空白

- A0 多 seed 正式评估均值/标准差；
- 固定评估预算下的 start0 路线完成率分布；
- 相同训练预算下 A0 与未来创新方法的统计显著性；
- 作者原始权重在完全相同协议下的对照。

这些用于增强论文实验的统计可信度，但“连续三次全路线”不再是本项目的必做项。所有待填结果必须实跑，不能从录像或训练日志推断。

---

## 12. 已知局限与论文讨论点

1. **高方差和遗忘**：L03 短窗口最好，但同参延长后 start0 明显退化。
2. **训练分布失衡**：每次 full-batch update 可能被单个长 episode 或局部课程起点支配。
3. **VAE 随机性**：同一图像每次产生随机 latent，会给 actor 引入明显动作方差。
4. **路线协议差异**：当前环境保留三圈闭环配置，但论文内部 baseline 不以跑满三圈为门槛；应报告实际固定预算和路线进度。
5. **展示与正式评价不同**：视频使用 actor mean action，但仍使用 sampled VAE；单回合不能代表成功率。
6. **代码可追溯性不足**：关键 v4 运行语义来自 dirty worktree，HEAD 不能单独重建字节级源码。
7. **reward 可比性**：progress shaping 占比较大，跨不同奖励定义不能只比较累计 reward。

这些局限并不妨碍把 A0 用作内部消融基线，但要求所有后续实验锁定同一协议并完整保存源码快照。

---

## 13. 新对话完成复跑后的交付清单

- [ ] 当前 SSH 地址和连接时间。
- [ ] hostname、GPU、磁盘、环境版本。
- [ ] 工作树 HEAD 和 dirty 状态，不做清理。
- [ ] checkpoint/route/VAE/recorder 四个 SHA。
- [ ] 无训练/评估重叠证据。
- [ ] 新的唯一输出目录。
- [ ] CARLA 启动日志和 PID/命令。
- [ ] 录像进度命令。
- [ ] `exit-code.txt=0`。
- [ ] `demo.json`、`demo.log`、GIF。
- [ ] GIF 帧数、尺寸、帧时长、SHA。
- [ ] 首/中/尾帧可视检查。
- [ ] steps、waypoint、completion、reward、终止原因。
- [ ] 与首次录像的对比表。
- [ ] 本地下载目录和文件哈希。
- [ ] 本次启动的 CARLA 已关闭。
- [ ] 明确没有启动训练、没有覆盖旧结果。

---

## 14. 本项目现有审计资料

优先阅读：

1. `TOWN07_TRAINING_LINEAGE_AUDIT_ZH.md`：从随机策略到 2.2M 的代码、参数、checkpoint 和判断全谱系。
2. `LONG_RANGE_DIRECTION_REVIEW_ZH.md`：VAE 随机性、PPO batch 分布、路线差异和状态别名诊断。
3. `reproduction_artifacts/town07_best2163k_start0_mean_video_v1/demo.json`：首次最佳效果录像的机器可读结果。
4. `reproduction_artifacts/town07_best2163k_start0_mean_video_v1/town07-best2163k-start0-mean.gif`：首次展示视频。
5. `.codex-tmp/record_best_checkpoint_demo.py`：兼容 v4 复合 checkpoint 的录像器副本。

---

## 15. 最终交接结论

当前已经固定为论文内部 baseline/消融 A0 的，是 L03 在 2,162,973 timestep 的 `paper-protocol-ppo-v4` checkpoint。它是目前证据最好的**短窗口策略点**，并已经完成一次 start0 mean-action 视频演示：前进 924 waypoint、4222 steps，最终 offroad；最后 90 秒录像有效。对本论文而言，这个结果已经满足 baseline 建立要求，不需要再以原论文三圈或全路线完成作为准入条件。

下一次新对话只需在恢复的数据盘上按同一协议再跑一个回合录像并对比，不应自动训练、不应改参数，也不需要追求三圈完成。待用户给出论文创新点后，再以 A0 为固定对照设计 A1/A2/Full；正式论文比较采用同预算、同种子集合和同协议即可。
