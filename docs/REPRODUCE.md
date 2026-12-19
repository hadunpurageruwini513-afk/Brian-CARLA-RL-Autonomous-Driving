# 复核记录与启动新实验

以下示例在 Linux Bash 中从仓库根目录开始。历史主线使用 Ubuntu 22.04、Python 3.10、PyTorch 2.5.1 + CUDA 12.4、NumPy 1.26.4 和 CARLA 0.9.16。离线复核只需要 Python 3.10 或更新版本。

```bash
git clone https://github.com/hadunpurageruwini513-afk/Brian-CARLA-RL-Autonomous-Driving.git
cd Brian-CARLA-RL-Autonomous-Driving
python3 tools/audit_town07.py
```

## 下载与核验

[Release v1.1.0](https://github.com/hadunpurageruwini513-afk/Brian-CARLA-RL-Autonomous-Driving/releases/tag/v1.1.0) 的文件按用途拆分。ZIP 内的路径均相对仓库根目录。

| 文件 | 用途 |
|---|---|
| encoder.zip | 冻结的 95 维编码器，供现代线离线测试和评估使用。 |
| ppo-checkpoints.zip | 4 条历史训练记录对应的 10 个 PPO 检查点。V3 没有单独的十回合评估。 |
| driving-demos.zip | 3 段早期现代版 PPO 演示和 2 段上游权重演示，只供定性查看。 |
| upstream-reference.zip | 上游 Town07 策略和上游地图底图。 |
| vae-reconstruction.zip | 含解码器的完整 VAE 权重。此包不提供独立测试集。 |

[校验清单](../SHA256SUMS) 固定压缩包哈希。[证据清单](evidence.json) 还固定了每个成员的哈希。以下检查只读取文件，使用 Python 3.10 或更新版本，无需加载 PyTorch 模型。请使用空的下载目录，避免混入旧版附件。

```bash
D=$(mktemp -d)
gh release download v1.1.0 --repo hadunpurageruwini513-afk/Brian-CARLA-RL-Autonomous-Driving --pattern '*.zip' --dir "$D"
python3 tools/audit_town07.py --assets-dir "$D"
python3 -m unittest discover -s tools -p 'test_audit_town07.py'
```

需要执行现代线时，在新的检出目录核验成功后继续。权重涉及 Python 反序列化，只加载可信来源。演示和上游参考包是可选附件。

```bash
unzip -n "$D/encoder.zip"
unzip -n "$D/ppo-checkpoints.zip"
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r a0_modern/requirements.txt
(cd a0_modern && python -m unittest test_a0_modern_contracts test_innovations_contracts test_manual_curriculum_contracts)
```

离线测试需要 CARLA Python 包，无须启动仿真服务器。发布前在 Windows 的 Python 3.12、PyTorch 2.5.1 CPU、CARLA Python 0.9.16 环境验证了上述 12 项测试。请指定列出的模块，部分历史脚本导入时即连接仿真器。

## 连接 CARLA，先做一次短评估

另行准备含 Town07 地图和 PythonAPI 的 CARLA 0.9.16。用普通用户在独立终端运行 `./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low -carla-port=2000`。下列命令默认连接 localhost 的 2000 端口。地图加载会影响同一仿真实例，采集、训练、评估和录像需要串行。

```bash
P="$PWD/a0_modern"
R="$P/reproduction/routes/route-cycles.json"
mkdir -p experiments
O=$(mktemp -d "$PWD/experiments/town07-XXXXXXXX")
CK="$PWD/reproduction_artifacts/a0_modern_v2_lap/best.pt"
python "$P/evaluate_a0_modern.py" --project-root "$P" --town Town07 \
  --checkpoint "$CK" --route-file "$R" --episodes 1 --episode-length 200 \
  --output-json "$O/smoke.json" --disable-dual-stream --disable-guardrail-clamp
```

示例使用 V2 的历史权重 d299c5f2，只检查流程。这是用当前代码进行的新运行，不应写回历史记录。请保留本终端的 P、R、O 变量用于后续命令。训练输出请使用全新目录。

## 采集仿真示范与训练 BC

把 CARLA_ROOT 改为本机的绝对安装路径，确认 PythonAPI/carla/agents 存在。专家采集器当前将 speed-cap-ms 直接与 km/h 速度值比较，保留参数 12 用于延续代码行为。

```bash
CARLA_ROOT=/opt/CARLA_0.9.16
python "$P/collect_carla_behavior_expert.py" --project-root "$P" \
  --carla-pythonapi "$CARLA_ROOT/PythonAPI/carla" --route-file "$R" \
  --output-dir "$O/expert" --behavior normal --speed-cap-ms 12 \
  --starts 0 200 400 600 800 1000 --repeats 3 --max-steps 1500 --seed 2000
python "$P/train_carla_expert_bc.py" --project-root "$P" \
  --data-dir "$O/expert" --output-dir "$O/bc" --seed 0
BC="$O/bc/bc_policy.pt"
```

## 分组训练与配对评估

下例统一使用 432,747 步作为**新实验示例预算**。原 G2 脚本目标为 432,747 步，A-v2 启动脚本目标为 450,000 步。训练在完整更新边界保存，实际步数以运行记录为准。先定义数组，再逐条运行需要的组。

```bash
train=(python "$P/train_a0_modern.py" --project-root "$P" --town Town07
       --route-file "$R" --seed 0 --total-timesteps 432747 --episodes-per-update 10
       --progress-reward-scale 5 --route-start-replay-frequency 3 --route-laps 3)
"${train[@]}" --output-dir "$O/g1"
"${train[@]}" --output-dir "$O/g2" --initial-policy "$BC"
"${train[@]}" --output-dir "$O/a2" --initial-policy "$BC" \
  --enable-adaptive-kl --expert-policy-path "$BC" --beta-kl 0.5 --lambda-curv 2
```

下面的例子固定使用每组 latest.pt。正式比较应预先固定选模规则。每个开关组合使用独立 JSON 文件，避免评估器按检查点哈希恢复了其他配置的记录。

```bash
eval_cmd=(python "$P/evaluate_a0_modern.py" --project-root "$P" --town Town07
          --route-file "$R" --episodes 10 --seed-start 1000 --episode-length 7500 --route-laps 3)
for group in g1 g2 a2; do
  "${eval_cmd[@]}" --checkpoint "$O/$group/latest.pt" --disable-dual-stream \
    --disable-guardrail-clamp --output-json "$O/$group-base.json"
done
for group in g2 a2; do
  "${eval_cmd[@]}" --checkpoint "$O/$group/latest.pt" --enable-dual-stream \
    --disable-guardrail-clamp --output-json "$O/$group-mix.json"
  "${eval_cmd[@]}" --checkpoint "$O/$group/latest.pt" --enable-dual-stream \
    --enable-guardrail-clamp --output-json "$O/$group-b.json"
done
```

## 独立的分段课程与录像

在新目录启动直道阶段。阶段文件只允许依次由 straight 切换到 curve 再切换到 full，训练器在更新边界读取文件。旧的 180 和 300 回合权重缺失，因此下面从头开始。

```bash
printf 'straight\n' > "$O/stage.txt"
python "$P/train_ppo_manual_curve_fork.py" --project-root "$P" --town Town07 \
  --route-file "$R" --curriculum-plan "$P/reproduction/manual_balance_from_ep180_v1.json" \
  --stage-control-file "$O/stage.txt" --output-dir "$O/course" \
  --total-timesteps 300000 --seed 0 --progress-reward-scale 5
```

需要切换时，在另一个终端把同一份 stage.txt 更新为下一阶段名。独立录像示例使用前面的历史策略，录像器未暴露 B 开关。

```bash
python "$P/record_a0_modern_demo.py" --project-root "$P" --town Town07 \
  --track paper-protocol --route-file "$R" --checkpoint "$CK" \
  --output-gif "$O/demo.gif" --output-json "$O/demo.json" --max-frames 900
```

## 记录新实验

每次保存配置、代码提交及未提交差异、原始模型、VAE、路线与专家轨迹哈希。每回合分别记录训练种子、评估种子、实际起点和终点、仿真时间、终止原因、逐步轨迹与原始视频帧号。失败和中断也要保留。对相同权重切换执行控制时，应保持共同的仿真步长、动作频率、起点和预算。

[历史数据说明](history/CARLA_TOWN07_ACADEMIC_AUDIT_REPORT_ZH.md)列出本次发布能核查的范围。配置与历史运行代码版本可能不同，不保证重新运行能得到相同数值。旧版图像划分有训练和测试重复，本版没有把它作为独立评测数据发布。
