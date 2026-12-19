# 复核记录与启动新实验

以下示例在 Linux Bash 中从仓库根目录开始。历史主线使用 Ubuntu 22.04、Python 3.10、PyTorch 2.5.1 + CUDA 12.4、NumPy 1.26.4 和 CARLA 0.9.16。离线复核只需要 Python 3.10 或更新版本。

```bash
git clone https://github.com/hadunpurageruwini513-afk/Brian-CARLA-RL-Autonomous-Driving.git
cd Brian-CARLA-RL-Autonomous-Driving
python3 tools/audit_town07.py
```

## 下载哪些文件

[Release v1.0.0](https://github.com/hadunpurageruwini513-afk/Brian-CARLA-RL-Autonomous-Driving/releases/tag/v1.0.0) 里的压缩包都从仓库根目录解压。请先对照 [校验清单](../SHA256SUMS) 核验下载。权重文件涉及 Python 反序列化，只加载可信来源。

| 文件 | 内容 |
|---|---|
| modern-models.zip | 14 个文件，含现代 VAE 和本地保留的几批历史 PPO 权重。离线算法测试需要其中的编码器。 |
| town07-demos.zip | 9 个历史 GIF/MP4，按各次运行放回 reproduction_artifacts。 |
| upstream-weights.zip | 旧版 VAE、预训练 PPO/DDQN 及历史恢复文件。 |
| vae-images.zip | autoencoder/dataset 下 14,000 张图像和 reconstructed 下 2,000 张重建图，来自上游。未包含现代 BC 专家轨迹。 |
| upstream-figures.zip | 上游 info 目录的图表和示例 GIF。原论文见 [上游项目](https://github.com/idreesshaikh/Autonomous-Driving-in-Carla-using-Deep-Reinforcement-Learning)。 |

完整下载可用 `gh release download v1.0.0 --pattern '*.zip'` 和 `sha256sum -c SHA256SUMS`。若只做现代实验，使用下列命令。

```bash
curl -fL -o modern-models.zip https://github.com/hadunpurageruwini513-afk/Brian-CARLA-RL-Autonomous-Driving/releases/download/v1.0.0/modern-models.zip
grep '  modern-models.zip$' SHA256SUMS | sha256sum -c - && unzip -n modern-models.zip
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r a0_modern/requirements.txt
(cd a0_modern && python -m unittest test_a0_modern_contracts test_innovations_contracts test_manual_curriculum_contracts)
```

CPU 测试可跳过 CUDA 专用安装行。发布时在 Windows、Python 3.12、CPU 环境验证了这 12 项测试。请指定上面的测试模块，部分历史 test 脚本在导入时就连接仿真器。没有在本次发布中重跑闭环训练。

## 连接 CARLA，先做一次短评估

另行准备含 Town07 地图和 PythonAPI 的 CARLA 0.9.16。用普通用户在独立终端运行 `./CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low -carla-port=2000`。下列命令默认连接 localhost 的 2000 端口。地图加载会影响同一仿真实例，采集、训练、评估和录像需要串行。

```bash
P="$PWD/a0_modern"
R="$P/reproduction/routes/route-cycles.json"
mkdir -p experiments
O=$(mktemp -d "$PWD/experiments/town07-XXXXXXXX")
CK="$PWD/reproduction_artifacts/a0_modern_final_baseline/best.pt"
python "$P/evaluate_a0_modern.py" --project-root "$P" --town Town07 \
  --checkpoint "$CK" --route-file "$R" --episodes 1 --episode-length 200 \
  --output-json "$O/smoke.json" --disable-dual-stream --disable-guardrail-clamp
```

示例使用历史权重 FE12B543，只检查流程。首页矩阵中的四个检查点与它的 SHA-256 均不同。请保留本终端的 P、R、O 变量用于后续命令。训练输出请使用全新目录。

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

下面的例子固定使用每组 latest.pt。记录中曾同时出现 latest 和 best，若要做正式比较，应预先固定选模规则。每个开关组合使用独立 JSON 文件，避免评估器按检查点哈希恢复了其他配置的记录。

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

## 发布范围

源码以本地工作树快照为准。未分发云端环境、CARLA 二进制、私人运维说明、原论文副本、临时缓存、快捷方式、Git 内部历史或重复整包备份。旧脚本中的绝对路径是历史上下文。下载模型和录像后，可在 reproduction_artifacts/a0_modern_final_baseline 下核对 CHECKSUMS.sha256。该目录的论文说明已移除本机路径，清单中相应文档的哈希已更新。
