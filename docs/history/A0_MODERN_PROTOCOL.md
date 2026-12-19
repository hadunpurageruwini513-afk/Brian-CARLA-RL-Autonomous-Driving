> 历史记录 · 已脱敏。运行状态与方法描述以当时版本为准。评估口径与更正见 [当前说明](../../README.md)。

# CARLA Town07 A0-Modern 正式训练预注册协议 (Pre-Registration Protocol)

> **文档状态**：`PROTOCOL_PRE_REGISTERED / AWAITING_USER_CONFIRMATION`  
> **编制依据**：`CARLA_TOWN07_A0_MODERN_EXECUTION_WORKFLOW_ZH.md` (Gate G5)  
> **制定时间**：2026-10-05 18:40  

---

## 1. 实验身份与资产锁定 (Identity & Assets)

- **基线版本**：`A0-modern-formal` (面向学位论文内部基线)
- **仿真平台**：CARLA 0.9.16 (Linux Vulkan 离屏渲染，Xvfb `:99`, 端口 2000)
- **硬件配置**：AutoDL NVIDIA GeForce RTX 4090 D (24GB 显存) / Driver 580.105.08 / CUDA 13.0
- **软件环境**：Ubuntu 22.04.4 LTS / Python 3.10.22 / PyTorch 2.5.1+cu124 / NumPy 1.26.4
- **测试赛道**：Town07
- **路线定义**：`route-cycles.json` (SHA-256: `8bdb63fc818bf4ee96e77afbd4cf4bd7390c6571a275832cee717d06b9502a3f`)
  - 全环航点总数：1,150 waypoints (全长约 1,148.8 米)
- **视觉特征提取器**：冻结权重 `var_encoder_model.pth` (SHA-256: `6e765f9e373451b26072f2aea903841951547ff81cbebc7dccadd2ce4b64a4a4`)
  - 编码结构：Conv2d 4层 -> Latent 95-D
- **策略初始化**：**随机高斯策略初始化 (Random PPO Init, Seed 0)**，不加载任何旧训练权重或旧 smoke。

---

## 2. 训练预算与停止准则 (Budget & Stopping Criteria)

- **总环境步预算 (Total Timesteps)**：严格设定为 **2,200,000 steps (2.2M steps)**
- **更新周期 (Episodes per Update)**：每 **10 个完整回合 (10 episodes)** 触发一次 PPO 参数更新 (7 epochs)
- **规划回合数**：预计需要约 **6,000 ~ 7,000 episodes** (约 600 ~ 700 次 PPO 更新)
- **停止规则**：
  - 严格以累计环境步达到 2,200,000 步为唯一停止依据；
  - 必须在最后一个完整更新边界（10 episodes 边界）收敛并保存最终检查点；
  - **绝不**因为已跑数百回合或早期曲线暂时波动而提前终止。
- **终极考核目标**：策略具备连续长程弯道自适应控制能力，**至少达成完整跑完 1 圈 (1,150 航点，1.15 km) 无出界脱轨**。

---

## 3. 实测步速与资源/费用预算 (Measured Throughput & Resource Forecast)

通过刚刚在 RTX 4090 D 真实 CARLA 环境完成的 Gate G6 完整 PPO Update Smoke 实测数据：

| 项目 | 实测参数 / 测算值 | 说明 |
| :--- | :--- | :--- |
| **实测采样步速 (Rollout FPS)** | **12.42 steps/s** | 466 步实测耗时 37.52 秒 |
| **实测 PPO 学习更新耗时** | **0.22 秒 / update** | 7 epochs PyTorch GPU 反向传播 |
| **端到端净吞吐率 (Net FPS)** | **12.35 steps/s** | 包含环境仿真、相机采帧、VAE前向与PPO更新 |
| **每小时推进步数** | **44,460 steps / 小时** | 12.35 × 3600 |
| **2.2M 步预估总训练时长** | **约 49.5 小时 (约 2.06 天)** | 持续不间断运行测算 |
| **AutoDL 算力单价** | **约 ￥2.0 ~ ￥2.4 / 小时** | AutoDL RTX 4090 D 实例标准单价 |
| **预估总电费/租赁成本** | **约 ￥99 ~ ￥119 元** | 49.5 小时连续运行总花费 |
| **当前数据盘可用容量** | **14.0 GB** | `/root/autodl-tmp` 挂载点 |
| **预估训练峰值磁盘需求** | **约 185 MB ~ 250 MB** | 仅消耗可用磁盘空间的 1.5% |

### 磁盘占用分解：
- `latest.pt` (安全覆盖更新): ~7.5 MB
- `best.pt` (历史最高得分模型): ~7.5 MB
- `milestone-steps-XXXXXXX.pt` (每 100k 步保存 1 个里程碑副本，共 22 个): ~165 MB
- `episode_metrics.json` (~7,000 回合遥测): ~1.5 MB
- `train.log` (控制台输出日志): ~10 MB
- **磁盘安全评估**：无任何磁盘溢出风险。

---

## 4. 探索噪声日程与课程设置 (Schedule & Curriculum)

- **动作噪声标准差日程**：
  - $0 \sim 1,000,000$ 步：$\sigma = 0.20$ (充分探索)
  - $1,000,000 \sim 2,200,000$ 步：$\sigma = 0.10$ (收敛微调)
- **起点回放机制 (Replay Frequency)**：
  - 每隔 3 个回合强制重置至起点 `Waypoint 0` 检验全路线连贯性；
  - 其余回合自探索前沿课程航点（Curriculum Waypoint）深入探索；
- **动力学辅助与制动限速器**：
  - 转向阻尼混合：$\alpha = 0.35$ 平滑瞬态侧向力；
  - 急弯动态制动：车速超过 22 km/h 或偏角 $>12^\circ$ 且车速 $>15$ km/h 时触发阻尼制动，防止高速失控。

---

## 5. 故障恢复与安全机制 (Fault Tolerance & Recovery)

1. **原子保存 (Atomic Write)**：检查点采用 `.tmp` 写入后原子替换，防止断电导致权重损坏。
2. **完整状态包含**：每个检查点均完整序列化：
   - 策略网络与旧策略网络参数 (`policy_state_dict`, `old_policy_state_dict`)
   - 优化器状态 (`optimizer_state_dict`)
   - 随机数生成器完整状态 (`rng`: Python, NumPy, PyTorch CPU & CUDA)
   - 课程航点进度与累计步数/回合数
3. **技术中断恢复 (Resume Policy)**：
   - 若遇到 CARLA 断连、网络闪断或主机重启，保存中断日志，并通过 `--resume <latest.pt>` 从同一次运行的最后一个安全检查点无缝恢复；
   - **严格禁止从零重跑**，确保 2.2M 步预算连续累加。

---

## 6. 启动与监控命令 (Execution & Monitoring Commands)

### 6.1 后台 Screen 训练执行命令
```bash
cd /root/autodl-tmp/carla-thesis/a0_modern
mkdir -p /root/autodl-tmp/carla-thesis/runs/a0_modern_formal_seed0

screen -dmS carla_train bash -lc "
cd /root/autodl-tmp/carla-thesis/a0_modern && \
/root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124/bin/python train_a0_modern.py \
  --project-root /root/autodl-tmp/carla-thesis/a0_modern \
  --town Town07 \
  --output-dir /root/autodl-tmp/carla-thesis/runs/a0_modern_formal_seed0 \
  --route-file /root/autodl-tmp/carla-thesis/a0_modern/reproduction/routes/route-cycles.json \
  --seed 0 \
  --total-timesteps 2200000 \
  --episodes-per-update 10 \
  --action-std-initial 0.20 \
  --action-std-after-switch 0.10 \
  --action-std-switch-timestep 1000000 \
  --checkpoint-frequency 100 \
  --route-start-replay-frequency 3 \
  --route-laps 3 \
  --progress-reward-scale 5.0 \
  --terminal-penalty 10.0 \
  > /root/autodl-tmp/carla-thesis/runs/a0_modern_formal_seed0/train.log 2>&1
"
```

### 6.2 实时监控与检查命令 (可在本地或远程终端执行)
```bash
# 1. 实时查看训练输出日志
tail -f /root/autodl-tmp/carla-thesis/runs/a0_modern_formal_seed0/train.log

# 2. 查看最新进度统计与已跑步数
tail -n 20 /root/autodl-tmp/carla-thesis/runs/a0_modern_formal_seed0/train.log | grep -E "TRAIN_EPISODE|PPO_UPDATE"
```
