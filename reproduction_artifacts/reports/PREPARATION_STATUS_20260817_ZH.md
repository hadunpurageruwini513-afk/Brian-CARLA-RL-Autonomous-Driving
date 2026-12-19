# CARLA 论文复现准备状态（2026-08-17）

## 当前状态

- SETUP_COMPLETE
- SMOKE_TEST_PASSED
- PARTIAL
- 尚未达到 SOURCE_BASELINE_REPRODUCED 或 PAPER_PROTOCOL_REPRODUCED。

## 固定对象

- 官方仓库：idreesshaikh/Autonomous-Driving-in-Carla-using-Deep-Reinforcement-Learning
- 官方基线 SHA：b8ea058223b01200e18ae3335f808664f76d73d2
- source-faithful 本地提交：5a8581202
- paper-protocol 本地提交：f54cc1143
- 两个提交均只存在于 YC10 本地，未推送远程。

## 环境

- Ubuntu 20.04.4 / glibc 2.31
- Python 3.7.16
- PyTorch 1.12.0+cu113 / torchvision 0.13.0+cu113
- CARLA client/server 0.9.8
- RTX 3080 Ti 12GB / driver 535.104.05
- Ubuntu 20.04 与 RTX 3080 Ti 是兼容替代环境，不宣称为作者原始配置。

## 已通过

- 官方 Git 历史 47/47 commits 水合完整，git fsck 通过。
- CARLA Town02/Town07、RPC、语义相机、无头 GPU 渲染与 1 小时服务稳定性通过。
- Town02 自然闭环 1079 点，Town07 自然闭环 1150 点；均可连续三圈，无瞬移。
- VAE 两轮连续训练与 1+resume 等价性通过。
- 论文轨 PPO 首次更新、恢复、50k 阶梯和强 checkpoint 通过。
- 两条最终补丁均从官方 SHA 干净重放，Python 3.7 AST、JSON 和逐字节补丁比较通过。
- 两个 Git worktree 已提交且保持干净。

## 作者权重单回合 smoke（非正式统计）

| 轨道 | 城市 | reward | completion | steps | termination |
|---|---:|---:|---:|---:|---|
| source-faithful | Town07 | 2278.934 | 0.1041 | 3973 | offroad |
| paper-protocol | Town07 | 5347.142 | 0.0621（三圈） | 7500 | timeout |
| source-faithful | Town02 | 157.845 | 0.0436 | 773 | collision |
| paper-protocol | Town02 | 66.269 | 0.0037（三圈） | 287 | collision |

- 四次运行均不录视频；正式评估与演示视频必须分开。
- smoke 只证明执行路径，不用于宣称复现论文指标。

## 已完成的 burn-in

- 严格 3600 秒隔离 burn-in：Town07 paper-protocol，从 52,371 steps 训练到 268,464 steps。
- screen 会话已按 3600 秒结束；训练负载通过，外部 SIGINT 关停有传感器回调警告。
- 输出：/root/autodl-tmp/carla-repro/runs/paper-protocol/burn-in/town07-1h-walltime

## 尚未完成

- VAE 正式 50 epoch。
- 独立 12 小时吞吐测试。
- Town07/Town02 各 2,000,000 steps 正式训练。
- 每个最终模型 30 回合无视频正式评估。
- 因此总体状态必须保持 PARTIAL。

## 关键产物

- 差异表：/root/autodl-tmp/carla-repro/evidence/reports/PAPER_SOURCE_PROTOCOL_DIFF_ZH.md
- 环境与硬件：/root/autodl-tmp/carla-repro/manifests/final/
- 最终补丁：/root/autodl-tmp/carla-repro/patches/final/
- 固定 VAE 划分：/root/autodl-tmp/carla-repro/runs/paper-protocol/vae/splits/
- Town02 smoke：/root/autodl-tmp/carla-repro/runs/source-faithful/smoke/town02-author-latest-seed0 和 /root/autodl-tmp/carla-repro/runs/paper-protocol/smoke/town02-author-latest-seed0

## 2026-08-17 最终补充

- paper-protocol 最终本地提交：f54cc1143（包含 d10f99241 核心协议提交与独立演示录制器）。
- 严格 3600 秒 Town07 burn-in 已完成：52,371 → 268,464 steps，episode 350，update 35。
- burn-in 全程无 non-finite、OOM、RPC 或训练异常；最后 checkpoint buffer 全空且 policy/old_policy 相等。
- 外部 timeout 的 SIGINT 在传感器回调退出时打印 core-dump 警告，但未留下 core 文件，CARLA actor 清理为 0；记录为训练负载通过、关停警告。
- 独立 Town07 论文轨演示 GIF 已完成：480x270、180 帧、100ms/帧、17MB；控制结束后编码，不能作为正式评估指标。
- 远端 GIF：/root/autodl-tmp/carla-repro/runs/paper-protocol/demo/town07-author-seed0-gif-v1/town07-paper-author.gif
- 演示 JSON：/root/autodl-tmp/carla-repro/runs/paper-protocol/demo/town07-author-seed0-gif-v1/demo.json
- 正式 50 epoch VAE、12 小时测速、双城各 2M steps 与每模型 30 回合评估仍未执行，总体状态保持 PARTIAL。

## source-faithful 演示补充

- source-faithful 最终本地提交：5a8581202（包含独立演示录制器）。
- Town07 源码忠实轨 demo-only GIF：480x270、92帧、100ms/帧、约8.7MB。
- 该演示保留源码随机评估动作、单路线和原始行人行为；控制结束后编码，不作为正式评估指标。
- 远端 GIF：/root/autodl-tmp/carla-repro/runs/source-faithful/demo/town07-author-seed0-gif-v1/town07-source-author.gif
- 演示 JSON：/root/autodl-tmp/carla-repro/runs/source-faithful/demo/town07-author-seed0-gif-v1/demo.json
