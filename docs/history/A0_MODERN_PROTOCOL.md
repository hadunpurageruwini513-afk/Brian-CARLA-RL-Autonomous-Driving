# A0-modern 训练方案与实际记录

本页整理旧版计划中可从训练清单核对的设置。原计划没有留存可核对的审批记录，不能将其视作已完成的实验或经外部登记的预注册方案。

| 配置项 | 记录 |
|---|---|
| 环境 | CARLA 0.9.16，Town07 |
| 训练种子 | 0 |
| 路线 | 1,150 个路标，三圈目标索引 3,448 |
| 目标步数 | 2,200,000 |
| 更新周期 | 10 个完整回合 |
| action_std 参数 | 初始 0.2，计划在第 1,000,000 步后改为 0.1 |
| 起点回放频率 | 每 3 回合 |
| 奖励参数 | 进度系数 5，终止惩罚 10 |

参见[当时的运行清单](../../reproduction_artifacts/a0_modern_formal_seed0/run_manifest.json)。清单指向一次恢复训练，目标步数和切换参数属于计划。留存的[原始日志](../../reproduction_artifacts/a0_modern_formal_seed0/train.log)末尾出现环境异常。实际存档覆盖情况见[数据更正记录](CARLA_TOWN07_ACADEMIC_AUDIT_REPORT_ZH.md)。

[历史工作流](CARLA_TOWN07_A0_MODERN_EXECUTION_WORKFLOW_ZH.md) · [当前操作指南](../REPRODUCE.md)
