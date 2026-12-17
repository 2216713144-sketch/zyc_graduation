# 对照实验检查点

| 实验目录 | 场景和组别 | 检查点 | 评估摘要 |
| --- | --- | --- | --- |
| `tnt_baseline_500_s7` | Barn、Courthouse、Church 原版 | `500.pth` | `preview/eval_summary.json` |
| `tnt_verified_500_s7` | Barn、Courthouse、Church 改进版 | `500.pth` | `preview/eval_summary.json` |
| `scan710_plane_200_s7` | scan710 原版、当前版、平面补深度版 | `200.pth` | `plane_comparison.json` |

换设备后，在仓库根目录执行 `git lfs pull` 下载检查点。训练数据仍需从本地 `data/` 文件夹迁移。每次训练的日期目录内有当时的 `runconf.conf`。评估时使用 `checkpoints/ModelParameters/` 下的对应轮次文件。续训时保留同一轮次的模型、优化器和学习率状态，并将 `--checkpoint` 指定为 `500` 或 `200`。

`status.json` 和室外评估摘要保留了原运行记录，里面的绝对路径指向原设备。在新设备上用这些文件重新评估时，按新目录更新路径。评估摘要可直接查看其中的数值。
