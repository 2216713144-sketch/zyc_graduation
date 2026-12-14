# scan710 平面对照交接记录

记录时间为 **2026-12-14 12:35（北京时间）**。该时刻的状态见下表，接手后以 [status.json](../exp/scan710_plane_200_s7/status.json) 和对应日志为准。

## 目标和当前状态

使用更新后数据清单里的 ScanNet `scan710`，从头训练原版 `off`、跨视角确认版 `verified`、跨视角确认加平面补深度版 `verified_plane`。三组均使用同一模型和学习率配置、种子 7、200 轮（3,600 步）。用独立于训练的本地配对深度评估标注墙面和地板的补全和位置偏差。

| 组别 | 记录时的状态 |
|---|---|
| `off` | 已跑完 141 轮，正在下一轮。已保存第 100 轮模型、优化器和调度器。训练 PID 当时是 `10084`。 |
| `verified` | 与原版一起排在同一个后台串行命令中，原版结束后自动开始。 |
| `verified_plane` | 已实现并通过预检。之后启动了 `run/finish_scan710_plane.ps1`，正在等待前两组完成。 |

**12:45 更新。** 原版 `off` 于 12:44:36 完成 200 轮并保存三类检查点。`verified` 已接着进入训练，12:45:23 记录到 87/3,600 步。继续等待现有队列即可。

**13:13 更新。** `verified` 于 13:13:23 完成 200 轮。两组初始模型、优化器和调度器的 SHA-256 已核对一致。后续脚本于 13:13:27 自动启动 `verified_plane`，区域标注已复制到实验目录。平面组完成后自动评估。

**13:26 更新。** 平面组训练正常，已记录到 1,941/3,600 步。正式训练日志确认墙面补深度目标为 52,217，地板为 0。现有后续脚本仍在运行，接手时先查看状态，不要重复启动。

**13:40 最终更新。** 三组训练、评估和隐藏表面复查均已完成，无需续跑。墙面 5 cm 覆盖率为 88.43% / 83.50% / 91.57%，三组地板均为 0%。平面组把原版有表面但位置不准的 185 个墙面采样点修正到 5 cm 范围内。地板未获得可用锚点，未加平面目标。结果见 [plane_comparison.json](../exp/scan710_plane_200_s7/plane_comparison.json) 和 [位置误差图](../exp/scan710_plane_200_s7/plane_reference_comparison.png)。以下续跑说明保留供复现和排查。

实验目录为 `exp/scan710_plane_200_s7/`。其中 `data_manifest.json` 记录相机参数、18 张 RGB、训练深度和法线、RoMa 匹配及评估深度的 SHA-256。`data/ScanNet` 是指向本机 `D:\learn\exercitation\ScanNet` 的目录联接。旧的 200 轮实验可供参考，本次三组从头重跑。

## 已完成的实现与验证

- [mono_plane.py](../code/datasets/mono_plane.py) 从至少两个视角的确认点拟合平面，限定支持范围，只给通过遮挡检查的低置信像素补深度。
- [scan710_plane_regions.json](../code/confs/scan710_plane_regions.json) 保存根据 RGB 手工标注的墙面和地板范围。启动平面组时会在实验目录留一份 `plane_regions.json`，评估也读取这份副本。
- 最终标注预检中，墙面有 1,795 个抽样锚点，拟合使用 1,085 个内点，生成 52,217 个补深度目标。标注地板在三个视角中均无可用确认点，代码跳过地板拟合。地板仍作为未直接补深度的评估区域。
- `python code/tools/test_mono_improvement.py` 已通过，覆盖两视角支持、补点、跳过遮挡和标注边界等。平面评估脚本已通过语法检查，等待三组检查点后做整体验证。

## 接手时如何继续

先在仓库根目录核对进程和状态，避免启动重复实验。

```powershell
Get-Content exp/scan710_plane_200_s7/status.json
Get-ChildItem exp/scan710_plane_200_s7 -Filter *.log |
    ForEach-Object { $_.Name; Get-Content -LiteralPath $_.FullName -Tail 1 }
Get-Process python -ErrorAction SilentlyContinue | Select-Object Id,StartTime,Path
```

本机辅助脚本保存在 Git 忽略的 `run/` 目录，需在同一工作区访问。若已启动 `run/finish_scan710_plane.ps1`，它会等前两组完成，自动跑平面组并评估。若它未启动，且 `status.json` 显示 `waiting for plane arm`，可在仓库根目录执行下列命令。

```powershell
& ./run/finish_scan710_plane.ps1
```

若三组已完成但评估没完成，在仓库根目录执行 `./run/evaluate_scan710_planes.cmd`。或者激活 `sparis` 环境后，在 `code/` 下运行：

```powershell
python tools/eval_scan710_planes.py ../exp/scan710_plane_200_s7
```

若日志显示异常退出，先定位对应组的错误。为了保持同种子从零开始以及已保存结果可追溯，不要把旧实验检查点或不同配置作为本次实验的正式结果。

## 结果判读

正式数值在 `plane_comparison.json`，图在 `plane_reference_comparison.png`，两者在评估结束后生成。优先比较同一批墙面和地板像素的 5 cm 内覆盖率、中位绝对偏差、中位带符号偏差，并区分真正没有找到表面和找到了但位置偏了。再看墙面 `plane_added_only` 区域的变化。地板本次未加直接的平面目标，任何变化都应按间接影响解释。评估使用本地配对米制深度 `depth/*.npy`，未参与训练和拟合，结论限于标注区域及这些观测视角。
