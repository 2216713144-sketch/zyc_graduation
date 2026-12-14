# Church 场景准备与训练

已准备 `data/TanksAndTemples/scan1`：从 Church 的训练列表均匀选取 40 帧，调整到 384 × 216；不使用测试列表。原始数据保留在 `data/TanksAndTemples/Church`，视角映射和归一化参数保存在场景的 `metadata.json`。

- 相机：从 COLMAP PINHOLE 相机与世界到相机位姿转换为 `cameras.npz`，以选中相机中心计算统一的平移和尺度。
- 深度：Depth Anything V2 Small 的相对逆深度，保存为 `*_depth.npy`。配置中使用 `mono_depth_type = disparity`，训练时以匹配点三角深度拟合尺度和偏移，不是米制真值。
- 法线：Omnidata DPT v2 推理结果，保存为 CHW、[0, 1] 的 `*_normal.npy`；图像直接缩放到模型输入大小。法线是预测先验而非真值，室外效果需要验证。
- 匹配：RoMa outdoor（448 粗分辨率、560 上采样）生成稠密对应及置信度，利用已知相机位姿三角化；丢弃视差角小于 1 度、射线距离不一致、深度为负等匹配。低置信视角尝试不同的相邻相机，选择有效对应更多的结果。无效点置信度置零。

从 `code` 目录训练：

```powershell
python training/exp_runner.py --conf confs/church_mono.conf --scan_id 1
```

Windows 本机已有环境也可在仓库根目录运行：

```powershell
.\run\start_baseline.cmd --conf confs/church_mono.conf --scan_id 1
```

40 帧经过 `SceneDatasetDN` 加载和单目深度对齐；在本机完成过 1 个 epoch 的 GPU 冒烟训练。训练初期部分重投影损失较大，冒烟测试不能证明重建质量。该任务处理的是户外建筑，模型和超参数原本主要面向室内，需要监测损失并对重建结果作几何评估。

转换脚本为 `code/preprocess/prepare_church.py`。当前运行依赖放在本机 `.tmp` 目录：`RoMa`、`omnidata`、`pydeps`、模型权重和 Hugging Face 缓存；该目录不会提交 Git，删除后需重新准备依赖才能生成先验。脚本的 `prepare` 阶段会拒绝覆盖已存在的场景。数据集和预训练模型应遵循各自使用条款。
