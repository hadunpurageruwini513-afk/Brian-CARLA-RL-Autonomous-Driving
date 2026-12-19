> 历史记录 · 已脱敏。运行状态与方法描述以当时版本为准。评估口径与更正见 [当前说明](../../README.md)。

# Gate G3 VAE 候选模型选择与核验报告 (VAE Selection Report)

- **评估日期**：2026-10-05
- **执行环境**：Ubuntu 22.04 / Python 3.10.22 / PyTorch 2.5.1+cu124 / RTX 3080 Ti (CUDA)
- **选用模型**：`autoencoder/model/var_encoder_model.pth`
- **选用模型 SHA-256**：`6e765f9e373451b26072f2aea903841951547ff81cbebc7dccadd2ce4b64a4a4`
- **对应 AutoEncoder 权重**：`autoencoder/model/var_autoencoder.pth` (SHA-256: `8fccb19498bcce295b12d886fd23015f7d53a89cc72cfd568f0876c08c3b6bc1`)
- **判定结果**：**PASSED**

## 1. 结构与参数核验
- **网络结构**：`VariationalEncoder`
- **输入维度**：`[Batch, 3, 80, 160]`，float32 归一化在 `[0, 1]`
- **隐空间维度**：严格为 **95 维** (`latent_dims = 95`)
- **输出张量**：`torch.Size([Batch, 95])`
- **数值健康**：无任何 NaN 或 Inf；在合成输入上潜变量均值 `0.0278`，标准差 `0.9865`（完美契合标准正态先验分布）

## 2. 重建测试
- 使用配套解码器 `Decoder(95)` 进行完整 AutoEncoder 重建验证
- 输出维度还原为 `[Batch, 3, 80, 160]`，数值完全有限，重建 MSE 稳定在 `0.1112`

## 3. 冻结语义声明
- 视觉前端采用采样前向语义：`z = mu + sigma * eps`
- 该模型权重正式冻结为 `A0-modern` 的视觉特征提取器，后续消融实验中若不改变视觉模块，此 SHA-256 严格保持固定。
