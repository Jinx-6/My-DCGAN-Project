<div align="center">

# 🚀 改进版 DCGAN 实现 (Enhanced DCGAN)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-GPU-orange)
![Status](https://img.shields.io/badge/Status-Completed-success)

<p>
  <b>核心特性:</b> 128x128 高分辨率 | 标签平滑 (Label Smoothing) | 学习率衰减策略
</p>

</div>

---

## 📖 项目简介 (Introduction)

本项目是一个改进版的深度卷积生成对抗网络（DCGAN）实现。为了解决原始架构在处理复杂分布时的局限性，我们进行了以下关键改进：

* 📐 **增加模型维度：** 提升网络容量以捕捉细节。
* 🛡️ **稳定训练策略：** 引入学习率衰减和单侧标签平滑。
* ⏳ **延长训练时间：** 确保模型充分收敛，实现更高质量的图像生成。

---

## 🖼️ 结果展示 (Results Preview)

下方展示了训练过程中的生成效果对比。

| 📉 训练早期 / 过程截图 | 🚀 最终结果 (Epoch 200) |
| :---: | :---: |
| <img src="https://github.com/user-attachments/assets/bc947962-f7f1-4c0a-967a-dad3a4b61a4f" width="100%"> | <img width="1439" height="685" alt="image" src="https://github.com/user-attachments/assets/b084e162-06be-45c0-9a59-bdff69ea964c" />
 |
| *初始阶段或中间训练状态* | *最终收敛后的生成图像* |

### 📉 训练损失曲线 (Loss Curve)
下图展示了随时间变化的生成器 (Generator) 和判别器 (Discriminator) 的训练损失过程。可以看到对抗博弈的动态变化。

<div align="center">
  <img src="https://github.com/user-attachments/assets/d7b00fcb-0e4d-443e-863c-683438b8a129" width="80%">
</div>

---

## ⚙️ 模型设置 (Architecture Changes)

与标准的 DCGAN 基线相比，我们显著提高了模型的容量，以处理更复杂的数据分布。

* **潜在噪声维度 ($z$):** `100` $\rightarrow$ **`128`**
    * *提升点：* 这使得输入噪声向量能够编码更丰富和多样化的信息。
* **特征图尺寸 (Feature Maps):** `64` $\rightarrow$ **`128`**
    * *提升点：* 生成器和判别器中卷积特征图的基础尺寸均增加到 128，为网络提供了更强的捕捉详细图像特征的能力。

---

## 🧠 训练过程与策略 (Training Strategy)

为了确保长期训练的稳定性，并防止常见的 GAN 问题（如模式崩塌 Mode Collapse 或梯度消失），我们应用了以下策略：

1.  **⏱️ 训练时长 (Extended Training):**
    * 从默认的 5 Epochs 显著增加到 **`200 Epochs`**，以确保模型充分收敛。
2.  **🔧 单侧标签平滑 (Label Smoothing):**
    * 将“真实”图像的目标标签从 `1.0` 改为 **`0.9`**。
    * *作用：* 防止判别器在训练初期过于自信，从而避免阻碍生成器的学习。
3.  **📉 学习率衰减 (LR Decay):**
    * 实施了阶梯式衰减策略 (Step Decay)。
    * **规则：** 学习率每 **50 个 Epoch** 乘以 **0.5**。
    * *作用：* 有助于在训练后期损失环境变得平坦时微调模型权重。

---

## 🧱 参数限制与初始化 (Initialization)

合理的权重初始化对于 DCGAN 的稳定性至关重要。我们严格遵守标准的高斯初始化方法 (Normal Distribution Initialization)：

* **卷积层 (Conv2d):**
    * Weights $\sim \mathcal{N}(\mu=0.0, \sigma=0.02)$
* **批归一化层 (BatchNorm2d):**
    * Weights $\sim \mathcal{N}(\mu=1.0, \sigma=0.02)$
    * Bias $= 0$

```python
# 初始化代码片段示例
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
