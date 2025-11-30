# @Time    :2025/11/25 11:34
# @Author  :进喜
# @File    :train.py
# @Software:PyCharm


import kagglehub
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.optim as optim
import torch.utils.data
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torchvision.utils as vutils
import numpy as np
import matplotlib.animation as animation
from matplotlib.widgets import Slider # 导入滑块组件
# --- 修改开始 ---
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from utils import weights_init
import model
from model import Generator, Discriminator


def main():
    dataroot = kagglehub.dataset_download("splcher/animefacedataset")

    dataset = dset.ImageFolder(root=dataroot,
                               transform=transforms.Compose([
                                   transforms.Resize(model.image_size),
                                   transforms.CenterCrop(model.image_size),
                                   transforms.ToTensor(),
                                   transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
                               ]))

    # dataloder
    dataloder = torch.utils.data.DataLoader(dataset, batch_size = model.batch_size,
                                            shuffle=True, num_workers=model.workers)

    print(f"检测到数据集图片总数: {len(dataset)}")
    print(f"每个 Epoch 的批次数量 (len(dataloader)): {len(dataloder)}")

    device = torch.device("cuda:0" if (torch.cuda.is_available() and model.ngpu > 0) else "cpu")

    netG = Generator(model.ngpu).to(device)
    if (device.type == 'cuda') and (model.ngpu > 1):
        netG = nn.DataParallel(netG, list(range(model.ngpu)))
    netG.apply(weights_init)

    netD = Discriminator(model.ngpu).to(device)
    if (device.type == 'cuda') and (model.ngpu > 1):
        netD = nn.DataParallel(netD, list(range(model.ngpu)))
    netD.apply(weights_init)


    # loss function
    criterion = nn.BCELoss()

    fixed_noise = torch.randn(64, model.nz, 1, 1, device=device)

    real_label = 0.9  # 从 1 改为0.9 防止梯度消失
    fake_label = 0

    optimizerD = optim.Adam(netD.parameters(), lr=model.lr, betas=(model.beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=model.lr, betas=(model.beta1, 0.999))

    # 学习率衰减，每 50 个 Epoch，把学习率乘以 0.5
    schedulerD = torch.optim.lr_scheduler.StepLR(optimizerD, step_size=50, gamma=0.5)
    schedulerG = torch.optim.lr_scheduler.StepLR(optimizerG, step_size=50, gamma=0.5)


    img_list = []
    G_losses = []
    D_losses = []
    iters = 0

    for epoch in range(model.num_epochs):
        for i, data in enumerate(dataloder, 0):
            netD.zero_grad()

            real_cpu = data[0].to(device)
            b_size = real_cpu.size(0)
            label = torch.full((b_size,), real_label, dtype=torch.float, device=device)  # 制作“正确答案”标签：全设为 1 (真)
            output = netD(real_cpu).view(-1)

            errD_real = criterion(output, label)
            errD_real.backward()
            D_x = output.mean().item()

            # fake batch
            noise = torch.randn(b_size, model.nz, 1, 1, device=device)
            fake = netG(noise)
            label.fill_(fake_label)
            output = netD(fake.detach()).view(-1)
            errD_fake = criterion(output, label)
            errD_fake.backward()
            D_G_z1 = output.mean().item()
            errD = errD_real + errD_fake
            optimizerD.step()


            # Update G
            netG.zero_grad()
            label.fill_(real_label)
            output = netD(fake).view(-1)
            errG = criterion(output, label)
            errG.backward()
            D_G_z2 = output.mean().item()
            optimizerG.step()

            # Output training stats
            if i % 50 == 0:
                print('[%d/%d][%d/%d]\tLoss_D: %.4f\tLoss_G: %.4f\tD(x): %.4f\tD(G(z)): %.4f / %.4f'
                      % (epoch, model.num_epochs, i, len(dataloder),
                         errD.item(), errG.item(), D_x, D_G_z1, D_G_z2))

                # Save Losses for plotting later
                G_losses.append(errG.item())
                D_losses.append(errD.item())

                if (iters % 10 == 0) or ((epoch == model.num_epochs - 1) and (i == len(dataloder) - 1)):
                    with torch.no_grad():
                        fake = netG(fixed_noise).detach().cpu()
                    img_list.append(vutils.make_grid(fake, padding=2, normalize=True))

                iters += 1

    # 每个epoch结束更新一次学习率
    schedulerD.step()
    schedulerG.step()
    print("训练结束，正在保存结果...")

    # --- 1. 处理 Loss 曲线 ---
    plt.figure(figsize=(10, 5))
    plt.title("Generator and Discriminator Loss During Training")
    plt.plot(G_losses, label="G")
    plt.plot(D_losses, label="D")
    plt.xlabel("iterations")
    plt.ylabel("Loss")
    plt.legend()
    # 保存而不是只显示
    plt.savefig('result_loss.png')
    print("Loss 图已保存为 result_loss.png")

    # 假图变化
    # 1. 准备数据
    # img_list 里的元素是 tensor，我们需要先把它们都转成 numpy 格式，方便绘图
    # 格式从 (C, H, W) -> (H, W, C)
    frames = [np.transpose(i.numpy(), (1, 2, 0)) for i in img_list]
    total_frames = len(frames)

    # 2. 创建画板
    fig_slider, ax = plt.subplots(figsize=(8, 8))
    plt.subplots_adjust(bottom=0.25)  # 底部留出空间给滑块

    # 3. 显示第一帧 (初始状态)
    # 这里的 imshow 返回一个对象，我们后面只更新这个对象的数据，不用重画
    img_display = ax.imshow(frames[0])
    ax.set_title(f"Iteration: 0 / {total_frames}")
    ax.axis("off")

    # 4. 创建滑块轴 (位置: [左, 下, 宽, 高])
    ax_slider = plt.axes([0.2, 0.1, 0.65, 0.03], facecolor='lightgoldenrodyellow')

    # 5. 实例化滑块
    # valmin=0, valmax=最后一帧, valinit=0(初始位置), valstep=1(每次拖动1帧)
    samp_slider = Slider(ax_slider, 'Progress', 0, total_frames - 1, valinit=0, valstep=1)

    # 6. 定义更新函数 (核心逻辑)
    def update(val):
        # 获取滑块当前的值 (第几帧)
        idx = int(samp_slider.val)
        # 更新图片数据
        img_display.set_data(frames[idx])
        # 更新标题
        ax.set_title(f"Iteration: {idx} / {total_frames}")
        # 强制重绘
        fig_slider.canvas.draw_idle()

    # 7. 绑定事件：当滑块变动时，调用 update 函数
    samp_slider.on_changed(update)

    print("交互窗口已就绪，请拖动滑块查看变化！")
    plt.show()

    # --- 3. 处理真假对比图 ---
    # 重新获取一批真图
    real_batch = next(iter(dataloder))

    plt.figure(figsize=(15, 15))
    # 真图
    plt.subplot(1, 2, 1)
    plt.axis("off")
    plt.title("Real Images")
    plt.imshow(
        np.transpose(vutils.make_grid(real_batch[0].to(device)[:64], padding=5, normalize=True).cpu(),
                             (1, 2, 0)))

    # 假图
    plt.subplot(1, 2, 2)
    plt.axis("off")
    plt.title("Fake Images")
    plt.imshow(np.transpose(img_list[-1], (1, 2, 0)))

    # 【改动】保存对比图
    plt.savefig('result_comparison.png')
    print("对比图已保存为 result_comparison.png")

    # --- 最后再统一显示 ---
    print("所有图片处理完毕，现在显示...")
    plt.show()

if __name__ == '__main__':
    main()



