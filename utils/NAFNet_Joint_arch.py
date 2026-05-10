# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved. from yihang chen
# ------------------------------------------------------------------------

'''
Simple Baselines for Image Restoration

@article{chen2022simple,
  title={Simple Baselines for Image Restoration},
  author={Chen, Liangyu and Chu, Xiaojie and Zhang, Xiangyu and Sun, Jian},
  journal={arXiv preprint arXiv:2204.04676},
  year={2022}
}
'''
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from matplotlib import pyplot as plt
from torchvision import transforms



def generate_gradcam(model, input_image, target_layer):


    input_image = input_image.requires_grad_()

    # 在模型前向传播时注册钩子，捕获目标层的特征图
    def hook_fn(module, input, output):
        # 保存目标层的输出特征图
        target_layer.output = output
        # 为目标层的输出保留梯度
        output.retain_grad()

    # 注册钩子
    hook = target_layer.register_forward_hook(hook_fn)

    # 执行前向传播，得到中间层输出
    output, middle_x = model(input_image)

    # 确保梯度计算
    model.zero_grad()

    # 假设我们有一个损失函数，这里使用一个简单的目标为输入图像的MSE损失
    image, res = torch.chunk(input_image, 2, 0)  # 假设目标是输入图像（对于图像恢复任务）
    target = image
    psnr = PSNRLoss()
    loss = -psnr(output, target)  # 计算损失（例如，均方误差）
    loss.backward()  # 反向传播计算梯度

    # 获取目标层的梯度
    gradients = middle_x.grad  # 获取中间层的梯度

    # 计算加权特征图
    weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # 全局平均池化梯度
    grad_cam_map = torch.sum(weights * target_layer.output, dim=1, keepdim=True)  # 加权特征图

    # ReLU激活：确保没有负值
    grad_cam_map = F.relu(grad_cam_map)


    # 将热力图归一化到0-1之间
    grad_cam_map = (grad_cam_map - grad_cam_map.min()) / (grad_cam_map.max() - grad_cam_map.min())
    # 将热力图缩放到输入图像的尺寸
    grad_cam_map = F.interpolate(grad_cam_map, size=input_image.shape[2:], mode='bicubic', align_corners=False)

    # 可视化
    grad_cam_map = grad_cam_map.squeeze().cpu().detach().numpy()
    heatmap = cv2.applyColorMap(np.uint8(255*grad_cam_map),cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255.
    result = heatmap * 0.2 + image.detach().squeeze().permute(1, 2, 0).cpu().numpy() * 0.8
    result = result / np.max(result)
    # 显示原始图像和热力图
    plt.figure(figsize=(10, 5))

    # 原始图像
    plt.subplot(1, 2, 1)
    plt.imshow(result)
    plt.title("Original Image")
    plt.axis('off')

    # 热力图
    plt.subplot(1, 2, 2)
    plt.imshow(grad_cam_map, cmap='jet', alpha=0.7)
    plt.title("Grad-CAM")
    plt.axis('off')
    plt.imsave('3.png', grad_cam_map, cmap='jet')
    plt.show()

    # 移除钩子
    hook.remove()

if __name__ == '__main__':

    # 示例代码：你需要替换为你的模型和输入数据
    image = Image.open(r'/mnt/sda1/shallowdream/dataset/LFDOF/test_data/input/IMG_6018/IMG_6018_ap3_00.png').convert("RGB")
    gt = Image.open(r'/mnt/sda1/shallowdream/dataset/LFDOF/test_data/ground_truth/IMG_6018.png').convert("RGB")
    
    transform = transforms.Compose(
        [transforms.ToTensor()]
    )
    image = transform(image)
    image = image.unsqueeze(0)
    
    dfd = LTR_arch.LTR()
    load_net = torch.load(r'/mnt/sda1/shallowdream/NAFNet_1/pretrain_model/LFDOF_S1.5.pth', map_location=lambda storage, loc: storage)
    load_net = load_net['params']
    dfd.load_state_dict(load_net)
    res = dfd(image)
    
    gt = transform(gt)
    gt = gt.unsqueeze(0)
    
    inp = torch.concat([image, res], dim=0)
    
    model = NAFNetJoint(img_channel=3, width=32, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 28], dec_blk_nums=[1, 1, 1, 1])
    load_net = torch.load(r'/mnt/sda1/shallowdream/NAFNet_1/pretrain_model/net_g_latest.pth', map_location=lambda storage, loc: storage)
    # load_net = torch.load(r'/mnt/sda1/shallowdream/NAFNet_1/experiments/NAFNet-LFDOF-width32_noloss/models/net_g_latest.pth',
    #                       map_location=lambda storage, loc: storage)
    load_net = load_net['params']
    model.load_state_dict(load_net, strict=False)
    # 使用中间块（middle_blks）作为目标层进行Grad-CAM
    generate_gradcam(model, inp, model.middle_blks)