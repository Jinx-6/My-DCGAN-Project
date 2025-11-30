# @Time    :2025/11/25 11:34
# @Author  :进喜
# @File    :utils.py
# @Software:PyCharm


import torch.nn as nn


def weights_init(m):
    # 对每一层参数限制
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data,0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
