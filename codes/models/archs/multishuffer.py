import torch
import torch.nn as nn

class MultiDirectionDeinterlaceShuffle(nn.Module):
    def __init__(self, groups=8):
        super(MultiDirectionDeinterlaceShuffle, self).__init__()
        self.groups = groups  # 固定为 8 组
        self.weight_conv = nn.Conv2d(8, 8, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(0.5)  # 添加 Dropout

    def shift_feature(self, x, direction):
        """
        根据方向对特征图进行移位
        """
        if direction == 0:  # 左上
            return torch.roll(x, shifts=(-1, -1), dims=(2, 3))
        elif direction == 1:  # 上
            return torch.roll(x, shifts=(-1, 0), dims=(2, 3))
        elif direction == 2:  # 右上
            return torch.roll(x, shifts=(-1, 1), dims=(2, 3))
        elif direction == 3:  # 左
            return torch.roll(x, shifts=(0, -1), dims=(2, 3))
        elif direction == 4:  # 右
            return torch.roll(x, shifts=(0, 1), dims=(2, 3))
        elif direction == 5:  # 左下
            return torch.roll(x, shifts=(1, -1), dims=(2, 3))
        elif direction == 6:  # 下
            return torch.roll(x, shifts=(1, 0), dims=(2, 3))
        elif direction == 7:  # 右下
            return torch.roll(x, shifts=(1, 1), dims=(2, 3))
        else:
            raise ValueError("Invalid direction")

    def forward(self, x):
        batch_size, channels, half_height, width = x.shape
        full_height = half_height * 2

        # 将输入特征图分成多组，每组 16 个单通道特征图
        x = x.view(batch_size, self.groups, -1, half_height, width)  # [B, 8, 16, h/2, w]

        # 初始化输出特征图
        output = torch.zeros((batch_size, self.groups, 8, full_height, width), device=x.device)

        # 对每组进行处理
        for g in range(self.groups):
            group_features = x[:, g, :, :, :]  # [B, 16, h/2, w]
            odd_field = group_features[:, :8, :, :]  # 前 8 个单通道特征图：奇数场
            even_field = group_features[:, 8:, :, :]  # 后 8 个单通道特征图：偶数场

            # 对偶数场特征图进行 8 个方向的移位
            shifted_features = []
            for d in range(8):
                shifted = self.shift_feature(even_field[:, d:d+1, :, :], d)  # [B, 1, h/2, w]
                shifted_features.append(shifted)
            shifted_features = torch.cat(shifted_features, dim=1)  # [B, 8, h/2, w]

            # 方向权重自适应
            #weights = self.weight_conv(shifted_features)  # [B, 8, h/2, w]
            #weights = torch.softmax(weights, dim=1)  # Softmax 归一化
            #weighted_shifted = shifted_features * weights  # 加权融合

            # 方向权重自适应
            weights = torch.sigmoid(self.weight_conv(shifted_features))  # 使用 Sigmoid
            weighted_shifted = shifted_features * weights
            weighted_shifted = self.dropout(weighted_shifted)  # 添加 Dropout

            # 将奇数场和偶数场特征图拼接成完整的帧特征图
            output[:, g, :, ::2, :] = odd_field  # 奇数场
            output[:, g, :, 1::2, :] = weighted_shifted  # 加权后的偶数场

        # 将分组后的特征图恢复为原始形状
        output = output.view(batch_size, channels // 2, full_height, width)  # [B, C/2, H, W]
        return output