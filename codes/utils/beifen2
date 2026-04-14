import torch
import torch.nn as nn

class DenseLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DenseLayer, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=3 // 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return torch.cat([x, self.relu(self.conv(x))], 1)


class RDB(nn.Module):
    def __init__(self, in_channels, growth_rate, num_layers):
        super(RDB, self).__init__()
        self.layers = nn.Sequential(*[DenseLayer(in_channels + growth_rate * i, growth_rate) for i in range(num_layers)])

        # Local feature fusion (LFF)
        self.lff = nn.Conv2d(in_channels + growth_rate * num_layers, growth_rate , kernel_size=1) #输出通道数为growth_rate

    def forward(self, x):
        return x + self.lff(self.layers(x))  # 经过RDB块的输出通道数还是growth_rate


class RDNFeatureExtractor(nn.Module):
    def __init__(self, num_channels, num_features, growth_rate, num_blocks, num_layers):
        super(RDNFeatureExtractor, self).__init__()
        self.G0 = num_features
        self.G = growth_rate
        self.D = num_blocks #rdb块的数量
        self.C = num_layers #DenseLayer层数

        # Shallow feature extraction (SFE)
        self.sfe1 = nn.Conv2d(num_channels, self.G0, kernel_size=3, padding=1) #对于这种卷积层，参数分别是：第一个参数是输入数据的通道数，第二个参数是经过卷积操作后输出的通道数，即特征图的通道数，输出特征图的深度，第三个参数是卷积核的大小，padding=1表示填充为1，可以保持图像尺寸不变即H和W不变
        self.sfe2 = nn.Conv2d(self.G0, self.G0, kernel_size=3, padding=1)

        # Residual Dense Blocks (RDB)
        self.rdb_blocks = nn.ModuleList([RDB(self.G0, self.G, self.C) for _ in range(self.D)])

        # Global feature fusion (GFF)
        self.gff = nn.Conv2d(self.G0 * self.D, self.G0, kernel_size=1)

        # Global residual learning (GRL)
        self.grl = nn.Conv2d(self.G0, num_channels, kernel_size=1) #这边的输出通道数原本设置为num_channels，我改成了self.G0

    def forward(self, x): #假设输入的X为【B,C,H,W]
        x = self.sfe1(x)  #输入数据，先进行Shallow Feature Extraction浅层特征提取，经过sfe1的输出是[B,self.G0，H,W],所以就看self.go设置成多少，此时输出的通道数就是多少
        x = self.sfe2(x) #第一个浅层特征提取的输出作为第二个浅层特征提取的输入，经过sfe2的输出是[B,self.go,H,W]

        rdb_outs = []
        for rdb in self.rdb_blocks:
            rdb_outs.append(rdb(x))

        # Global feature fusion
        gff_out = self.gff(torch.cat(rdb_outs, 1)) #输出尺寸为[B, self.go, H, W]

        # Global residual learning
        out = self.grl(gff_out) #输出尺寸为[B, self.G0, H, W]

        return out