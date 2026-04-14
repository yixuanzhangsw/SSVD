import functools
import torch
import torch.nn as nn
import torchvision.ops as OP
import models.archs.arch_util as arch_util
from .ED_offset import Encoder_Decoder as MotionNet
from models.swin.SwinTransformerBlock3D import SwinTransformerBlock3D  # 引入SwinTransformerBlock3D


class SpatiotemporalFusionBlock(nn.Module):
    def __init__(self, nf=64, groups=4, n2=2, n1=4, s=4):
        super(SpatiotemporalFusionBlock, self).__init__()
        self.nf = nf
        self.n2 = n2  # 每个切片的大小
        self.n1 = n1  # 剩余的通道数
        self.s = s  # 位移的步长

        # 网络层
        self.conv1 = nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.depth_conv = nn.Conv2d(nf, nf, 3, 1, 1, groups=nf, bias=True)  # 深度卷积用于局部融合
        self.gated_conv = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)  # 门控卷积用于选择性融合
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, f_i, f_i_minus1, f_i_plus1):
        # 1. Concat 操作
        concat_fea = torch.cat([f_i, f_i_minus1], dim=1)

        # 2. 对前一帧进行空间移位
        f_i_minus1_shifted = self.spatial_shift(f_i_minus1)
        f_i_plus1_shifted = self.spatial_shift(f_i_plus1)

        # 3. 融合前一帧特征
        fused_fea1 = self.fuse_features(f_i, f_i_minus1, f_i_minus1_shifted)

        # 4. Concat 操作与后一帧
        concat_fea = torch.cat([f_i, f_i_plus1], dim=1)

        # 5. 融合后一帧特征
        fused_fea2 = self.fuse_features(f_i, f_i_plus1, f_i_plus1_shifted)

        # 6. 将前一帧和后一帧的融合结果结合
        fused_fea = fused_fea1 + fused_fea2
        return fused_fea

    def spatial_shift(self, hw):
        """按照通道切片并进行空间移位"""
        n2 = self.n2
        n1 = self.n1
        s = self.s
        _, _, H, W = hw.shape
        s_out = torch.zeros_like(hw)

        # 1. 对特征进行切片并位移操作
        s_out[:, 0 * n2:1 * n2, s * 2:, s * 2:] = hw[:, 0 * n2:1 * n2, :-s * 2, :-s * 2]
        s_out[:, 1 * n2:2 * n2, s * 2:, s:] = hw[:, 1 * n2:2 * n2, :-s * 2, :-s]
        s_out[:, 2 * n2:3 * n2, s * 2:, 0:] = hw[:, 2 * n2:3 * n2, :-s * 2, :]
        s_out[:, 3 * n2:4 * n2, s * 2:, 0:-s] = hw[:, 3 * n2:4 * n2, :-s * 2, s:]
        s_out[:, 4 * n2:5 * n2, s * 2:, 0:-s * 2] = hw[:, 4 * n2:5 * n2, :-s * 2, s * 2:]

        s_out[:, 5 * n2:6 * n2, 0:-s * 2, s * 2:] = hw[:, 5 * n2:6 * n2, s * 2:, :-s * 2]
        s_out[:, 6 * n2:7 * n2, 0:-s * 2, s:] = hw[:, 6 * n2:7 * n2, s * 2:, :-s]
        s_out[:, 7 * n2:8 * n2, 0:-s * 2, 0:] = hw[:, 7 * n2:8 * n2, s * 2:, :]
        s_out[:, 8 * n2:9 * n2, 0:-s * 2, 0:-s] = hw[:, 8 * n2:9 * n2, s * 2:, s:]
        s_out[:, 9 * n2:10 * n2, 0:-s * 2, 0:-s * 2] = hw[:, 9 * n2:10 * n2, s * 2:, s * 2:]

        s_out[:, 10 * n2:11 * n2, s:, s * 2:] = hw[:, 10 * n2:11 * n2, :-s, :-s * 2]
        s_out[:, 11 * n2:12 * n2, s:, 0:-s * 2] = hw[:, 11 * n2:12 * n2, :-s, s * 2:]
        s_out[:, 12 * n2:13 * n2, :, s * 2:] = hw[:, 12 * n2:13 * n2, :, :-s * 2]
        s_out[:, 13 * n2:14 * n2, :, 0:-s * 2] = hw[:, 13 * n2:14 * n2, :, s * 2:]
        s_out[:, 14 * n2:15 * n2, 0:-s, s * 2:] = hw[:, 14 * n2:15 * n2, s:, :-s * 2]
        s_out[:, 15 * n2:16 * n2, 0:-s, 0:-s * 2] = hw[:, 15 * n2:16 * n2, s:, s * 2:]
        s_out[:, 16 * n2 + 0 * n1:16 * n2 + 1 * n1, s:, s:] = hw[:, 16 * n2 + 0 * n1:16 * n2 + 1 * n1, :-s, :-s]
        s_out[:, 16 * n2 + 1 * n1:16 * n2 + 2 * n1, s:, 0:] = hw[:, 16 * n2 + 1 * n1:16 * n2 + 2 * n1, :-s, :]
        s_out[:, 16 * n2 + 2 * n1:16 * n2 + 3 * n1, s:, 0:-s] = hw[:, 16 * n2 + 2 * n1:16 * n2 + 3 * n1, :-s, s:]
        s_out[:, 16 * n2 + 3 * n1:16 * n2 + 4 * n1, :, s:] = hw[:, 16 * n2 + 3 * n1:16 * n2 + 4 * n1, :, :-s]
        s_out[:, 16 * n2 + 4 * n1:16 * n2 + 5 * n1, :, 0:-s] = hw[:, 16 * n2 + 4 * n1:16 * n2 + 5 * n1, :, s:]
        s_out[:, 16 * n2 + 5 * n1:16 * n2 + 6 * n1, 0:-s, s:] = hw[:, 16 * n2 + 5 * n1:16 * n2 + 6 * n1, s:, :-s]
        s_out[:, 16 * n2 + 6 * n1:16 * n2 + 7 * n1, 0:-s, 0:] = hw[:, 16 * n2 + 6 * n1:16 * n2 + 7 * n1, s:, :]
        s_out[:, 16 * n2 + 7 * n1:16 * n2 + 8 * n1, 0:-s, 0:-s] = hw[:, 16 * n2 + 7 * n1:16 * n2 + 8 * n1, s:, s:]
        return s_out

        def fuse_features(self, f_i, f_j, f_j_shifted):
            """融合特征，采用两个轻量级卷积块"""
            concat_fea = torch.cat([f_i, f_j_shifted], dim=1)
            out = self.lrelu(self.conv1(concat_fea))
            out = self.lrelu(self.conv2(out))
            out = self.lrelu(self.depth_conv(out))
            out = self.lrelu(self.gated_conv(out))
            return out

    class MFDIN_OLD2P(nn.Module):
        def __init__(self, nf=64, groups=4, front_RBs=5, back_RFAs=2, center=None, nfields=5):
            super(MFDIN_OLD2P, self).__init__()
            self.nf = nf
            self.center = nfields // 2 if center is None else center
            ResidualBlock_noBN_f = functools.partial(arch_util.ResidualBlock_noBN, nf=nf)
            RFABlock = functools.partial(arch_util.RFABlock, nf=nf)

            #### extract features (for each frame)
            self.conv_first = nn.Conv2d(3, nf, 3, 1, 1, bias=True)
            self.feature_extraction = arch_util.make_layer(ResidualBlock_noBN_f, front_RBs)  # 前残差组提取特征
            self.fea_upconv = nn.Conv2d(nf, nf * 2, 3, 1, 1, bias=True)
            self.fea_conv1 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
            self.fusion_block = SpatiotemporalFusionBlock(nf=nf, groups=groups)  # 使用新的时空信息融合模块
            self.fusion = nn.Conv2d(nfields * nf, nf, 1, 1, bias=True)  # 普通融合卷积函数

            #### reconstruction
            self.recon_trunk = arch_util.make_layer(RFABlock, back_RFAs)  # 后残差组重建图片
            self.HRconv = nn.Conv2d(64, 64, 3, 1, 1, bias=True)
            self.conv_last = nn.Conv2d(64, 3, 3, 1, 1, bias=True)

            #### activation function
            self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

        def V_shuffle(self, inputs, scale):
            N, C, iH, iW = inputs.size()
            oH = iH * scale
            oW = iW
            oC = C // scale
            output = inputs.view(N, oC, scale, iH, iW)
            output = output.permute(0, 1, 3, 2, 4).contiguous()
            output = output.view(N, oC, oH, oW)
            return output

        def forward(self, x):
            B, N, C, H, W = x.size()
            fields = []
            fields.append(x[:, 0, :, :, :][:, :, ::2, :])
            fields.append(x[:, 0, :, :, :][:, :, 1::2, :])
            fields.append(x[:, 1, :, :, :][:, :, ::2, :])
            fields.append(x[:, 1, :, :, :][:, :, 1::2, :])
            fields.append(x[:, 2, :, :, :][:, :, ::2, :])
            fields.append(x[:, 2, :, :, :][:, :, 1::2, :])
            fields = torch.stack(fields, dim=1)
            N = 6

            #### extract LR features
            fea1 = self.lrelu(self.conv_first(fields.view(-1, C, H // 2, W)))
            f_fea = self.feature_extraction(fea1)  # 前残差组：提取特征
            f_fea = self.lrelu(self.fea_upconv(f_fea + fea1))
            f_fea = self.lrelu(self.fea_conv1(self.V_shuffle(f_fea, 2)))
            f_fea = f_fea.view(B, N, -1, H, W)  # [1, 6, 64, 128, 128]

            #### pcd align
            # ref feature list
            ref_fea_lA = f_fea[:, self.center, :, :, :].clone()
            ref_fea_lB = f_fea[:, self.center + 1, :, :, :].clone()
            aligned_feaA = self.fusion_block(ref_fea_lA, f_fea[:, self.center - 1, :, :, :],
                                             f_fea[:, self.center + 1, :, :, :])
            aligned_feaB = self.fusion_block(ref_fea_lB, f_fea[:, self.center, :, :, :],
                                             f_fea[:, self.center + 2, :, :, :])

            #### fusion
            feaA = self.fusion(aligned_feaA)  # TSA融合模块
            feaB = self.fusion(aligned_feaB)

            fea = torch.stack((feaA, feaB), dim=1).view(B * 2, -1, H, W)
            out = self.recon_trunk(fea)  # 重建模块
            out = self.lrelu(self.HRconv(out))
            out = self.conv_last(out).view(B, 2, 3, H, W)

            return out

