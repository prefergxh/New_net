import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvUnit(nn.Module):
    """
    最基础的卷积单元
    Conv Unit: Conv1d + BN + ReLU.
    输入信号格式为 [B, C, L]，例如 [B, 2, 256]。
    """
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(ConvUnit, self).__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class EncoderDownBlock(nn.Module):
    """
    基础的编码器单元用于将信号映射到特征空间
    EDown2 / EDown3: 多个 Conv Unit 后接 MaxPool。
    """
    def __init__(self, in_channels, out_channels, num_conv_units):
        super(EncoderDownBlock, self).__init__()
        layers = []
        for i in range(num_conv_units):
            layers.append(
                ConvUnit(
                    in_channels if i == 0 else out_channels,
                    out_channels
                )
            )
        self.conv = nn.Sequential(*layers)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2, return_indices=True)

    def forward(self, x):
        x = self.conv(x)
        output_size = x.size()
        x, indices = self.pool(x)
        return x, indices, output_size


class BottleneckLateral1D(nn.Module):
    """
    DHRNet 风格的侧向瓶颈模块。
    compress:  x_l -> z_l，得到低维重构 latent。
    reproject: z_l -> x_l 的通道维度，用于解码阶段侧向融合。
    """
    def __init__(self, channels, bottleneck_channels=8):
        super(BottleneckLateral1D, self).__init__()
        self.compress = nn.Sequential(
            nn.Conv1d(channels, bottleneck_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(bottleneck_channels),
            nn.ReLU(inplace=True)
        )
        self.reproject = nn.Sequential(
            nn.Conv1d(bottleneck_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        z = self.compress(x)
        lateral = self.reproject(z)
        return z, lateral


class DHRDecoderStage1D(nn.Module):
    """
    负责将各层的重建组合成对信号的重建
    DHRNet 解码的单个 stage:
    先把上层重构特征 unpool 到当前层尺度并降通道，再与当前层 lateral bottleneck 相加。
    """
    def __init__(self, in_channels, out_channels, num_conv_units):
        super(DHRDecoderStage1D, self).__init__()
        self.unpool = nn.MaxUnpool1d(kernel_size=2, stride=2)
        self.reduce = ConvUnit(in_channels, out_channels)

        refine_layers = []
        for _ in range(max(num_conv_units - 1, 1)):
            refine_layers.append(ConvUnit(out_channels, out_channels))
        self.refine = nn.Sequential(*refine_layers)

    def forward(self, x, lateral, indices=None, output_size=None):
        if indices is not None and output_size is not None:
            x = self.unpool(x, indices, output_size=output_size)
        else:
            x = F.interpolate(x, size=lateral.size(-1), mode="nearest")

        x = self.reduce(x)
        x = x + lateral
        return self.refine(x)


class DHRDecoder1D(nn.Module):
    """
    只作用在重构分支高层的 1D DHRNet 风格重构器。

    输入不是包含 shared block 的全部 stage，而是 shared block 之后的重构分支特征:
        [r_1, r_2, r_3] = [[B, 128, 32], [B, 256, 16], [B, 512, 8]]
    只有这些重构分支高层特征会经过 bottleneck lateral。

    解码时先用 DHR lateral 从 r_3 -> r_2 -> r_1，再通过普通 unpool
    回到 shared feature 尺度和原始输入尺度。
    最终只输出输入信号尺度的 recon，用于原有 MSE 重构损失。
    """
    def __init__(self, out_channels=2, channels=(32, 64, 128, 256, 512),
                 bottleneck_channels=8):
        super(DHRDecoder1D, self).__init__()
        self.shared_channels = channels[:2]
        self.reconstruction_channels = channels[2:]

        self.laterals = nn.ModuleList([
            BottleneckLateral1D(channel, bottleneck_channels)
            for channel in self.reconstruction_channels
        ])
        self.top_refine = ConvUnit(self.reconstruction_channels[-1], self.reconstruction_channels[-1])
        self.stages = nn.ModuleList([
            DHRDecoderStage1D(channels[4], channels[3], num_conv_units=3),
            DHRDecoderStage1D(channels[3], channels[2], num_conv_units=3),
        ])
        self.to_shared_unpool = nn.MaxUnpool1d(kernel_size=2, stride=2)
        self.to_shared = nn.Sequential(
            ConvUnit(channels[2], channels[1]),
            ConvUnit(channels[1], channels[1])
        )
        self.shared_unpool = nn.MaxUnpool1d(kernel_size=2, stride=2)
        self.shared_reduce = ConvUnit(channels[1], channels[0])
        self.output_unpool = nn.MaxUnpool1d(kernel_size=2, stride=2)
        self.output_refine = nn.Sequential(
            ConvUnit(channels[0], channels[0]),
            nn.Conv1d(channels[0], out_channels, kernel_size=3, padding=1)
        )

    def forward(self, reconstruction_features, reconstruction_indices=None,
                reconstruction_output_sizes=None, shared_indices=None,
                shared_output_sizes=None):
        if len(reconstruction_features) != len(self.laterals):
            raise ValueError("reconstruction_features 数量必须与重构分支 stage 数量一致")

        if reconstruction_indices is None:
            reconstruction_indices = [None] * len(reconstruction_features)
        if reconstruction_output_sizes is None:
            reconstruction_output_sizes = [None] * len(reconstruction_features)
        if shared_indices is None:
            shared_indices = [None] * len(self.shared_channels)
        if shared_output_sizes is None:
            shared_output_sizes = [None] * len(self.shared_channels)

        pooled_bottlenecks = []
        lateral_features = []
        for feature, lateral_block in zip(reconstruction_features, self.laterals):
            z, lateral = lateral_block(feature)
            pooled_bottlenecks.append(torch.amax(z, dim=-1))
            lateral_features.append(lateral)

        x = self.top_refine(lateral_features[-1])

        for stage, feature_idx in zip(
            self.stages,
            range(len(reconstruction_features) - 2, -1, -1)
        ):
            x = stage(
                x,
                lateral_features[feature_idx],
                indices=reconstruction_indices[feature_idx + 1],
                output_size=reconstruction_output_sizes[feature_idx + 1]
            )

        if reconstruction_indices[0] is not None and reconstruction_output_sizes[0] is not None:
            x = self.to_shared_unpool(
                x,
                reconstruction_indices[0],
                output_size=reconstruction_output_sizes[0]
            )
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.to_shared(x)

        if shared_indices[1] is not None and shared_output_sizes[1] is not None:
            x = self.shared_unpool(x, shared_indices[1], output_size=shared_output_sizes[1])
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.shared_reduce(x)

        if shared_indices[0] is not None and shared_output_sizes[0] is not None:
            x = self.output_unpool(x, shared_indices[0], output_size=shared_output_sizes[0])
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        recon = self.output_refine(x)
        latent_z = torch.cat(pooled_bottlenecks, dim=1)

        return recon, latent_z


class Classifier(nn.Module):
    """
    两层全连接分类器，默认用于 Encoder 中间特征 [B, 512, 8]。
    """
    def __init__(self, in_channels=512, feature_length=8, hidden_dim=256, num_classes=9):
        super(Classifier, self).__init__()
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(in_channels * feature_length, hidden_dim),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.fc(x)


class DP_AutoCncoder(nn.Module):
    """
    共享浅层 + 分类高层分支 + DHRNet 风格重构分支的组合模型。

    前两个 EncoderDownBlock 作为共享浅层，用于提取通用 IQ 局部特征。
    后三个 EncoderDownBlock 分成两个相互独立的高层分支:
        1. 分类分支: shared_feature -> cls_encoder -> classifier -> logits
        2. 重构分支: rec stage features -> bottleneck laterals -> DHR decoder -> recon

    这样 CE loss 主要更新分类高层分支，MSE loss 主要更新重构高层分支，
    二者只在浅层共享特征上发生耦合。

    输入信号 [B, 2, 256]，输出重构信号、分类 logits 和 pooled latent_z。
    """
    def __init__(self, in_channels=2, channels=(32, 64, 128, 256, 512),
                 hidden_dim=256, num_classes=9, shared_depth=2):
        super(DP_AutoCncoder, self).__init__()
        if shared_depth < 1 or shared_depth >= len(channels):
            raise ValueError("shared_depth 必须在 1 到 len(channels)-1 之间")
        if shared_depth != 2:
            raise ValueError("当前 DHR 重构结构固定使用 shared_depth=2")

        block_specs = [
            (in_channels, channels[0], 2),
            (channels[0], channels[1], 2),
            (channels[1], channels[2], 3),
            (channels[2], channels[3], 3),
            (channels[3], channels[4], 3),
        ]

        self.shared_depth = shared_depth
        self.shared_blocks = nn.ModuleList([
            EncoderDownBlock(in_ch, out_ch, num_units)
            for in_ch, out_ch, num_units in block_specs[:shared_depth]
        ])
        self.classification_blocks = nn.ModuleList([
            EncoderDownBlock(in_ch, out_ch, num_units)
            for in_ch, out_ch, num_units in block_specs[shared_depth:]
        ])
        self.reconstruction_blocks = nn.ModuleList([
            EncoderDownBlock(in_ch, out_ch, num_units)
            for in_ch, out_ch, num_units in block_specs[shared_depth:]
        ])
        self.decoder = DHRDecoder1D(out_channels=in_channels, channels=channels)
        self.classifier = Classifier(
            in_channels=channels[-1],
            feature_length=8,
            hidden_dim=hidden_dim,
            num_classes=num_classes
        )

    def forward(self, x):
        shared_indices = []
        shared_output_sizes = []

        for block in self.shared_blocks:
            x, pool_indices, output_size = block(x)
            shared_indices.append(pool_indices)
            shared_output_sizes.append(output_size)

        shared_feature = x

        cls_feature = shared_feature
        for block in self.classification_blocks:
            cls_feature, _, _ = block(cls_feature)
        logits = self.classifier(cls_feature)

        rec_feature = shared_feature
        rec_indices = []
        rec_output_sizes = []
        rec_stage_features = []
        for block in self.reconstruction_blocks:
            rec_feature, pool_indices, output_size = block(rec_feature)
            rec_indices.append(pool_indices)
            rec_output_sizes.append(output_size)
            rec_stage_features.append(rec_feature)

        recon, latent_z = self.decoder(
            rec_stage_features,
            reconstruction_indices=rec_indices,
            reconstruction_output_sizes=rec_output_sizes,
            shared_indices=shared_indices,
            shared_output_sizes=shared_output_sizes
        )
        return recon, logits, latent_z


class New_Net(nn.Module):
    """
    单阶段 New_Net。

    输入信号 [B, 2, 256]，返回:
        recon: 重构信号 [B, 2, 256]
        logits: 分类 logits [B, num_classes]
        combined_latent: concat(logits, latent_z)，用于 CROSR/OpenMax
    """
    def __init__(self, in_channels=2, channels=(32, 64, 128, 256, 512),
                 classifier_hidden_dim=256, num_classes=9):
        super(New_Net, self).__init__()
        self.dp_autoencoder = DP_AutoCncoder(
            in_channels=in_channels,
            channels=channels,
            hidden_dim=classifier_hidden_dim,
            num_classes=num_classes
        )

    def forward(self, x):
        recon, logits, latent_z = self.dp_autoencoder(x)
        combined_latent = torch.cat([logits, latent_z], dim=1)
        return recon, logits, combined_latent


def test_new_net():
    batch_size = 4
    num_classes = 9
    x = torch.randn(batch_size, 2, 256)

    model = New_Net(num_classes=num_classes)
    dp_autoencoder = DP_AutoCncoder(num_classes=num_classes)

    model.eval()
    dp_autoencoder.eval()

    with torch.no_grad():
        recon, logits, combined_latent = model(x)
        inner_recon, inner_logits, inner_latent_z = model.dp_autoencoder(x)
        dp_recon, dp_logits, dp_latent_z = dp_autoencoder(x)

    print("Input shape:       ", tuple(x.shape))
    print("New_Net recon:     ", tuple(recon.shape))
    print("New_Net logits:    ", tuple(logits.shape))
    print("Combined latent:   ", tuple(combined_latent.shape))
    print("DP recon output:   ", tuple(dp_recon.shape))
    print("DP logits output:  ", tuple(dp_logits.shape))
    print("DP latent_z output:", tuple(dp_latent_z.shape))

    assert recon.shape == x.shape, "New_Net 重构输出尺寸不正确"
    assert logits.shape == (batch_size, num_classes), "New_Net logits 输出尺寸不正确"
    assert combined_latent.shape == (batch_size, num_classes + 24), "New_Net combined_latent 输出尺寸不正确"
    assert torch.allclose(recon, inner_recon), "New_Net 重构输出与内部 DP_AutoCncoder 不一致"
    assert torch.allclose(logits, inner_logits), "New_Net logits 与内部 DP_AutoCncoder 不一致"
    assert torch.allclose(combined_latent[:, :num_classes], logits), "combined_latent 的 logits 部分不正确"
    assert torch.allclose(combined_latent[:, num_classes:], inner_latent_z), "combined_latent 的 latent_z 部分不正确"
    assert dp_recon.shape == x.shape, "DP_AutoCncoder 重构输出尺寸不正确"
    assert dp_logits.shape == (batch_size, num_classes), "DP_AutoCncoder logits 输出尺寸不正确"
    assert dp_latent_z.shape == (batch_size, 24), "DP_AutoCncoder latent_z 输出尺寸不正确"
    print("New_Net input/output shape test passed.")


if __name__ == "__main__":
    test_new_net()
