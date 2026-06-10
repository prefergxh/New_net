import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvUnit(nn.Module):
    """
    Conv1d + BN + ReLU，保持与 New_Net 相同的底层卷积单元。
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
    与 New_Net 一致的编码器下采样块:
    多个 ConvUnit 后接 MaxPool1d，并返回反池化所需的 indices/output_size。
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
    DHRNet 侧向瓶颈:
    从分类主干的中间特征 x_l 压缩得到 z_l，再投影回 x_l 的通道维度供 decoder 融合。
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
    DHRNet 自顶向下解码的单个 stage:
    上层重构特征 unpool 到当前层尺度，降通道后与当前层 lateral 相加。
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
    论文式 DHR decoder:
    对分类主干每个 stage 的特征都建立 bottleneck lateral，然后从最深层逐级融合到输入尺度。
    """
    def __init__(self, out_channels=2, channels=(32, 64, 128, 256, 512),
                 bottleneck_channels=8):
        super(DHRDecoder1D, self).__init__()
        self.laterals = nn.ModuleList([
            BottleneckLateral1D(channel, bottleneck_channels)
            for channel in channels
        ])
        self.top_refine = ConvUnit(channels[-1], channels[-1])
        self.stages = nn.ModuleList([
            DHRDecoderStage1D(channels[4], channels[3], num_conv_units=3),
            DHRDecoderStage1D(channels[3], channels[2], num_conv_units=3),
            DHRDecoderStage1D(channels[2], channels[1], num_conv_units=3),
            DHRDecoderStage1D(channels[1], channels[0], num_conv_units=2),
        ])
        self.output_unpool = nn.MaxUnpool1d(kernel_size=2, stride=2)
        self.output_refine = nn.Sequential(
            ConvUnit(channels[0], channels[0]),
            nn.Conv1d(channels[0], out_channels, kernel_size=3, padding=1)
        )

    def forward(self, stage_features, pool_indices=None, output_sizes=None):
        if len(stage_features) != len(self.laterals):
            raise ValueError("stage_features 数量必须与 DHR lateral 数量一致")

        if pool_indices is None:
            pool_indices = [None] * len(stage_features)
        if output_sizes is None:
            output_sizes = [None] * len(stage_features)

        pooled_bottlenecks = []
        lateral_features = []
        for feature, lateral_block in zip(stage_features, self.laterals):
            z, lateral = lateral_block(feature)
            pooled_bottlenecks.append(torch.amax(z, dim=-1))
            lateral_features.append(lateral)

        x = self.top_refine(lateral_features[-1])

        for stage, feature_idx in zip(self.stages, range(len(stage_features) - 2, -1, -1)):
            x = stage(
                x,
                lateral_features[feature_idx],
                indices=pool_indices[feature_idx + 1],
                output_size=output_sizes[feature_idx + 1]
            )

        if pool_indices[0] is not None and output_sizes[0] is not None:
            x = self.output_unpool(x, pool_indices[0], output_size=output_sizes[0])
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        recon = self.output_refine(x)
        latent_z = torch.cat(pooled_bottlenecks, dim=1)

        return recon, latent_z


class Classifier(nn.Module):
    """
    两层全连接分类器，用于分类主干最深层特征 [B, 512, 8]。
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


class DHR_Net(nn.Module):
    """
    论文式 DHR_Net:
    单一分类主干同时提供 logits 和多层 DHR bottleneck latent。
    """
    def __init__(self, in_channels=2, channels=(32, 64, 128, 256, 512),
                 classifier_hidden_dim=256, bottleneck_channels=8, num_classes=9):
        super(DHR_Net, self).__init__()
        block_specs = [
            (in_channels, channels[0], 2),
            (channels[0], channels[1], 2),
            (channels[1], channels[2], 3),
            (channels[2], channels[3], 3),
            (channels[3], channels[4], 3),
        ]

        self.backbone_blocks = nn.ModuleList([
            EncoderDownBlock(in_ch, out_ch, num_units)
            for in_ch, out_ch, num_units in block_specs
        ])
        self.classifier = Classifier(
            in_channels=channels[-1],
            feature_length=8,
            hidden_dim=classifier_hidden_dim,
            num_classes=num_classes
        )
        self.decoder = DHRDecoder1D(
            out_channels=in_channels,
            channels=channels,
            bottleneck_channels=bottleneck_channels
        )

    def forward(self, x):
        stage_features = []
        pool_indices = []
        output_sizes = []

        for block in self.backbone_blocks:
            x, indices, output_size = block(x)
            stage_features.append(x)
            pool_indices.append(indices)
            output_sizes.append(output_size)

        logits = self.classifier(stage_features[-1])
        recon, latent_z = self.decoder(
            stage_features,
            pool_indices=pool_indices,
            output_sizes=output_sizes
        )
        combined_latent = torch.cat([logits, latent_z], dim=1)

        return recon, logits, combined_latent


def test_dhr_net():
    batch_size = 4
    num_classes = 9
    bottleneck_channels = 8
    num_stages = 5
    x = torch.randn(batch_size, 2, 256)

    model = DHR_Net(num_classes=num_classes, bottleneck_channels=bottleneck_channels)
    model.eval()

    with torch.no_grad():
        recon, logits, combined_latent = model(x)

    expected_latent_dim = num_classes + num_stages * bottleneck_channels

    print("Input shape:       ", tuple(x.shape))
    print("DHR_Net recon:     ", tuple(recon.shape))
    print("DHR_Net logits:    ", tuple(logits.shape))
    print("Combined latent:   ", tuple(combined_latent.shape))

    assert recon.shape == x.shape, "DHR_Net 重构输出尺寸不正确"
    assert logits.shape == (batch_size, num_classes), "DHR_Net logits 输出尺寸不正确"
    assert combined_latent.shape == (batch_size, expected_latent_dim), "DHR_Net combined_latent 输出尺寸不正确"
    assert torch.allclose(combined_latent[:, :num_classes], logits), "combined_latent 的 logits 部分不正确"
    print("DHR_Net input/output shape test passed.")


if __name__ == "__main__":
    test_dhr_net()
