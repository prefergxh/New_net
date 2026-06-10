import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvUnit(nn.Module):
    """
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


class DecoderUpBlock(nn.Module):
    """
    DUp2 / DUp3: MaxUnPool 后接多个 Conv Unit。
    如果未传入 MaxPool 索引，则退化为 nearest 上采样，方便单独调试 Decoder。
    """
    def __init__(self, in_channels, out_channels, num_conv_units):
        super(DecoderUpBlock, self).__init__()
        self.unpool = nn.MaxUnpool1d(kernel_size=2, stride=2)
        layers = []
        for i in range(num_conv_units):
            layers.append(
                ConvUnit(
                    in_channels if i == 0 else out_channels,
                    out_channels
                )
            )
        self.conv = nn.Sequential(*layers)

    def forward(self, x, indices=None, output_size=None):
        if indices is not None and output_size is not None:
            x = self.unpool(x, indices, output_size=output_size)
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class Encoder(nn.Module):
    """
    Encoder 结构与图片一致:
    EDown2 -> EDown2 -> EDown3 -> EDown3 -> EDown3

    输入:  [B, 2, 256]
    输出:  [B, 512, 8]
    """
    def __init__(self, in_channels=2, channels=(32, 64, 128, 256, 512)):
        super(Encoder, self).__init__()
        self.blocks = nn.ModuleList([
            EncoderDownBlock(in_channels, channels[0], num_conv_units=2),
            EncoderDownBlock(channels[0], channels[1], num_conv_units=2),
            EncoderDownBlock(channels[1], channels[2], num_conv_units=3),
            EncoderDownBlock(channels[2], channels[3], num_conv_units=3),
            EncoderDownBlock(channels[3], channels[4], num_conv_units=3),
        ])

    def forward(self, x, return_pool_info=False):
        indices = []
        output_sizes = []

        for block in self.blocks:
            x, pool_indices, output_size = block(x)
            indices.append(pool_indices)
            output_sizes.append(output_size)

        if return_pool_info:
            return x, indices, output_sizes
        return x


class Decoder(nn.Module):
    """
    Decoder 结构与图片一致:
    DUp3 -> DUp3 -> DUp3 -> DUp2 -> DUp2

    输入:  [B, 512, 8]
    输出:  [B, 2, 256]
    """
    def __init__(self, out_channels=2, channels=(32, 64, 128, 256, 512)):
        super(Decoder, self).__init__()
        self.blocks = nn.ModuleList([
            DecoderUpBlock(channels[4], channels[3], num_conv_units=3),
            DecoderUpBlock(channels[3], channels[2], num_conv_units=3),
            DecoderUpBlock(channels[2], channels[1], num_conv_units=3),
            DecoderUpBlock(channels[1], channels[0], num_conv_units=2),
            DecoderUpBlock(channels[0], out_channels, num_conv_units=2),
        ])

    def forward(self, x, pool_indices=None, output_sizes=None):
        if pool_indices is None:
            pool_indices = [None] * len(self.blocks)
        else:
            pool_indices = list(reversed(pool_indices))

        if output_sizes is None:
            output_sizes = [None] * len(self.blocks)
        else:
            output_sizes = list(reversed(output_sizes))

        for block, indices, output_size in zip(self.blocks, pool_indices, output_sizes):
            x = block(x, indices, output_size)
        return x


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


class DM_Block(nn.Module):
    """
    适配信号 [B, 2, 256] 的 1D 低维映射模块。
    多层 Conv1d 逐步提取和压缩时序特征，最后输出低维 embedding。
    """
    def __init__(self, in_channels=2, hidden_dim=500, embedding_dim=5):
        super(DM_Block, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=15, padding=7, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=15, padding=7, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(64, 128, kernel_size=11, padding=5, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(128, 256, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),

            nn.Conv1d(256, 256, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )
        self.projection = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, embedding_dim)
        )

    def forward(self, x):
        if x.dim() != 3:
            raise ValueError("DM_Block 输入应为 [B, C, L]，例如 [B, 2, 256]")
        x = self.features(x)
        return self.projection(x)
    


class DP_AutoCncoder(nn.Module):
    """
    Encoder + Decoder + Classifier 组合模型。
    输入信号 [B, 2, 256]，输出重构信号和分类 logits。
    """
    def __init__(self, in_channels=2, channels=(32, 64, 128, 256, 512),
                 hidden_dim=256, num_classes=9):
        super(DP_AutoCncoder, self).__init__()
        self.encoder = Encoder(in_channels=in_channels, channels=channels)
        self.decoder = Decoder(out_channels=in_channels, channels=channels)
        self.classifier = Classifier(
            in_channels=channels[-1],
            feature_length=8,
            hidden_dim=hidden_dim,
            num_classes=num_classes
        )

    def forward(self, x):
        z, pool_indices, output_sizes = self.encoder(x, return_pool_info=True)
        recon = self.decoder(z, pool_indices=pool_indices, output_sizes=output_sizes)
        logits = self.classifier(z)
        return recon, logits


class DMAE_Net(nn.Module):
    """
    总模型，由 DP_AutoCncoder 和 DM_Block 两个组件组成。

    stage="train1":
        输入信号，返回 logits 和重构信号，用于训练 DP_AutoCncoder。
    stage="train2":
        返回原始信号和重构信号的低维表示，用于训练 DM_Block。
        该阶段是否冻结 DP_AutoCncoder 由训练脚本显式调用 freeze_dp_autoencoder() 控制。
    stage="test":
        返回 logits，以及原始信号和重构信号的低维表示。
    """
    def __init__(self, in_channels=2, channels=(32, 64, 128, 256, 512),
                 classifier_hidden_dim=256, dm_hidden_dim=500,
                 embedding_dim=5, num_classes=9):
        super(DMAE_Net, self).__init__()
        self.dp_autoencoder = DP_AutoCncoder(
            in_channels=in_channels,
            channels=channels,
            hidden_dim=classifier_hidden_dim,
            num_classes=num_classes
        )
        self.dm_block = DM_Block(
            in_channels=in_channels,
            hidden_dim=dm_hidden_dim,
            embedding_dim=embedding_dim
        )

    def freeze_dp_autoencoder(self):
        for param in self.dp_autoencoder.parameters():
            param.requires_grad = False

    def unfreeze_dp_autoencoder(self):
        for param in self.dp_autoencoder.parameters():
            param.requires_grad = True

    def forward(self, x, stage="train1"):
        if stage in ("train1", "stage1", 1):
            recon, logits = self.dp_autoencoder(x)
            return logits, recon

        if stage in ("train2", "stage2", 2):
            recon, _ = self.dp_autoencoder(x)
            origin_embedding = self.dm_block(x)
            recon_embedding = self.dm_block(recon)
            return origin_embedding, recon_embedding

        if stage in ("test", "eval", "inference"):
            recon, logits = self.dp_autoencoder(x)
            origin_embedding = self.dm_block(x)
            recon_embedding = self.dm_block(recon)
            return logits, origin_embedding, recon_embedding

        raise ValueError("stage 必须是 'train1'、'train2' 或 'test'")


def test_dmae_net():
    batch_size = 4
    num_classes = 9
    x = torch.randn(batch_size, 2, 256)

    encoder = Encoder()
    decoder = Decoder()
    classifier = Classifier(num_classes=num_classes)
    dm_block = DM_Block(embedding_dim=5)
    model = DMAE_Net(num_classes=num_classes, embedding_dim=5)
    dp_autoencoder = DP_AutoCncoder(num_classes=num_classes)

    encoder.eval()
    decoder.eval()
    classifier.eval()
    dm_block.eval()
    model.eval()
    dp_autoencoder.eval()

    with torch.no_grad():
        z, pool_indices, output_sizes = encoder(x, return_pool_info=True)
        decoder_out = decoder(z, pool_indices=pool_indices, output_sizes=output_sizes)
        logits = classifier(z)
        dm_embedding = dm_block(x)
        train1_logits, train1_recon = model(x, stage="train1")
        model.freeze_dp_autoencoder()
        train2_origin_embedding, train2_recon_embedding = model(x, stage="train2")
        dp_frozen = not any(param.requires_grad for param in model.dp_autoencoder.parameters())
        model.unfreeze_dp_autoencoder()
        dp_unfrozen = all(param.requires_grad for param in model.dp_autoencoder.parameters())
        test_logits, test_origin_embedding, test_recon_embedding = model(x, stage="test")
        recon, dp_logits = dp_autoencoder(x)

    print("Input shape:       ", tuple(x.shape))
    print("Encoder output:    ", tuple(z.shape))
    print("Decoder output:    ", tuple(decoder_out.shape))
    print("Classifier output: ", tuple(logits.shape))
    print("DM_Block embedding:", tuple(dm_embedding.shape))
    print("DMAE train1 logits:", tuple(train1_logits.shape))
    print("DMAE train1 recon: ", tuple(train1_recon.shape))
    print("DMAE train2 origin:", tuple(train2_origin_embedding.shape))
    print("DMAE train2 recon: ", tuple(train2_recon_embedding.shape))
    print("DP frozen:         ", dp_frozen)
    print("DP unfrozen:       ", dp_unfrozen)
    print("DMAE test logits:  ", tuple(test_logits.shape))
    print("DMAE test origin:  ", tuple(test_origin_embedding.shape))
    print("DMAE test recon:   ", tuple(test_recon_embedding.shape))
    print("DP recon output:   ", tuple(recon.shape))
    print("DP logits output:  ", tuple(dp_logits.shape))

    assert z.shape == (batch_size, 512, 8), "Encoder 输出尺寸不正确"
    assert decoder_out.shape == x.shape, "Decoder 输出尺寸不正确"
    assert logits.shape == (batch_size, num_classes), "Classifier 输出尺寸不正确"
    assert dm_embedding.shape == (batch_size, 5), "DM_Block 输出尺寸不正确"
    assert train1_logits.shape == (batch_size, num_classes), "DMAE_Net train1 logits 输出尺寸不正确"
    assert train1_recon.shape == x.shape, "DMAE_Net train1 重构输出尺寸不正确"
    assert train2_origin_embedding.shape == (batch_size, 5), "DMAE_Net train2 原始信号降维输出尺寸不正确"
    assert train2_recon_embedding.shape == (batch_size, 5), "DMAE_Net train2 重构信号降维输出尺寸不正确"
    assert dp_frozen, "freeze_dp_autoencoder 未正确冻结 DP_AutoCncoder"
    assert dp_unfrozen, "unfreeze_dp_autoencoder 未正确解冻 DP_AutoCncoder"
    assert test_logits.shape == (batch_size, num_classes), "DMAE_Net test logits 输出尺寸不正确"
    assert test_origin_embedding.shape == (batch_size, 5), "DMAE_Net test 原始信号降维输出尺寸不正确"
    assert test_recon_embedding.shape == (batch_size, 5), "DMAE_Net test 重构信号降维输出尺寸不正确"
    assert recon.shape == x.shape, "DP_AutoCncoder 重构输出尺寸不正确"
    assert dp_logits.shape == (batch_size, num_classes), "DP_AutoCncoder logits 输出尺寸不正确"
    print("DMAE_Net input/output shape test passed.")


if __name__ == "__main__":
    test_dmae_net()
