import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepMetricLoss(nn.Module):
    """
    深度度量学习损失:

        L = 1 / (2K) * sum_i [
            y_i * d(h_i, h_tilde_i)
            + (1 - y_i) * max(T_mar - d(h_i, h_tilde_i), 0)^2
        ]

    其中 y_i=1 表示正样本对，y_i=0 表示负样本对。
    """
    def __init__(self, margin=1.0, eps=1e-8):
        super(DeepMetricLoss, self).__init__()
        self.margin = margin
        self.eps = eps

    def forward(self, h, h_tilde, pair_labels):
        pair_labels = pair_labels.float().view(-1)
        distances = F.pairwise_distance(h, h_tilde, p=2, eps=self.eps)
        positive_loss = pair_labels * distances
        negative_loss = (1.0 - pair_labels) * torch.clamp(self.margin - distances, min=0.0).pow(2)
        return 0.5 * (positive_loss + negative_loss).mean()
