import torch
import torch.nn as nn
import torch.nn.functional as F


class EMACenterLoss(nn.Module):
    """
    EMA 版本的 latent center loss。

    centers 不是可学习参数，而是每个 batch 后用滑动平均更新的类别原型。
    forward 只负责计算 latent_z 到对应类别中心的距离损失。
    """
    def __init__(self, num_classes, feature_dim, momentum=0.9, normalize=True):
        super(EMACenterLoss, self).__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.momentum = momentum
        self.normalize = normalize
        self.register_buffer("centers", torch.zeros(num_classes, feature_dim))
        self.register_buffer("initialized", torch.zeros(num_classes, dtype=torch.bool))

    def _prepare_features(self, features):
        if self.normalize:
            return F.normalize(features, p=2, dim=1)
        return features

    @torch.no_grad()
    def _initialize_missing_centers(self, features, labels):
        features = self._prepare_features(features.detach())
        for class_idx in labels.unique():
            class_idx = int(class_idx.item())
            if class_idx < 0 or class_idx >= self.num_classes:
                continue
            if self.initialized[class_idx].item():
                continue
            mask = labels == class_idx
            self.centers[class_idx] = features[mask].mean(dim=0)
            self.initialized[class_idx] = True

    def forward(self, features, labels):
        if features.size(1) != self.feature_dim:
            raise ValueError(
                f"features 维度({features.size(1)})与 center 维度({self.feature_dim})不一致"
            )

        self._initialize_missing_centers(features, labels)

        features = self._prepare_features(features)
        centers = self.centers[labels].detach()
        if self.normalize:
            centers = F.normalize(centers, p=2, dim=1)
        return ((features - centers) ** 2).sum(dim=1).mean()

    @torch.no_grad()
    def update_centers(self, features, labels):
        features = self._prepare_features(features.detach())
        for class_idx in labels.unique():
            class_idx = int(class_idx.item())
            if class_idx < 0 or class_idx >= self.num_classes:
                continue

            mask = labels == class_idx
            batch_center = features[mask].mean(dim=0)
            if not self.initialized[class_idx].item():
                self.centers[class_idx] = batch_center
                self.initialized[class_idx] = True
            else:
                self.centers[class_idx] = (
                    self.momentum * self.centers[class_idx]
                    + (1.0 - self.momentum) * batch_center
                )
                if self.normalize:
                    self.centers[class_idx] = F.normalize(
                        self.centers[class_idx].unsqueeze(0), p=2, dim=1
                    ).squeeze(0)
