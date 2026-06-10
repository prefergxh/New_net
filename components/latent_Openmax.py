import torch
import numpy as np
import libmr


def split_combined_latent(combined_latent, num_classes):
    return combined_latent[:, num_classes:]


def compute_mavs_and_distances(model, train_loader, num_classes, device='cpu',
                               max_batches=None, prepare_fn=None):
    """
    latent_z-only OpenMax: 只使用 DHR 重构分支的 latent_z 建模。
    已知类分类结果仍由 logits 判定，MAV/Weibull 只在 latent_z 空间计算。
    """
    model.eval()
    class_latents = {i: [] for i in range(num_classes)}

    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            if prepare_fn is not None:
                inputs = prepare_fn(inputs)
            inputs = inputs.to(device)
            labels = labels.to(device)

            _, logits, combined_latent = model(inputs)
            latent_z = split_combined_latent(combined_latent, num_classes)
            preds = torch.argmax(logits, dim=1)

            for i in range(len(labels)):
                if preds[i] == labels[i]:
                    class_latents[labels[i].item()].append(
                        latent_z[i].detach().cpu().numpy()
                    )

    mavs = {}
    dists = {i: [] for i in range(num_classes)}

    for c in range(num_classes):
        if len(class_latents[c]) == 0:
            continue

        latents_c = np.array(class_latents[c], dtype=np.float64)
        mavs[c] = np.mean(latents_c, axis=0)

        for latent in latents_c:
            dist = np.linalg.norm(latent - mavs[c])
            dists[c].append(dist)

    return mavs, dists


def fit_weibull_models(distances, tail_size=10):
    weibull_models = {}

    for c, dists in distances.items():
        if len(dists) == 0:
            continue

        mr = libmr.MR()
        dists = np.array(dists, dtype=np.float64)
        actual_tail_size = min(tail_size, len(dists))
        mr.fit_high(dists, actual_tail_size)
        weibull_models[c] = mr

    return weibull_models


def latent_openmax_inference(batch_logits_tensor, batch_combined_latent_tensor,
                             mavs, weibull_models, alpha=3, epsilon=0.4,
                             device='cpu'):
    """
    只用 latent_z 计算拒识风险。

    logits 仅用于:
        1. 选择 closed-set 预测类别
        2. top-alpha 类别排序

    latent_z 用于:
        1. 到各类别 MAV 的距离
        2. Weibull unknown risk
        3. unknown score / AUC
    """
    batch_logits = batch_logits_tensor.detach().cpu().numpy()
    batch_combined_latent = batch_combined_latent_tensor.detach().cpu().numpy()
    batch_size, num_classes = batch_logits.shape
    batch_latent = batch_combined_latent[:, num_classes:]
    alpha = min(alpha, num_classes)

    batch_preds = []
    batch_scores = []

    for b in range(batch_size):
        logits = batch_logits[b]
        latent = batch_latent[b]
        sorted_indices = np.argsort(logits)[::-1]
        closed_set_pred = sorted_indices[0]

        risks = []
        for i in range(alpha):
            c = sorted_indices[i]
            if c not in mavs or c not in weibull_models:
                risks.append(0.0)
                continue
            if latent.shape[0] != mavs[c].shape[0]:
                raise ValueError(
                    f"latent_z 维度({latent.shape[0]})与类别 {c} 的 MAV 维度({mavs[c].shape[0]})不一致"
                )

            dist = np.linalg.norm(latent - mavs[c])
            w_score = np.clip(weibull_models[c].w_score(dist), 0.0, 1.0)
            weighted_risk = ((alpha - i) / alpha) * w_score
            risks.append(weighted_risk)

        unknown_score = max(risks) if len(risks) > 0 else 0.0
        if unknown_score > epsilon:
            predicted_class = -1
        else:
            predicted_class = int(closed_set_pred)

        batch_preds.append(predicted_class)
        batch_scores.append(unknown_score)

    predicted_classes_tensor = torch.tensor(batch_preds, dtype=torch.long, device=device)
    unknown_scores_tensor = torch.tensor(batch_scores, dtype=torch.float32, device=device)

    return predicted_classes_tensor, unknown_scores_tensor
