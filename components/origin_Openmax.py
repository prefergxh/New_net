import torch
import numpy as np
import libmr


def compute_mavs_and_distances(model, train_loader, num_classes, device='cpu',
                               max_batches=None, prepare_fn=None):
    """
    原始 OpenMax: 只使用分类 logits 计算每个已知类的 MAV 和距离分布。
    """
    model.eval()
    class_logits = {i: [] for i in range(num_classes)}

    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            if prepare_fn is not None:
                inputs = prepare_fn(inputs)
            inputs = inputs.to(device)
            labels = labels.to(device)

            _, logits, _ = model(inputs)
            preds = torch.argmax(logits, dim=1)

            for i in range(len(labels)):
                if preds[i] == labels[i]:
                    class_logits[labels[i].item()].append(
                        logits[i].detach().cpu().numpy()
                    )

    mavs = {}
    dists = {i: [] for i in range(num_classes)}

    for c in range(num_classes):
        if len(class_logits[c]) == 0:
            continue

        logits_c = np.array(class_logits[c], dtype=np.float64)
        mavs[c] = np.mean(logits_c, axis=0)

        for logit in logits_c:
            dist = np.linalg.norm(logit - mavs[c])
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


def openmax_inference(batch_logits_tensor, mavs, weibull_models,
                      alpha=3, epsilon=0.4, device='cpu'):
    """
    原始 OpenMax 推理: top-alpha 排序、距离计算和 Weibull 重校准都只基于 logits。
    """
    batch_logits = batch_logits_tensor.detach().cpu().numpy()
    batch_size, num_classes = batch_logits.shape
    alpha = min(alpha, num_classes)

    batch_preds = []
    batch_probs = []

    for b in range(batch_size):
        logits = batch_logits[b]
        sorted_indices = np.argsort(logits)[::-1]
        weights = np.ones(num_classes)

        for i in range(alpha):
            c = sorted_indices[i]
            if c not in mavs or c not in weibull_models:
                continue
            if logits.shape[0] != mavs[c].shape[0]:
                raise ValueError(
                    f"logits 维度({logits.shape[0]})与类别 {c} 的 MAV 维度({mavs[c].shape[0]})不一致"
                )

            dist = np.linalg.norm(logits - mavs[c])
            w_score = np.clip(weibull_models[c].w_score(dist), 0.0, 1.0)
            weights[c] = 1 - ((alpha - i) / alpha) * w_score

        pos_logits = logits - np.min(logits)
        recalibrated_logits = pos_logits * weights
        unknown_logit = np.sum(pos_logits * (1 - weights))

        final_logits = np.append(recalibrated_logits, unknown_logit)
        e_x = np.exp(final_logits - np.max(final_logits))
        openmax_probs = e_x / e_x.sum()

        predicted_class = np.argmax(openmax_probs)
        max_prob = np.max(openmax_probs)

        if predicted_class == num_classes or max_prob < epsilon:
            predicted_class = -1

        batch_preds.append(predicted_class)
        batch_probs.append(openmax_probs)

    predicted_classes_tensor = torch.tensor(batch_preds, dtype=torch.long, device=device)
    openmax_probs_tensor = torch.tensor(np.array(batch_probs), dtype=torch.float32, device=device)

    return predicted_classes_tensor, openmax_probs_tensor
