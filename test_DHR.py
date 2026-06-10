import os
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from model.DHR_Net import DHR_Net
from dataset.dataset_tools import Load_Data_OSR
from components.metric import open_set_classification_metrics
from components.OpenMax import compute_mavs_and_distances
from components.OpenMax import fit_weibull_models
from components.OpenMax import openmax_inference
from components.utilsall import load_model


os.environ['CUDA_VISIBLE_DEVICES'] = '0'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

dataset_name = 'ManyTx'
dataset_path = './dataset/'
label_known = 9
label_unknown = 3
num_known_classes = label_known
TEST_MAX_BATCHES = None
OPENMAX_TAIL_SIZE = 10
OPENMAX_ALPHA = 3
OPENMAX_EPSILON = 0.4

CHECKPOINT_FILE = "my_checkpoint_DHR_Net_train.pth.tar"
# 如需测试验证集最优权重，可改为:
# CHECKPOINT_FILE = "work_dirs/DHR_Net/best_acc_checkpoint_DHR_Net.pth.tar"


def prepare_signal(data):
    """
    DHR_Net 使用 [B, 2, 256]。
    如果数据集返回 [B, 256, 2]，这里转置为新格式。
    """
    if data.dim() == 3 and data.size(1) == 256 and data.size(2) == 2:
        data = data.permute(0, 2, 1).contiguous()
    return data


def main():
    train_loader, valid_loader, test_loader = Load_Data_OSR(
        dataset_name,
        dataset_path,
        batch_size=32,
        num_known=label_known,
        num_unknown=label_unknown
    )

    model = DHR_Net(in_channels=2, num_classes=num_known_classes).to(DEVICE)
    load_model(CHECKPOINT_FILE, model, device=DEVICE)
    model.eval()

    print("=> 正在基于训练集计算 DHR_Net CROSR/OpenMax MAV 和距离分布...")
    mavs, distances = compute_mavs_and_distances(
        model=model,
        train_loader=train_loader,
        num_classes=num_known_classes,
        device=DEVICE,
        prepare_fn=prepare_signal
    )
    weibull_models = fit_weibull_models(distances, tail_size=OPENMAX_TAIL_SIZE)
    print(f"=> MAV 类别数: {len(mavs)}  Weibull 类别数: {len(weibull_models)}")

    all_preds = []
    all_targets = []
    all_anomaly_scores = []
    all_binary_labels = []

    loop = tqdm(test_loader, desc="DHR_Net OpenMax Test")
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(loop):
            if TEST_MAX_BATCHES is not None and batch_idx >= TEST_MAX_BATCHES:
                break

            data = prepare_signal(data).to(DEVICE)
            targets = targets.to(DEVICE)

            _, logits, combined_latent = model(data)
            final_preds, openmax_probs = openmax_inference(
                batch_logits_tensor=logits,
                batch_features_tensor=combined_latent,
                mavs=mavs,
                weibull_models=weibull_models,
                alpha=OPENMAX_ALPHA,
                epsilon=OPENMAX_EPSILON,
                device=DEVICE
            )

            unknown_scores = openmax_probs[:, num_known_classes]

            all_preds.extend(final_preds.detach().cpu().numpy())
            all_targets.extend(targets.detach().cpu().numpy())
            all_anomaly_scores.extend(unknown_scores.detach().cpu().numpy())
            all_binary_labels.extend((targets >= num_known_classes).long().detach().cpu().numpy())

            current_metrics = open_set_classification_metrics(
                preds=all_preds,
                targets=all_targets,
                num_known=num_known_classes,
                unknown_label=-1
            )
            loop.set_postfix(
                OA=f"{current_metrics['OA'] * 100:.2f}%",
                DR=f"{current_metrics['DR'] * 100:.2f}%",
                ER=f"{current_metrics['ER'] * 100:.2f}%"
            )

    metrics = open_set_classification_metrics(
        preds=all_preds,
        targets=all_targets,
        num_known=num_known_classes,
        unknown_label=-1
    )

    labels_array = np.asarray(all_binary_labels)
    anomaly_scores = np.asarray(all_anomaly_scores)
    if len(np.unique(labels_array)) < 2:
        auc_score = float("nan")
    else:
        auc_score = roc_auc_score(labels_array, anomaly_scores)

    print(
        f"DR:{metrics['DR'] * 100:.2f}% "
        f"ER:{metrics['ER'] * 100:.2f}% "
        f"OA:{metrics['OA'] * 100:.2f}% "
        f"AA:{metrics['AA'] * 100:.2f}% "
        f"Kappa:{metrics['Kappa']:.4f}"
    )
    print(
        f"M_unknown:{metrics['M_unknown']} "
        f"M_new:{metrics['M_new']} "
        f"M_old:{metrics['M_old']} "
        f"correct:{metrics['correct']} "
        f"total:{metrics['total']}"
    )
    print(
        f"DHR_Net OpenMax unknown score mean:{anomaly_scores.mean():.6f} "
        f"min:{anomaly_scores.min():.6f} "
        f"max:{anomaly_scores.max():.6f}"
    )
    print(f"开集拒识 AUC: {auc_score:.4f}")


if __name__ == "__main__":
    main()
