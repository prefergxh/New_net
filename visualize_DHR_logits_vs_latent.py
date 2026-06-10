import os
import torch
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from model.DHR_Net import DHR_Net
from dataset.dataset_tools import Load_Data_OSR
from components.utilsall import load_model


os.environ['CUDA_VISIBLE_DEVICES'] = '0'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

dataset_name = 'ManyTx'
dataset_path = './dataset/'
label_known = 9
label_unknown = 3
num_known_classes = label_known
batch_size = 32
MAX_BATCHES_PER_SPLIT = None
CHECKPOINT_FILE = "my_checkpoint_DHR_Net_train.pth.tar"
# 如需可视化验证集最优权重，可改为:
# CHECKPOINT_FILE = "work_dirs/DHR_Net/best_acc_checkpoint_DHR_Net.pth.tar"
SAVE_DIR = "work_dirs/DHR_Net_logits_vs_latent_diagnostics"
TSNE_PERPLEXITY = 30
TSNE_RANDOM_STATE = 0


def make_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def prepare_signal(data):
    if data.dim() == 3 and data.size(1) == 256 and data.size(2) == 2:
        data = data.permute(0, 2, 1).contiguous()
    return data


def extract_features(model, loader, split_name, max_batches=None):
    logits_values = []
    latent_values = []
    label_values = []
    group_values = []

    loop = tqdm(loader, desc=f"Extract {split_name}")
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(loop):
            if max_batches is not None and batch_idx >= max_batches:
                break

            data = prepare_signal(data).to(DEVICE)
            _, logits, combined_latent = model(data)
            latent_z = combined_latent[:, num_known_classes:]

            logits_values.append(logits.detach().cpu().numpy())
            latent_values.append(latent_z.detach().cpu().numpy())
            label_values.append(targets.detach().cpu().numpy())
            group_values.extend([split_name] * targets.size(0))

    if len(logits_values) == 0:
        return (
            np.empty((0, num_known_classes)),
            np.empty((0, 24)),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=object)
        )

    return (
        np.concatenate(logits_values, axis=0),
        np.concatenate(latent_values, axis=0),
        np.concatenate(label_values, axis=0),
        np.asarray(group_values, dtype=object)
    )


def split_test_known_unknown(test_features, test_labels):
    known_mask = test_labels < num_known_classes
    unknown_mask = test_labels >= num_known_classes

    return (
        test_features[known_mask],
        test_labels[known_mask],
        np.full(np.sum(known_mask), "test_known", dtype=object),
        test_features[unknown_mask],
        test_labels[unknown_mask],
        np.full(np.sum(unknown_mask), "test_unknown", dtype=object)
    )


def draw_embedding(points, groups, title, save_path):
    styles = {
        "train_known": ("#d62728", "o"),
        "test_known": ("#1f77b4", "^"),
        "test_unknown": ("#2ca02c", "x"),
    }

    plt.figure(figsize=(7, 6), dpi=300)
    for group_name, (color, marker) in styles.items():
        mask = groups == group_name
        if not np.any(mask):
            continue
        plt.scatter(
            points[mask, 0],
            points[mask, 1],
            c=color,
            marker=marker,
            s=10,
            alpha=0.75,
            linewidths=0.5,
            label=group_name
        )

    plt.title(title)
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.legend(frameon=False)
    plt.grid(linestyle="--", alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def draw_class_embedding(points, labels, title, save_path):
    plt.figure(figsize=(7, 6), dpi=300)
    cmap = plt.get_cmap("tab10")

    for class_idx in range(num_known_classes):
        mask = labels == class_idx
        if not np.any(mask):
            continue
        plt.scatter(
            points[mask, 0],
            points[mask, 1],
            color=cmap(class_idx % 10),
            marker="o",
            s=10,
            alpha=0.75,
            linewidths=0.4,
            label=f"class_{class_idx}"
        )

    plt.title(title)
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.legend(frameon=False, ncol=2, fontsize=8)
    plt.grid(linestyle="--", alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def reduce_and_draw(features, groups, feature_name):
    pca = PCA(n_components=2, random_state=TSNE_RANDOM_STATE)
    pca_points = pca.fit_transform(features)
    draw_embedding(
        pca_points,
        groups,
        f"{feature_name} PCA",
        os.path.join(SAVE_DIR, f"{feature_name}_pca.png")
    )

    perplexity = min(TSNE_PERPLEXITY, max(5, (len(features) - 1) // 3))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=TSNE_RANDOM_STATE
    )
    tsne_points = tsne.fit_transform(features)
    draw_embedding(
        tsne_points,
        groups,
        f"{feature_name} t-SNE",
        os.path.join(SAVE_DIR, f"{feature_name}_tsne.png")
    )


def reduce_and_draw_by_class(features, labels, feature_name):
    pca = PCA(n_components=2, random_state=TSNE_RANDOM_STATE)
    pca_points = pca.fit_transform(features)
    draw_class_embedding(
        pca_points,
        labels,
        f"train_known {feature_name} PCA by class",
        os.path.join(SAVE_DIR, f"train_known_{feature_name}_pca_by_class.png")
    )

    perplexity = min(TSNE_PERPLEXITY, max(5, (len(features) - 1) // 3))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=TSNE_RANDOM_STATE
    )
    tsne_points = tsne.fit_transform(features)
    draw_class_embedding(
        tsne_points,
        labels,
        f"train_known {feature_name} t-SNE by class",
        os.path.join(SAVE_DIR, f"train_known_{feature_name}_tsne_by_class.png")
    )


def main():
    make_dir(SAVE_DIR)

    train_loader, valid_loader, test_loader = Load_Data_OSR(
        dataset_name,
        dataset_path,
        batch_size=batch_size,
        num_known=label_known,
        num_unknown=label_unknown
    )

    model = DHR_Net(in_channels=2, num_classes=num_known_classes).to(DEVICE)
    load_model(CHECKPOINT_FILE, model, device=DEVICE)
    model.eval()

    train_logits, train_latent, train_labels, train_groups = extract_features(
        model,
        train_loader,
        "train_known",
        max_batches=MAX_BATCHES_PER_SPLIT
    )
    test_logits, test_latent, test_labels, _ = extract_features(
        model,
        test_loader,
        "test",
        max_batches=MAX_BATCHES_PER_SPLIT
    )

    test_known_logits, test_known_labels, test_known_groups, test_unknown_logits, test_unknown_labels, test_unknown_groups = (
        split_test_known_unknown(test_logits, test_labels)
    )
    test_known_latent, _, _, test_unknown_latent, _, _ = split_test_known_unknown(test_latent, test_labels)

    all_logits = np.concatenate([train_logits, test_known_logits, test_unknown_logits], axis=0)
    all_latent = np.concatenate([train_latent, test_known_latent, test_unknown_latent], axis=0)
    all_labels = np.concatenate([train_labels, test_known_labels, test_unknown_labels], axis=0)
    all_groups = np.concatenate([train_groups, test_known_groups, test_unknown_groups], axis=0)

    np.savez(
        os.path.join(SAVE_DIR, "logits_vs_latent_features.npz"),
        logits=all_logits,
        latent_z=all_latent,
        labels=all_labels,
        groups=all_groups
    )

    print(f"logits shape: {all_logits.shape}")
    print(f"latent_z shape: {all_latent.shape}")
    print(f"train_known: {len(train_logits)}")
    print(f"test_known: {len(test_known_logits)}")
    print(f"test_unknown: {len(test_unknown_logits)}")

    reduce_and_draw(all_logits, all_groups, "logits")
    reduce_and_draw(all_latent, all_groups, "latent_z")
    reduce_and_draw_by_class(train_logits, train_labels, "logits")
    reduce_and_draw_by_class(train_latent, train_labels, "latent_z")

    print(f"✅ DHR_Net logits / latent_z 对比可视化已保存至: {SAVE_DIR}")


if __name__ == "__main__":
    main()
