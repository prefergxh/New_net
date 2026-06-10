import os
import torch
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from model.New_Net import New_Net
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
CHECKPOINT_FILE = "my_checkpoint_New_Net_center_train.pth.tar"
SAVE_DIR = "work_dirs/center_latent_diagnostics"
TSNE_PERPLEXITY = 30
TSNE_RANDOM_STATE = 0


def make_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def prepare_signal(data):
    """
    New_Net 使用 [B, 2, 256]。
    如果数据集返回 [B, 256, 2]，这里转置为新格式。
    """
    if data.dim() == 3 and data.size(1) == 256 and data.size(2) == 2:
        data = data.permute(0, 2, 1).contiguous()
    return data


def extract_latent(model, loader, split_name, max_batches=None):
    latent_values = []
    label_values = []
    group_values = []

    loop = tqdm(loader, desc=f"Extract {split_name} latent_z")
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(loop):
            if max_batches is not None and batch_idx >= max_batches:
                break

            data = prepare_signal(data).to(DEVICE)
            _, _, combined_latent = model(data)
            latent_z = combined_latent[:, num_known_classes:]

            latent_values.append(latent_z.detach().cpu().numpy())
            label_values.append(targets.detach().cpu().numpy())
            group_values.extend([split_name] * targets.size(0))

    if len(latent_values) == 0:
        return np.empty((0, 24)), np.empty((0,), dtype=np.int64), np.empty((0,), dtype=object)

    return (
        np.concatenate(latent_values, axis=0),
        np.concatenate(label_values, axis=0),
        np.asarray(group_values, dtype=object)
    )


def split_test_known_unknown(test_latent, test_labels, test_groups):
    known_mask = test_labels < num_known_classes
    unknown_mask = test_labels >= num_known_classes

    test_known_groups = np.full(np.sum(known_mask), "test_known", dtype=object)
    test_unknown_groups = np.full(np.sum(unknown_mask), "test_unknown", dtype=object)

    return (
        test_latent[known_mask],
        test_labels[known_mask],
        test_known_groups,
        test_latent[unknown_mask],
        test_labels[unknown_mask],
        test_unknown_groups
    )


def draw_embedding(points, groups, labels, title, save_path):
    colors = {
        "train_known": "#d62728",
        "test_known": "#1f77b4",
        "test_unknown": "#2ca02c",
    }
    markers = {
        "train_known": "o",
        "test_known": "^",
        "test_unknown": "x",
    }

    plt.figure(figsize=(7, 6), dpi=300)
    for group_name in ["train_known", "test_known", "test_unknown"]:
        mask = groups == group_name
        if not np.any(mask):
            continue
        plt.scatter(
            points[mask, 0],
            points[mask, 1],
            c=colors[group_name],
            marker=markers[group_name],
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


def main():
    make_dir(SAVE_DIR)

    train_loader, valid_loader, test_loader = Load_Data_OSR(
        dataset_name,
        dataset_path,
        batch_size=batch_size,
        num_known=label_known,
        num_unknown=label_unknown
    )

    model = New_Net(in_channels=2, num_classes=num_known_classes).to(DEVICE)
    load_model(CHECKPOINT_FILE, model, device=DEVICE)
    model.eval()

    train_latent, train_labels, train_groups = extract_latent(
        model,
        train_loader,
        "train_known",
        max_batches=MAX_BATCHES_PER_SPLIT
    )
    test_latent, test_labels, test_groups = extract_latent(
        model,
        test_loader,
        "test",
        max_batches=MAX_BATCHES_PER_SPLIT
    )

    (
        test_known_latent,
        test_known_labels,
        test_known_groups,
        test_unknown_latent,
        test_unknown_labels,
        test_unknown_groups
    ) = split_test_known_unknown(test_latent, test_labels, test_groups)

    all_latent = np.concatenate([train_latent, test_known_latent, test_unknown_latent], axis=0)
    all_labels = np.concatenate([train_labels, test_known_labels, test_unknown_labels], axis=0)
    all_groups = np.concatenate([train_groups, test_known_groups, test_unknown_groups], axis=0)

    np.savez(
        os.path.join(SAVE_DIR, "latent_features.npz"),
        latent_z=all_latent,
        labels=all_labels,
        groups=all_groups
    )

    print(f"latent_z shape: {all_latent.shape}")
    print(f"train_known: {len(train_latent)}")
    print(f"test_known: {len(test_known_latent)}")
    print(f"test_unknown: {len(test_unknown_latent)}")

    pca = PCA(n_components=2, random_state=TSNE_RANDOM_STATE)
    pca_points = pca.fit_transform(all_latent)
    draw_embedding(
        pca_points,
        all_groups,
        all_labels,
        "latent_z PCA",
        os.path.join(SAVE_DIR, "latent_pca.png")
    )

    perplexity = min(TSNE_PERPLEXITY, max(5, (len(all_latent) - 1) // 3))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=TSNE_RANDOM_STATE
    )
    tsne_points = tsne.fit_transform(all_latent)
    draw_embedding(
        tsne_points,
        all_groups,
        all_labels,
        "latent_z t-SNE",
        os.path.join(SAVE_DIR, "latent_tsne.png")
    )

    print(f"✅ latent_z 特征和可视化已保存至: {SAVE_DIR}")


if __name__ == "__main__":
    main()
