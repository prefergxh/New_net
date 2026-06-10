import torch
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from model.DHR_Net import DHR_Net
from dataset.dataset_tools import Load_Data_OSR
from components.metric import AccuracyMetric
from components.utilsall import save_checkpoint
from components.utilsall import load_checkpoint
from components.drawing import draw_academic_curves
from components.init_weight import init_weights
from datetime import datetime


# 超参数配置
MODEL_NAME = "DHR_Net"
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TRAIN_BATCH_SIZE = 32
NUM_EPOCHS = 150
NUM_WORKERS = 4
RECON_LOSS_WEIGHT = 0.7
root_path = os.path.abspath('.')
dataset_name = 'ManyTx'
dataset_path = './dataset/'


def make_dir(path):
    if os.path.exists(path) == False:
        os.makedirs(path)


def prepare_signal(data):
    """
    DHR_Net 使用 [B, 2, 256]。
    如果数据集仍返回旧模型使用的 [B, 256, 2]，这里转置为新格式。
    """
    if data.dim() == 3 and data.size(1) == 256 and data.size(2) == 2:
        data = data.permute(0, 2, 1).contiguous()
    return data


def main():
    def train_fn(loader, model, optimizer_normal, loss_CE, loss_MSE, scaler, epoch, device=DEVICE):
        model.train()
        loop = tqdm(loader, desc=f"Train Epoch {epoch+1}", mininterval=0.5)
        acc_metric_train.reset()
        train_losses = []
        train_ce_losses = []
        train_mse_losses = []

        for batch_idx, (data, targets) in enumerate(loop):
            data = prepare_signal(data).to(device)
            targets = targets.to(device)

            with torch.cuda.amp.autocast():
                recon, logits, _ = model(data)
                loss_ce = loss_CE(logits.float(), targets)
                loss_mse = loss_MSE(recon.float(), data.float())
                loss = loss_ce + RECON_LOSS_WEIGHT * loss_mse

            acc_metric_train.update(logits, targets)
            acc = acc_metric_train.compute()
            train_losses.append(loss.item())
            train_ce_losses.append(loss_ce.item())
            train_mse_losses.append(loss_mse.item())

            optimizer_normal.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer_normal)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer_normal)
            scaler.update()

            loop.set_postfix(
                loss=loss.item(),
                ce=loss_ce.item(),
                mse=loss_mse.item(),
                acc=acc
            )

        return (
            acc_metric_train.compute(),
            np.mean(train_losses),
            np.mean(train_ce_losses),
            np.mean(train_mse_losses)
        )

    def val_acc_fn(loader, model, epoch, device=DEVICE):
        model.eval()
        loop = tqdm(loader, desc=f"Val Epoch {epoch+1}", mininterval=0.5)
        acc_metric_val.reset()

        with torch.no_grad():
            for batch_idx, (data, targets) in enumerate(loop):
                data = prepare_signal(data).to(device)
                targets = targets.to(device)
                _, logits, _ = model(data)
                acc_metric_val.update(logits, targets)
                acc = acc_metric_val.compute()
                loop.set_postfix(acc=acc)

        return acc_metric_val.compute()

    label_known = 9
    label_unknown = 3
    train_loader, valid_loader, test_loader = Load_Data_OSR(
        dataset_name,
        dataset_path,
        batch_size=TRAIN_BATCH_SIZE,
        num_known=label_known,
        num_unknown=label_unknown
    )

    lr_normal = 0.001
    model = DHR_Net(in_channels=2, num_classes=label_known).to(DEVICE)
    model.apply(init_weights)
    loss_CE = nn.CrossEntropyLoss()
    loss_MSE = nn.MSELoss()
    optimizer_normal = optim.Adam(model.parameters(), lr_normal)

    acc_metric_train = AccuracyMetric()
    acc_metric_val = AccuracyMetric()
    scaler = torch.cuda.amp.GradScaler()

    best_acc_epoch = 0
    best_acc = 0
    num_epoch = []
    num_train_loss = []
    num_train_ce_loss = []
    num_train_mse_loss = []
    num_val_acc = []
    num_train_acc = []

    checkpoint_file = "my_checkpoint_DHR_Net_train.pth.tar"
    start_epoch, best_Acc = load_checkpoint(
        checkpoint_path=checkpoint_file,
        model=model,
        optimizer_model=optimizer_normal,
        device=DEVICE
    )

    make_dir('./work_dirs')
    save_model_file_path = os.path.join(root_path, 'work_dirs', MODEL_NAME)
    make_dir(save_model_file_path)
    save_file_name = os.path.join(save_model_file_path, MODEL_NAME + '.txt')
    save_best_acc_file_name = os.path.join(save_model_file_path, 'best_acc_checkpoint_' + MODEL_NAME + '.pth.tar')
    save_file = open(save_file_name, 'a')
    save_file.write(
        '\n---------------------------------------start--------------------------------------------------\n'
    )
    save_file.write(datetime.now().strftime("%Y-%m-%d,%H:%M:%S\n"))

    for epoch in range(start_epoch, NUM_EPOCHS):
        train_acc, train_loss, train_ce_loss, train_mse_loss = train_fn(
            train_loader,
            model,
            optimizer_normal,
            loss_CE,
            loss_MSE,
            scaler,
            epoch
        )

        val_acc = val_acc_fn(valid_loader, model, epoch, device=DEVICE)

        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_model_state_dict': optimizer_normal.state_dict(),
            'best_Acc': best_acc,
            'current_metrics': {
                'train_loss': train_loss,
                'train_ce_loss': train_ce_loss,
                'train_mse_loss': train_mse_loss,
                'train_acc': train_acc
            }
        }
        save_checkpoint(checkpoint, filename=checkpoint_file)

        num_epoch.append(epoch + 1)
        num_train_loss.append(train_loss)
        num_train_ce_loss.append(train_ce_loss)
        num_train_mse_loss.append(train_mse_loss)
        num_val_acc.append(val_acc)
        num_train_acc.append(train_acc)

        if best_acc < val_acc:
            best_acc = val_acc
            best_acc_epoch = epoch
            if epoch + 1 > 40:
                save_dir = os.path.dirname(save_best_acc_file_name)
                os.makedirs(save_dir, exist_ok=True)
                torch.save(checkpoint, save_best_acc_file_name)

        print(f"当前epoch:{epoch + 1}  train_acc:{round(train_acc, 4)}"
              f" train_loss:{round(train_loss, 4)}"
              f" ce:{round(train_ce_loss, 4)}"
              f" mse:{round(train_mse_loss, 4)}"
              f" val_acc:{round(val_acc, 4)}\n"
              f"best_epoch:{best_acc_epoch + 1}  best_acc:{round(best_acc, 4)}\n")

        save_file.write(
            f"当前epoch:{epoch + 1}  train_acc:{round(train_acc, 4)} "
            f"train_loss:{round(train_loss, 4)} "
            f"ce:{round(train_ce_loss, 4)} "
            f"mse:{round(train_mse_loss, 4)}\n"
        )
        save_file.write(
            f"epoch is:{epoch + 1}  val_acc:{round(val_acc, 4)}\n"
        )
        save_file.flush()

    drawing_acc = {
        "train_acc": num_train_acc,
        "val_acc": num_val_acc
    }

    drawing_loss = {
        "train_loss": num_train_loss,
        "train_ce_loss": num_train_ce_loss,
        "train_mse_loss": num_train_mse_loss
    }
    draw_academic_curves(num_epoch, drawing_acc, save_path="work_dirs/DHR_Net_fig_acc.png")
    draw_academic_curves(num_epoch, drawing_loss, save_path="work_dirs/DHR_Net_fig_loss.png", label="Loss")

    save_file.write(datetime.now().strftime("%Y-%m-%d, %H:%M:%S\n"))
    save_file.write('\n---------------------------------------end--------------------------------------------------\n')
    save_file.close()


if __name__ == "__main__":
    main()
