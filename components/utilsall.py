import torch
import os
import numpy as np

def save_checkpoint(state,filename="my_checkpoint.pth.tar"):
    print("=>Saving checkpoint")
    torch.save(state,filename)

def load_checkpoint(checkpoint_path, model, optimizer_model, device):
    """
    完美的无损恢复断点函数
    """
    print(f"=> 正在尝试加载断点文件: {checkpoint_path}")
    
    if not os.path.isfile(checkpoint_path):
        print(f"❌ 找不到断点文件: {checkpoint_path}，将从头开始全新训练！")
        # 如果没找到文件，返回初始 epoch 0 和初始最好成绩 0.0
        return 0, 0.0 
    
    # 1. 读取断点文件 (加入 map_location 防护，防止跨显卡/CPU加载报错)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 2. 恢复模型权重 (Encoder 和 Decoder)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    
    # 4. 恢复两个优化器的内部状态 (带着之前的惯性和动量继续冲锋)
    optimizer_model.load_state_dict(checkpoint['optimizer_model_state_dict'])
    
    # 5. 提取进度和指标
    start_epoch = checkpoint['epoch']
    
    # 兼容处理：如果你之前的断点里没存 best_Acc_OpenSet，就默认给 0.0
    best_acc = checkpoint.get('best_Acc', 0.0)
    
    print(f"✅ 断点加载成功！将从第 {start_epoch} 轮继续训练...")
    print(f"🌟 历史最高综合开集准确率: {best_acc * 100:.2f}%")
    
    return start_epoch, best_acc

def load_model(checkpoint_path, model,device):
    # 加载模型函数
    #1. 加载断点文件
    checkpoint = torch.load(checkpoint_path, map_location=device)
    #2. 模型恢复
    model.load_state_dict(checkpoint['model_state_dict'])


def get_entropy_threshold(entropy_values, percentile=99.73, save_path=None):
    """
    根据训练集熵值获取开集判别阈值。

    默认取训练集熵值的 99.73% 分位点，即大约覆盖正态分布中的 3-sigma 范围。

    Args:
        entropy_values: 熵值数组，或保存熵值的 .npy/.csv/.txt 文件路径。
        percentile: 分位点，默认 99.73。
        save_path: 可选，将阈值保存到指定 txt 文件。

    Returns:
        threshold: float 类型阈值。
    """
    if isinstance(entropy_values, str):
        if entropy_values.endswith(".npy"):
            entropy_values = np.load(entropy_values)
        else:
            entropy_values = np.loadtxt(entropy_values, delimiter=",", skiprows=1)

    entropy_values = np.asarray(entropy_values, dtype=np.float64).reshape(-1)
    entropy_values = entropy_values[np.isfinite(entropy_values)]

    if entropy_values.size == 0:
        raise ValueError("entropy_values 中没有有效熵值，无法计算阈值")

    threshold = float(np.percentile(entropy_values, percentile))

    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        with open(save_path, "w") as f:
            f.write(f"{threshold:.10f}\n")

    return threshold


def get_distance_threshold(distance_values, percentile=99.73, save_path=None):
    """
    根据训练集 DM 距离/相似度获取开集判别阈值。

    默认取训练集距离的 99.73% 分位点。

    Args:
        distance_values: 距离数组，或保存距离的 .npy/.csv/.txt 文件路径。
        percentile: 分位点，默认 99.73。
        save_path: 可选，将阈值保存到指定 txt 文件。

    Returns:
        threshold: float 类型阈值。
    """
    if isinstance(distance_values, str):
        if distance_values.endswith(".npy"):
            distance_values = np.load(distance_values)
        else:
            distance_values = np.loadtxt(distance_values, delimiter=",", skiprows=1)
            if distance_values.ndim > 1:
                distance_values = distance_values[:, 0]

    distance_values = np.asarray(distance_values, dtype=np.float64).reshape(-1)
    distance_values = distance_values[np.isfinite(distance_values)]

    if distance_values.size == 0:
        raise ValueError("distance_values 中没有有效距离值，无法计算阈值")

    threshold = float(np.percentile(distance_values, percentile))

    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        with open(save_path, "w") as f:
            f.write(f"{threshold:.10f}\n")

    return threshold
