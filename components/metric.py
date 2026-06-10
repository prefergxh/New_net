# 累加功能函数
import torch
import torch.nn as nn
import torch.nn.functional as F

def entropy_from_logits(logits, dim=1, reduction="none", eps=1e-8):
    """
    根据 logits 计算熵值:
        H(x) = -sum_i p_i log(p_i)

    Args:
        logits: 模型输出的 logits，通常形状为 [B, num_classes]。
        dim: 类别所在维度。
        reduction: "none" 返回每个样本的熵；"mean" 返回均值；"sum" 返回总和。
        eps: 防止 log(0) 的极小值。
    """
    probs = F.softmax(logits, dim=dim)
    entropy = -(probs * torch.log(probs.clamp_min(eps))).sum(dim=dim)

    if reduction == "none":
        return entropy
    if reduction == "mean":
        return entropy.mean()
    if reduction == "sum":
        return entropy.sum()
    raise ValueError("reduction 必须是 'none'、'mean' 或 'sum'")

# 命中率,输出一批中预测成功的数量
class AccuracyMetric:
    def __init__(self):
        self.reset()
    def reset(self):
        self.num_correct = 0
        self.num_examples = 0
    def update(self,outputs,targets):
        predicted_labels = outputs.argmax(dim=1)
        correct_count = (predicted_labels == targets).sum().item()
        self.num_correct += correct_count
        self.num_examples += targets.size(0)
    def compute(self):
        if self.num_examples == 0:
            return 0.0
        return self.num_correct / self.num_examples
    
class AccuracyMetric_Openset:
    def __init__(self,num_known=6,reject_label=-1):
        self.num_known = num_known
        self.reject_label = reject_label
        self.reset()
    def reset(self):
        self.success_reject = 0
        self.success_classification = 0
        self.num_is_known = 0
        self.num_rougue = 0
    def update(self,pred_class_idx,targets):
        # 1. 统一处理预测值：如果是 Tensor，拉到 CPU
        if isinstance(pred_class_idx, torch.Tensor):
            pred_class_idx = pred_class_idx.cpu()
            
        # 2. 统一处理真实值：如果是 Tensor，也拉到 CPU (注意这里去掉了 .clone())
        # .cpu() 本身就会返回一个不在当前计算图中的新张量副本，所以很安全
        if isinstance(targets, torch.Tensor):
            targets_copy = targets.cpu()
        else:
            targets_copy = targets.copy()

        # 下面的代码都不用动，现在它们都在 CPU 上，可以愉快地比较了！
        targets_copy[targets_copy >= self.num_known] = self.reject_label
        mask = (targets_copy == pred_class_idx)
        matched_tensor = pred_class_idx[mask]
        
        self.success_classification += (matched_tensor != -1).sum().item()
        self.success_reject += (matched_tensor == -1).sum().item()
        self.num_is_known += (targets_copy != -1).sum().item()
        self.num_rougue += (targets_copy == -1).sum().item()
    def compute(self):
        eps=1e-8
        if self.num_is_known == 0:
            return 0.0,0.0,0.0
        Acc_Known = self.success_classification / (self.num_is_known + eps)
        Acc_Rogue = self.success_reject / (self.num_rougue + eps)
        Acc_OpenSet = (self.success_classification+self.success_reject) / (self.num_is_known+self.num_rougue+eps)
        return Acc_Known,Acc_Rogue,Acc_OpenSet


def open_set_classification_metrics(preds, targets, num_known, unknown_label=-1, eps=1e-8):
    """
    计算开集测试指标: DR、ER、OA、AA、Kappa。

    Args:
        preds: 预测类别，[N]。未知类预测通常为 -1。
        targets: 真实标签，[N]。target >= num_known 视为未知类。
        num_known: 已知类别数量。
        unknown_label: 预测中的未知类标签，默认 -1。

    Returns:
        dict: 包含 DR、ER、OA、AA、Kappa 以及计数项。
    """
    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu()
    else:
        preds = torch.as_tensor(preds)

    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu()
    else:
        targets = torch.as_tensor(targets)

    preds = preds.long().view(-1)
    targets = targets.long().view(-1)

    unknown_index = num_known
    targets_norm = targets.clone()
    targets_norm[targets_norm >= num_known] = unknown_index

    preds_norm = preds.clone()
    preds_norm[(preds_norm == unknown_label) | (preds_norm >= num_known) | (preds_norm < 0)] = unknown_index

    total = targets_norm.numel()
    correct = (preds_norm == targets_norm).sum().item()

    true_unknown_mask = targets_norm == unknown_index
    true_known_mask = targets_norm < num_known
    pred_unknown_mask = preds_norm == unknown_index

    m_unknown = true_unknown_mask.sum().item()
    m_new = (true_unknown_mask & pred_unknown_mask).sum().item()
    m_old = (true_known_mask & pred_unknown_mask).sum().item()

    dr = m_new / (m_unknown + eps)
    er = m_old / (m_new + eps)
    oa = correct / (total + eps)

    class_accs = []
    for class_idx in range(num_known + 1):
        class_mask = targets_norm == class_idx
        n_i = class_mask.sum().item()
        if n_i == 0:
            continue
        m_i = ((preds_norm == class_idx) & class_mask).sum().item()
        class_accs.append(m_i / (n_i + eps))
    aa = sum(class_accs) / (len(class_accs) + eps) if len(class_accs) > 0 else 0.0

    num_classes_with_unknown = num_known + 1
    p_o = oa
    p_e_sum = 0.0
    for class_idx in range(num_classes_with_unknown):
        q_i = (preds_norm == class_idx).sum().item()
        n_i = (targets_norm == class_idx).sum().item()
        p_e_sum += q_i * n_i
    p_e = p_e_sum / ((total * total) + eps)
    kappa = (p_o - p_e) / (1.0 - p_e + eps)

    return {
        "DR": dr,
        "ER": er,
        "OA": oa,
        "AA": aa,
        "Kappa": kappa,
        "M_unknown": m_unknown,
        "M_new": m_new,
        "M_old": m_old,
        "total": total,
        "correct": correct
    }

    


if __name__ == "__main__":
    # outputs = torch.randn(4,2)
    # probs = F.softmax(outputs,dim=1)
    # print(probs)
    # targets = torch.randint(low=0,high=2,size=(4,))
    # print(targets)
    # acc = AccuracyMetric()
    # acc.reset()
    # acc.update(probs,targets)
    # print(type(acc.compute()))
    pred_arr = torch.tensor([0, 1, 3, 5, -1, -1, 0])
    true_arr = torch.tensor([0, 1, 2, -1, -1, -1, 0])
    openset_acc_metric = AccuracyMetric_Openset()
    openset_acc_metric.update(pred_arr,true_arr)
    Acc_Known,Acc_Rogue,Acc_OpenSet = openset_acc_metric.compute()
    print(Acc_Known,Acc_Rogue,Acc_OpenSet,sep=",")
