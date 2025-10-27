import copy
import math
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import random
from torch.nn import LayerNorm, LSTM, Linear, Dropout, ReLU, MultiheadAttention
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.utils import dropout_edge
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, confusion_matrix, precision_recall_fscore_support
from torch.optim.lr_scheduler import CosineAnnealingLR
import os

# -------------------- CUDA 同步报错 --------------------
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"

# --------------------------- 配置 ---------------------------
batch_size = 512
pseudo_label_initial_threshold = 0.9
pseudo_label_min_threshold = 0.85
pseudo_label_loss_weight = 0.4
consistency_loss_weight = 0.4
dropout_rate_gcn = 0.3
noise_std = 0.3
learning_rate = 0.005
weight_decay = 1e-4
clip_grad_norm_value = 1.0
num_rounds = 10
num_attention_heads = 4  # 新增：注意力头数

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class_weight = torch.tensor([3.0, 1.5])


# --------------------------- 辅助函数 ---------------------------
def time_sequence_graph(num_nodes):
    edge_index = []
    for i in range(num_nodes - 1):
        edge_index.append([i, i + 1])
        edge_index.append([i + 1, i])
    return torch.tensor(edge_index, dtype=torch.long).t().contiguous()


def weighted_ce_loss(logits, labels):
    return F.cross_entropy(logits, labels, weight=class_weight.to(device))


def consistency_loss(f1, f2):
    return F.mse_loss(f1, f2)


def semi_split(dataset, labeled_ratio=0.20):
    labels = [data.y.item() for data in dataset]
    labeled_idx, unlabeled_idx = train_test_split(
        range(len(dataset)),
        train_size=labeled_ratio,
        stratify=labels,
        random_state=42
    )
    labeled_set = [dataset[i] for i in labeled_idx]
    unlabeled_set = [copy.deepcopy(dataset[i]) for i in unlabeled_idx]
    for data in unlabeled_set:
        data.y = torch.tensor(-1, dtype=torch.long)
    return labeled_set + unlabeled_set, labeled_idx


# --------------------------- 数据处理 ---------------------------
file_path = 'your data'  #你的数据地址
sheet = pd.read_excel(file_path)
data_rows = sheet.values

graph_list = []
for row in data_rows:
    features = row[:-1].reshape(-1, 19)  # 每个节点19维特征
    x = torch.tensor(features, dtype=torch.float)
    y = torch.tensor(int(row[-1]), dtype=torch.long)  # 标签从0开始
    edge_index = time_sequence_graph(x.shape[0])
    graph_list.append(Data(x=x, edge_index=edge_index, y=y))

# --------------------------- 数据划分（80%训练 + 20%测试） ---------------------------
all_labels = [g.y.item() for g in graph_list]

# 1️⃣ 直接划分为 80% 训练集 + 20% 测试集
train_dataset_raw, test_dataset = train_test_split(
    graph_list,
    test_size=0.2,
    stratify=all_labels,
    random_state=42
)

# 2️⃣ 半监督划分（示例中将训练集再做半监督切分）
train_dataset, labeled_idx = semi_split(train_dataset_raw, labeled_ratio=0.20)

# 3️⃣ DataLoader
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

# 打印验证划分结果
print(f"总样本数: {len(graph_list)}")
print(
    f"训练集: {len(train_dataset_raw)} (有标签: {len(labeled_idx)}, 无标签: {len(train_dataset_raw) - len(labeled_idx)})")
print(f"测试集: {len(test_dataset)}")


# --------------------------- 模型（已集成多头注意力机制） ---------------------------
class SemiGCNLSTM(torch.nn.Module):
    def __init__(self, node_feat_dim=19, lstm_hidden=32, gcn_hidden1=64, gcn_hidden2=64,
                 fc_hidden=128, num_classes=2, num_heads=num_attention_heads,
                 noise_std=noise_std, dropout_gcn=dropout_rate_gcn):
        super().__init__()
        self.noise_std = noise_std
        self.lstm = LSTM(input_size=node_feat_dim, hidden_size=lstm_hidden, batch_first=True, bidirectional=True)
        self.conv1 = GCNConv(node_feat_dim, gcn_hidden1)
        self.conv2 = GCNConv(gcn_hidden1, gcn_hidden2)

        # 新增：多头注意力机制
        self.multihead_attn = MultiheadAttention(
            embed_dim=gcn_hidden2,
            num_heads=num_heads,
            dropout=dropout_gcn,
            batch_first=True
        )
        self.attn_layer_norm = LayerNorm(gcn_hidden2)
        self.attn_dropout = Dropout(dropout_gcn)

        self.ln1 = LayerNorm(gcn_hidden1)
        self.ln2 = LayerNorm(gcn_hidden2)
        self.dropout_gcn = dropout_gcn
        total_feat = gcn_hidden2 + 2 * lstm_hidden
        self.fc = torch.nn.Sequential(
            LayerNorm(total_feat),
            Linear(total_feat, fc_hidden),
            ReLU(),
            Dropout(0.4),
            Linear(fc_hidden, num_classes)
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # 数据增强：添加噪声
        if self.training and self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std

        num_graphs = batch.max().item() + 1
        x_lstm_in = x.view(num_graphs, -1, x.size(1))
        lstm_out, _ = self.lstm(x_lstm_in)
        lstm_out = lstm_out.contiguous().view(-1, lstm_out.size(2))

        # GCN处理
        edge_index_dropped, _ = dropout_edge(edge_index, p=self.dropout_gcn, training=self.training)
        x_gcn = F.leaky_relu(self.ln1(self.conv1(x, edge_index_dropped)))
        x_gcn = F.dropout(x_gcn, p=self.dropout_gcn, training=self.training)
        x_gcn = F.leaky_relu(self.ln2(self.conv2(x_gcn, edge_index_dropped)))

        # 新增：多头注意力机制应用
        # 重塑数据以适应多头注意力输入格式 [batch_size, seq_len, features]
        num_nodes_per_graph = x_gcn.size(0) // num_graphs
        x_gcn_reshaped = x_gcn.view(num_graphs, num_nodes_per_graph, -1)

        # 应用多头注意力（自注意力机制）
        x_attn, attn_weights = self.multihead_attn(
            x_gcn_reshaped, x_gcn_reshaped, x_gcn_reshaped
        )
        x_attn = self.attn_dropout(x_attn)

        # 残差连接 + 层归一化
        x_gcn_attn = self.attn_layer_norm(x_gcn_reshaped + x_attn)
        x_gcn = x_gcn_attn.contiguous().view(-1, x_gcn_attn.size(-1))

        # 特征融合
        x_cat = torch.cat([x_gcn, lstm_out], dim=1)
        x_pooled = global_mean_pool(x_cat, batch)
        logits = self.fc(x_pooled)
        return logits, x_cat, attn_weights  # 返回注意力权重用于分析


# --------------------------- 训练与测试 ---------------------------
def train(epoch):
    model.train()
    total_loss = 0
    temperature = 2.0 * math.exp(-0.03 * epoch)
    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        logits1, feat1, _ = model(data)  # 修改：接收注意力权重
        logits2, feat2, _ = model(data)  # 修改：接收注意力权重
        valid_mask = data.y != -1
        idx_valid = valid_mask.nonzero(as_tuple=True)
        idx_unlabeled = (~valid_mask).nonzero(as_tuple=True)
        loss_supervised = weighted_ce_loss(logits1[idx_valid], data.y[idx_valid]) if valid_mask.sum() > 0 else 0
        loss_pseudo, loss_consist = 0, 0
        if idx_unlabeled[0].numel() > 0:
            unlabeled_logits = logits1[idx_unlabeled]
            probs = F.softmax(unlabeled_logits / temperature, dim=1)
            confidence, pseudo_labels = probs.max(dim=1)
            threshold = max(pseudo_label_initial_threshold - 0.1 * (epoch / 50), pseudo_label_min_threshold)
            mask = confidence > threshold
            if mask.sum() > 0:
                mask_idx = mask.nonzero(as_tuple=True)
                loss_pseudo = F.cross_entropy(unlabeled_logits[mask_idx], pseudo_labels[mask_idx])
            loss_consist = consistency_loss(feat1, feat2)
        loss = loss_supervised + (pseudo_label_loss_weight * loss_pseudo + consistency_loss_weight * loss_consist)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm_value)
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(train_loader.dataset)


def test(loader):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    correct = 0
    total = 0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            logits, _, _ = model(data)  # 修改：接收注意力权重
            probs = F.softmax(logits, dim=1)
            _, pred = logits.max(dim=1)
            mask = data.y != -1
            if mask.sum() == 0:
                continue
            idx_mask = mask.nonzero(as_tuple=True)
            pred = pred[idx_mask]
            labels = data.y[idx_mask]
            all_preds.append(pred.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs[idx_mask][:, 1].cpu().numpy())  # 正类概率
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    if total == 0:
        return 0.0, np.array([], dtype=int), np.array([], dtype=int), np.array([])
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)
    acc = correct / total
    return acc, all_labels, all_preds, all_probs


# --------------------------- 历史记录 ---------------------------
train_acc_history = pd.DataFrame()
test_acc_history = pd.DataFrame()
roc_tpr_history = {}
roc_auc_summary = {}
confusion_matrices = {}

# 新增：注意力权重记录
attention_weights_history = {}

# 新增：summary 收集表
summary_rows = []

# --------------------------- 训练循环 ---------------------------
for round_idx in range(1, num_rounds + 1):
    print(f'\n========== Round {round_idx} / {num_rounds} ==========')
    model = SemiGCNLSTM().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=200, eta_min=1e-5)

    train_acc_list = []
    test_acc_list = []
    round_attention_weights = []

    for epoch in range(1, 101):
        loss = train(epoch)
        scheduler.step()
        train_acc, _, _, _ = test(train_loader)
        test_acc, test_labels, test_preds, test_probs = test(test_loader)

        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)
        print(f'Epoch {epoch:03d} | Loss: {loss:.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}')

    train_acc_history[f'Round_{round_idx}'] = train_acc_list
    test_acc_history[f'Round_{round_idx}'] = test_acc_list

    # 计算 ROC / AUC
    if len(test_labels) > 0:
        try:
            fpr, tpr, _ = roc_curve(test_labels, test_probs)
            roc_auc = auc(fpr, tpr)
        except ValueError:
            # 有时候只有单一类时 roc_curve 会报错
            fpr, tpr = np.array([0, 1]), np.array([0, 1])
            roc_auc = 0.0
    else:
        fpr, tpr, roc_auc = np.array([0, 1]), np.array([0, 1]), 0.0
    roc_tpr_history[f'Round_{round_idx}'] = pd.DataFrame({'FPR': fpr, 'TPR': tpr})
    roc_auc_summary[f'Round_{round_idx}'] = roc_auc

    # 混淆矩阵
    if len(test_labels) > 0:
        cm = confusion_matrix(test_labels, test_preds, labels=[0, 1])
    else:
        cm = np.zeros((2, 2), dtype=int)
    confusion_matrices[f'Round_{round_idx}'] = pd.DataFrame(
        cm,
        index=[f'True_{i}' for i in range(cm.shape[0])],
        columns=[f'Pred_{i}' for i in range(cm.shape[1])]
    )

    # 新增：计算 Precision/Recall/F1（每类）
    if len(test_labels) > 0:
        precision, recall, f1, _ = precision_recall_fscore_support(
            test_labels, test_preds, labels=[0, 1], zero_division=0
        )
        # precision[0] 对应 class0， precision[1] 对应 class1
    else:
        precision = np.array([0.0, 0.0])
        recall = np.array([0.0, 0.0])
        f1 = np.array([0.0, 0.0])

    # 从混淆矩阵提取 TN, FP, FN, TP (按 labels=[0,1] 排列)
    TN = int(cm[0, 0])
    FP = int(cm[0, 1])
    FN = int(cm[1, 0])
    TP = int(cm[1, 1])

    # Specificity 与 Sensitivity（常规定义）
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0.0

    # 将本轮结果加入 summary_rows
    summary_rows.append({
        'Round': round_idx,
        'Test Accuracy': test_acc,
        'Precision Class 0': precision[0],
        'Recall Class 0': recall[0],
        'F1 Class 0': f1[0],
        'Precision Class 1': precision[1],
        'Recall Class 1': recall[1],
        'F1 Class 1': f1[1],
        'AUC': roc_auc,
        'TN': TN,
        'FP': FP,
        'FN': FN,
        'TP': TP,
        'Specificity': specificity,
        'Sensitivity': sensitivity
    })

# --------------------------- 保存结果 ---------------------------
summary_df = pd.DataFrame(summary_rows)

with pd.ExcelWriter('20%.xlsx') as writer:
    train_acc_history.to_excel(writer, sheet_name='Train', index=False)
    test_acc_history.to_excel(writer, sheet_name='Test', index=False)

    roc_df_list = []
    for round_key, df in roc_tpr_history.items():
        df_copy = df.copy()
        df_copy['Round'] = round_key
        roc_df_list.append(df_copy)
    roc_full_df = pd.concat(roc_df_list, ignore_index=True)
    roc_full_df.to_excel(writer, sheet_name='ROC_TPR_FPR', index=False)

    auc_df = pd.DataFrame.from_dict(roc_auc_summary, orient='index', columns=['AUC'])
    auc_df.reset_index(inplace=True)
    auc_df.rename(columns={'index': 'Round'}, inplace=True)
    auc_df.to_excel(writer, sheet_name='ROC_AUC_summary', index=False)

    for round_key, df in confusion_matrices.items():
        df.to_excel(writer, sheet_name=f'Confusion_{round_key}', index=True)

    # 保存 summary（新增）
    summary_df.to_excel(writer, sheet_name='Summary', index=False)

print("✅ 训练历史、ROC、混淆矩阵与 Summary 已保存：20%.xlsx")