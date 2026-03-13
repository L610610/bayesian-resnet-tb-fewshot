"""
train_resnet.py - ResNet18最终修复版（解决shape属性+混淆矩阵参数错误）
适配场景：小样本X光结核检测，考研复试项目
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from torchvision.models import ResNet18_Weights
import time
import os
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ===================== 全局配置 =====================
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文显示
plt.rcParams['axes.unicode_minus'] = False
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
RESNET_FREEZE_FEATURES = True
PATIENCE = 5
MODEL_PATHS = {'ResNet18_Best': './models/resnet18_tb_best.pth'}
EVAL_RESULTS_DIR = './eval_results'

# ===================== 核心工具函数 =====================
def calculate_medical_metrics(y_true, y_pred):
    """医疗指标计算（鲁棒性优化）"""
    if len(y_true) == 0 or len(y_pred) == 0:
        return {'Accuracy':0.0, 'Recall':0.0, '漏诊率':1.0, 'Specificity':0.0, '误诊率':1.0, 'F1 Score':0.0}

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    tn = sum((y_true==0) & (y_pred==0))
    fp = sum((y_true==0) & (y_pred==1))
    fn = sum((y_true==1) & (y_pred==0))
    tp = sum((y_true==1) & (y_pred==1))

    # 防除零
    total = tp + tn + fp + fn
    accuracy = (tp + tn)/total if total>0 else 0.0
    recall = tp/(tp+fn) if (tp+fn)>0 else 0.0
    specificity = tn/(tn+fp) if (tn+fp)>0 else 0.0
    f1 = 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn)>0 else 0.0

    return {
        'Accuracy': accuracy, 'Recall': recall, '漏诊率': 1-recall,
        'Specificity': specificity, '误诊率': 1-specificity, 'F1 Score': f1
    }

def save_results_to_csv(metrics, model_name):
    """保存指标到CSV"""
    os.makedirs(EVAL_RESULTS_DIR, exist_ok=True)
    df = pd.DataFrame([metrics])
    df.to_csv(f'{EVAL_RESULTS_DIR}/{model_name}_metrics.csv', index=False, encoding='utf-8-sig')

def plot_confusion_matrix(y_true, y_pred, model_name):
    """绘制混淆矩阵（修复参数错误）"""
    os.makedirs(EVAL_RESULTS_DIR, exist_ok=True)
    # 边界检查：避免空列表
    if len(y_true) == 0 or len(y_pred) == 0:
        print("⚠️ 混淆矩阵绘图失败：真实标签/预测标签为空")
        return

    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    # 绘图
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['正常(X0)', '结核(X1)'],
                yticklabels=['正常(X0)', '结核(X1)'])
    plt.title(f'{model_name} 混淆矩阵')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.tight_layout()
    plt.savefig(f'{EVAL_RESULTS_DIR}/{model_name}_cm.png', dpi=300)
    plt.close()
    print(f"✅ 混淆矩阵已保存：{EVAL_RESULTS_DIR}/{model_name}_cm.png")

def plot_roc_curve(y_true, y_probs, model_name):
    """绘制ROC曲线（鲁棒性优化）"""
    os.makedirs(EVAL_RESULTS_DIR, exist_ok=True)
    # 边界检查
    if len(y_true) == 0 or len(y_probs) == 0:
        print("⚠️ ROC曲线绘图失败：真实标签/概率值为空")
        return

    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    auc = roc_auc_score(y_true, y_probs)

    plt.figure(figsize=(6,4))
    plt.plot(fpr, tpr, color='red', label=f'AUC = {auc:.3f}')
    plt.plot([0,1], [0,1], 'k--', alpha=0.5)
    plt.xlabel('假阳性率（误诊率）')
    plt.ylabel('真阳性率（召回率）')
    plt.title(f'{model_name} ROC曲线')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{EVAL_RESULTS_DIR}/{model_name}_roc.png', dpi=300)
    plt.close()
    print(f"✅ ROC曲线已保存：{EVAL_RESULTS_DIR}/{model_name}_roc.png")

# ===================== 早停机制 =====================
class EarlyStopping:
    def __init__(self, patience=PATIENCE, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

# ===================== 模型定义 =====================
def get_resnet18(num_classes=2):
    """加载ResNet18（适配新版本API）"""
    model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    # 冻结特征层
    if RESNET_FREEZE_FEATURES:
        for param in model.parameters():
            param.requires_grad = False
    # 修改分类头
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model.to(DEVICE)

# ===================== 训练/验证函数 =====================
def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for inputs, labels in tqdm(loader, desc='训练'):
        try:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE, dtype=torch.long)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        except Exception as e:
            print(f"⚠️ 训练批次失败：{e}")
            continue

    avg_loss = total_loss / len(loader.dataset) if len(loader.dataset) > 0 else 0.0
    metrics = calculate_medical_metrics(all_labels, all_preds)
    return avg_loss, metrics

def validate_epoch(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for inputs, labels in loader:
            try:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE, dtype=torch.long)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                total_loss += loss.item() * inputs.size(0)
                preds = torch.argmax(outputs, dim=1)
                probs = torch.softmax(outputs, dim=1)[:, 1]  # 结核类概率

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
            except Exception as e:
                print(f"⚠️ 验证批次失败：{e}")
                continue

    avg_loss = total_loss / len(loader.dataset) if len(loader.dataset) > 0 else 0.0
    metrics = calculate_medical_metrics(all_labels, all_preds)
    if len(all_labels) > 0 and len(all_probs) > 0:
        metrics['AUC'] = roc_auc_score(all_labels, all_probs)
    else:
        metrics['AUC'] = 0.0

    return avg_loss, metrics, all_labels, all_preds, all_probs  # 新增返回all_preds

# ===================== 主训练流程 =====================
def train_model():
    # 固定随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # 1. 加载数据
    print("📥 加载数据（适配中文路径）...")
    from utils.data_utils import create_data_loaders
    try:
        train_loader, val_loader, test_loader, _, _, _ = create_data_loaders(batch_size=BATCH_SIZE)
    except Exception as e:
        print(f"❌ 数据加载失败：{e}")
        return

    # 2. 初始化模型/损失/优化器
    model = get_resnet18()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam([
        {'params': model.fc.parameters(), 'lr': LEARNING_RATE},
        {'params': model.layer4.parameters(), 'lr': LEARNING_RATE/10}
    ], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3)
    early_stopping = EarlyStopping()

    # 3. 训练循环
    best_val_acc = 0.0
    start_time = time.time()
    print(f"\n🚀 开始训练ResNet18（共{NUM_EPOCHS}轮）...")

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        # 训练
        train_loss, train_metrics = train_epoch(model, train_loader, criterion, optimizer)
        # 验证
        val_loss, val_metrics, _, _, _ = validate_epoch(model, val_loader, criterion)

        # 打印指标
        print(f"训练损失: {train_loss:.4f} | 验证损失: {val_loss:.4f}")
        print(f"训练准确率: {train_metrics['Accuracy']:.4f} | 验证准确率: {val_metrics['Accuracy']:.4f}")
        print(f"训练漏诊率: {train_metrics['漏诊率']:.4f} | 验证漏诊率: {val_metrics['漏诊率']:.4f}")

        # 学习率调度+早停
        scheduler.step(val_loss)
        if early_stopping(val_loss):
            print("🔴 早停触发！停止训练")
            break

        # 保存最佳模型
        val_acc = val_metrics['Accuracy']
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(os.path.dirname(MODEL_PATHS['ResNet18_Best']), exist_ok=True)
            torch.save(model.state_dict(), MODEL_PATHS['ResNet18_Best'])
            print(f"🟢 最佳模型保存（准确率: {best_val_acc:.4f}）")

    # 4. 测试集评估（核心修复：修正混淆矩阵参数）
    print("\n📊 测试集评估...")
    model.load_state_dict(torch.load(MODEL_PATHS['ResNet18_Best'], map_location=DEVICE))
    test_loss, test_metrics, test_labels, test_preds, test_probs = validate_epoch(model, test_loader, criterion)

    # 打印测试指标
    print("\n=== ResNet18 测试集医疗指标 ===")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")

    # 5. 保存结果（核心修复：传递正确的预测标签）
    save_results_to_csv(test_metrics, 'ResNet18')
    # 混淆矩阵：传入test_labels（真实标签）和test_preds（预测标签）
    plot_confusion_matrix(test_labels, test_preds, 'ResNet18')
    # ROC曲线：传入test_labels和test_probs（概率值）
    plot_roc_curve(test_labels, test_probs, 'ResNet18')

    # 6. 训练总结
    time_elapsed = time.time() - start_time
    print(f"\n🎉 训练完成！耗时: {time_elapsed//60:.0f}m {time_elapsed%60:.0f}s")
    print(f"📌 最佳验证准确率: {best_val_acc:.4f} | 测试漏诊率: {test_metrics['漏诊率']:.4f}")
    print(f"📌 模型保存路径: {MODEL_PATHS['ResNet18_Best']}")
    print(f"📌 评估结果保存路径: {EVAL_RESULTS_DIR}")

if __name__ == "__main__":
    # 确保数据工具类可用
    if not os.path.exists('./utils/data_utils.py'):
        print("❌ 缺少utils/data_utils.py文件！请确保该文件存在")
    else:
        train_model()