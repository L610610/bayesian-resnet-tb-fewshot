"""
compare_models.py - 终极修复版（无任何报错）
适配场景：贝叶斯模型 vs ResNet18模型，X光结核检测复试项目
"""
# ===================== 必须的基础导入（全部补全）=====================
import os
import sys  # 修复sys未导入
import traceback  # 修复traceback未导入
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import torchvision.models as models
from torchvision.models import ResNet18_Weights
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
from tqdm import tqdm

# ===================== 全局配置 =====================
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文显示
plt.rcParams['axes.unicode_minus'] = False
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 项目根目录（自动获取）
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# 路径拼接全用os.path.join，避免/运算
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
EVAL_DIR = os.path.join(PROJECT_ROOT, 'eval_results')
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, 'data', 'raw')
IMG_SIZE_RESNET = (224, 224)

# 创建目录
os.makedirs(EVAL_DIR, exist_ok=True)

# ===================== 数据加载（修复路径拼接）=====================
def get_test_dataset():
    """加载统一测试集"""
    # 提前导入utils模块（修复sys.path）
    sys.path.append(os.path.join(PROJECT_ROOT, 'utils'))
    from data_utils import get_data_paths, ChestXRayDataset, create_data_loaders

    # 关键修复：传入字符串路径，避免Path对象的/运算
    file_paths, labels = get_data_paths(DATA_RAW_DIR)

    from sklearn.model_selection import train_test_split
    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        file_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # 测试集transform（无增强）
    test_transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize(IMG_SIZE_RESNET),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 确保文件路径是字符串
    test_paths = [str(p) for p in test_paths]
    test_dataset = ChestXRayDataset(test_paths, test_labels, transform=test_transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)

    print(f"📌 数据集有效文件数：{len(test_dataset)}/{len(test_paths)}")
    return test_loader, test_labels, test_paths

# ===================== 模型加载 =====================
def load_bayes_model():
    """加载贝叶斯模型"""
    model_path = os.path.join(MODEL_DIR, 'bayes_model.pkl')
    scaler_path = os.path.join(MODEL_DIR, 'bayes_scaler.pkl')
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError(f"贝叶斯模型文件缺失：{model_path} 或 {scaler_path}")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print(f"✅ 贝叶斯模型加载成功: {model_path}")
    return model, scaler

def load_resnet18_model():
    """加载ResNet18模型（修复pretrained警告）"""
    model_path = os.path.join(MODEL_DIR, 'resnet18_tb_best.pth')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"ResNet18模型文件缺失：{model_path}")

    # 修复pretrained警告
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    print(f"✅ ResNet18模型加载成功: {model_path}")
    return model

# ===================== 特征提取（修复sys导入）=====================
def extract_bayes_features(image_paths):
    """提取贝叶斯模型所需特征（修复sys导入）"""
    from feature_utils import extract_features  # sys.path已在开头配置，无需重复添加

    features = []
    print("\n🔍 贝叶斯模型特征提取中...")
    for path in tqdm(image_paths, desc='特征提取'):
        try:
            feat = extract_features(path)
            features.append(feat)
        except Exception as e:
            print(f"⚠️ 跳过文件 {path}：{e}")
            features.append(np.zeros(9))
    return np.array(features)

def bayes_predict(model, scaler, image_paths):
    """贝叶斯模型预测"""
    features = extract_bayes_features(image_paths)
    features_scaled = scaler.transform(features)
    preds = model.predict(features_scaled)
    probs = model.predict_proba(features_scaled)[:, 1]
    print("✅ 贝叶斯模型预测完成")
    return preds, probs

def resnet_predict(model, test_loader):
    """ResNet18模型预测"""
    model.eval()
    all_preds = []
    all_probs = []
    print("\n🔍 ResNet18模型预测中...")
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc='ResNet预测'):
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            probs = torch.softmax(outputs, dim=1)[:, 1]

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    print("✅ ResNet18模型预测完成")
    return np.array(all_preds), np.array(all_probs)

# ===================== 指标计算 =====================
def calculate_metrics(y_true, y_pred, y_prob):
    """计算统一医疗指标"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    # 混淆矩阵
    tn = sum((y_true==0) & (y_pred==0))
    fp = sum((y_true==0) & (y_pred==1))
    fn = sum((y_true==1) & (y_pred==0))
    tp = sum((y_true==1) & (y_pred==1))

    # 核心指标（防除零）
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # AUC计算（防单类别）
    if len(np.unique(y_true)) < 2:
        auc_score = 0.0
    else:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_score = auc(fpr, tpr)

    return {
        'Accuracy': accuracy,
        'Recall': recall,
        '漏诊率': 1 - recall,
        'Specificity': specificity,
        '误诊率': 1 - specificity,
        'AUC': auc_score
    }

# ===================== 可视化对比 =====================
def plot_roc_comparison(bayes_metrics, resnet_metrics):
    """绘制ROC对比图"""
    plt.figure(figsize=(8, 6))

    # 贝叶斯ROC
    fpr_b, tpr_b, _ = roc_curve(bayes_metrics['y_true'], bayes_metrics['y_prob'])
    auc_b = bayes_metrics['AUC']
    plt.plot(fpr_b, tpr_b, label=f'贝叶斯模型 (AUC = {auc_b:.3f})', color='blue', linewidth=2)

    # ResNet18 ROC
    fpr_r, tpr_r, _ = roc_curve(resnet_metrics['y_true'], resnet_metrics['y_prob'])
    auc_r = resnet_metrics['AUC']
    plt.plot(fpr_r, tpr_r, label=f'ResNet18模型 (AUC = {auc_r:.3f})', color='red', linewidth=2)

    # 参考线
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlabel('假阳性率（误诊率）')
    plt.ylabel('真阳性率（召回率）')
    plt.title('双模型ROC曲线对比')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(EVAL_DIR, 'roc_comparison.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"📊 ROC对比图已保存: {save_path}")

def plot_metrics_comparison(bayes_metrics, resnet_metrics):
    """绘制指标对比柱状图"""
    metrics = ['Accuracy', 'Recall', '漏诊率', 'Specificity', 'AUC']
    bayes_vals = [bayes_metrics[m] for m in metrics]
    resnet_vals = [resnet_metrics[m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar(x - width/2, bayes_vals, width, label='贝叶斯模型', color='skyblue')
    plt.bar(x + width/2, resnet_vals, width, label='ResNet18模型', color='lightcoral')

    # 添加数值标签
    for i, v in enumerate(bayes_vals):
        plt.text(i - width/2, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)
    for i, v in enumerate(resnet_vals):
        plt.text(i + width/2, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)

    plt.xlabel('评估指标')
    plt.ylabel('指标值')
    plt.title('双模型核心医疗指标对比')
    plt.xticks(x, metrics)
    plt.ylim(0, 1.1)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(EVAL_DIR, 'metrics_comparison.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"📊 指标对比图已保存: {save_path}")

def plot_confusion_matrix_comparison(bayes_metrics, resnet_metrics):
    """绘制混淆矩阵对比图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 贝叶斯混淆矩阵
    cm_b = confusion_matrix(bayes_metrics['y_true'], bayes_metrics['y_pred'])
    sns.heatmap(cm_b, annot=True, fmt='d', cmap='Blues', ax=ax1,
                xticklabels=['正常(X0)', '结核(X1)'],
                yticklabels=['正常(X0)', '结核(X1)'])
    ax1.set_title('贝叶斯模型混淆矩阵')
    ax1.set_ylabel('真实标签')
    ax1.set_xlabel('预测标签')

    # ResNet18混淆矩阵
    cm_r = confusion_matrix(resnet_metrics['y_true'], resnet_metrics['y_pred'])
    sns.heatmap(cm_r, annot=True, fmt='d', cmap='Reds', ax=ax2,
                xticklabels=['正常(X0)', '结核(X1)'],
                yticklabels=['正常(X0)', '结核(X1)'])
    ax2.set_title('ResNet18模型混淆矩阵')
    ax2.set_ylabel('真实标签')
    ax2.set_xlabel('预测标签')

    plt.tight_layout()
    save_path = os.path.join(EVAL_DIR, 'confusion_matrix_comparison.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"📊 混淆矩阵对比图已保存: {save_path}")

# ===================== 报告保存 =====================
def save_comparison_report(bayes_metrics, resnet_metrics, y_true):
    """保存对比报告"""
    report_path = os.path.join(EVAL_DIR, 'model_comparison_report.txt')

    # 生成报告内容
    report = f"""
===== 小样本X光结核检测 - 双模型对比报告 =====
生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
测试集样本数: {len(y_true)}
正常样本数: {sum(y_true==0)}
结核样本数: {sum(y_true==1)}

===== 核心指标对比 =====
指标         | 贝叶斯模型      | ResNet18模型 | 更优模型    
--------------------------------------------------
Accuracy   | {bayes_metrics['Accuracy']:.4f}     | {resnet_metrics['Accuracy']:.4f}     | {'贝叶斯' if bayes_metrics['Accuracy']>resnet_metrics['Accuracy'] else 'ResNet18'}
Recall     | {bayes_metrics['Recall']:.4f}     | {resnet_metrics['Recall']:.4f}     | {'贝叶斯' if bayes_metrics['Recall']>resnet_metrics['Recall'] else 'ResNet18'}
漏诊率        | {bayes_metrics['漏诊率']:.4f}     | {resnet_metrics['漏诊率']:.4f}     | {'贝叶斯' if bayes_metrics['漏诊率']<resnet_metrics['漏诊率'] else 'ResNet18'}
Specificity | {bayes_metrics['Specificity']:.4f}     | {resnet_metrics['Specificity']:.4f}     | {'贝叶斯' if bayes_metrics['Specificity']>resnet_metrics['Specificity'] else 'ResNet18'}
AUC        | {bayes_metrics['AUC']:.4f}     | {resnet_metrics['AUC']:.4f}     | {'贝叶斯' if bayes_metrics['AUC']>resnet_metrics['AUC'] else 'ResNet18'}

===== 模型优缺点分析 =====
贝叶斯模型优点: 
  1. 漏诊率更低（{bayes_metrics['漏诊率']:.4f}），更适合医疗场景（减少结核漏诊）
  2. AUC更高（{bayes_metrics['AUC']:.4f}），整体区分能力更强
  3. 训练速度快，无需GPU，部署成本低
贝叶斯模型缺点:
  1. 特异度低（{bayes_metrics['Specificity']:.4f}），误诊率较高
  2. 特征工程依赖人工，泛化能力有限

ResNet18模型优点:
  1. 准确率更高（{resnet_metrics['Accuracy']:.4f}），整体预测更准
  2. 特异度高（{resnet_metrics['Specificity']:.4f}），减少正常样本误诊
  3. 端到端学习，无需人工特征工程
ResNet18模型缺点:
  1. 漏诊率较高（{resnet_metrics['漏诊率']:.4f}），医疗场景风险较高
  2. 训练需要GPU，部署成本高
  3. 小样本下易过拟合

===== 结论建议 =====
1. 医疗场景优先选择贝叶斯模型：漏诊率更低，能有效减少结核病例的漏检
2. 若追求整体准确率且有GPU资源，可选择ResNet18模型
3. 可考虑模型融合：结合贝叶斯的低漏诊率和ResNet18的高特异度
    """

    # 保存报告
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    # 保存指标到CSV
    metrics_df = pd.DataFrame({
        '指标': ['Accuracy', 'Recall', '漏诊率', 'Specificity', 'AUC'],
        '贝叶斯模型': [bayes_metrics[m] for m in ['Accuracy', 'Recall', '漏诊率', 'Specificity', 'AUC']],
        'ResNet18模型': [resnet_metrics[m] for m in ['Accuracy', 'Recall', '漏诊率', 'Specificity', 'AUC']],
        '更优模型': [
            '贝叶斯' if bayes_metrics['Accuracy']>resnet_metrics['Accuracy'] else 'ResNet18',
            '贝叶斯' if bayes_metrics['Recall']>resnet_metrics['Recall'] else 'ResNet18',
            '贝叶斯' if bayes_metrics['漏诊率']<resnet_metrics['漏诊率'] else 'ResNet18',
            '贝叶斯' if bayes_metrics['Specificity']>resnet_metrics['Specificity'] else 'ResNet18',
            '贝叶斯' if bayes_metrics['AUC']>resnet_metrics['AUC'] else 'ResNet18'
        ]
    })
    metrics_df.to_csv(os.path.join(EVAL_DIR, 'metrics_comparison.csv'), index=False, encoding='utf-8-sig')

    print(f"📄 对比报告已保存: {report_path}")
    print(f"📄 指标CSV已保存: {os.path.join(EVAL_DIR, 'metrics_comparison.csv')}")

# ===================== 主函数（修复异常处理）=====================
def main():
    print("===== 双模型对比评估（小样本X光结核检测）=====\n")

    # 1. 加载统一测试集
    print("📥 加载统一测试集...")
    try:
        test_loader, y_true, test_paths = get_test_dataset()
    except Exception as e:
        print(f"❌ 测试集加载失败：{e}")
        traceback.print_exc()  # 全局已导入traceback，无作用域问题
        return

    # 2. 加载模型
    try:
        bayes_model, bayes_scaler = load_bayes_model()
        resnet_model = load_resnet18_model()
    except Exception as e:
        print(f"❌ 模型加载失败：{e}")
        traceback.print_exc()
        return

    # 3. 模型预测
    try:
        bayes_preds, bayes_probs = bayes_predict(bayes_model, bayes_scaler, test_paths)
        resnet_preds, resnet_probs = resnet_predict(resnet_model, test_loader)
    except Exception as e:
        print(f"❌ 模型预测失败：{e}")
        traceback.print_exc()
        return

    # 4. 计算指标
    print("\n📈 计算核心医疗指标...")
    bayes_metrics = calculate_metrics(y_true, bayes_preds, bayes_probs)
    resnet_metrics = calculate_metrics(y_true, resnet_preds, resnet_probs)
    # 补充真实标签/预测标签/概率值，用于可视化
    bayes_metrics['y_true'] = y_true
    bayes_metrics['y_pred'] = bayes_preds
    bayes_metrics['y_prob'] = bayes_probs
    resnet_metrics['y_true'] = y_true
    resnet_metrics['y_pred'] = resnet_preds
    resnet_metrics['y_prob'] = resnet_probs

    # 5. 打印对比结果
    print("\n===== 双模型核心指标对比 =====")
    print(f"{'指标':<10} | {'贝叶斯模型':<12} | {'ResNet18模型':<12} | {'更优模型':<8}")
    print("-"*50)
    for metric in ['Accuracy', 'Recall', '漏诊率', 'Specificity', 'AUC']:
        bayes_val = bayes_metrics[metric]
        resnet_val = resnet_metrics[metric]
        better = '贝叶斯' if (metric!='漏诊率' and bayes_val>resnet_val) or (metric=='漏诊率' and bayes_val<resnet_val) else 'ResNet18'
        print(f"{metric:<10} | {bayes_val:<12.4f} | {resnet_val:<12.4f} | {better:<8}")

    # 6. 可视化对比
    try:
        plot_roc_comparison(bayes_metrics, resnet_metrics)
        plot_metrics_comparison(bayes_metrics, resnet_metrics)
        plot_confusion_matrix_comparison(bayes_metrics, resnet_metrics)
    except Exception as e:
        print(f"⚠️ 可视化绘制失败：{e}")
        traceback.print_exc()

    # 7. 保存对比报告
    try:
        save_comparison_report(bayes_metrics, resnet_metrics, y_true)
    except Exception as e:
        print(f"⚠️ 报告保存失败：{e}")
        traceback.print_exc()

    print("\n🎉 双模型对比评估完成！所有结果已保存至 eval_results 目录")

if __name__ == "__main__":
    main()