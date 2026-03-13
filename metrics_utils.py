"""
utils/metrics_utils.py - 评估指标（复试亮点：医疗核心指标+可视化）
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
from config import EVAL_RESULTS_DIR, MEDICAL_METRICS
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文显示
plt.rcParams['axes.unicode_minus'] = False

def calculate_medical_metrics(y_true, y_pred):
    """计算医疗核心指标（准确率/召回率/漏诊率/特异度/误诊率/AUC）"""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else [0,0,0,0]

    # 基础指标
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-10)
    precision = tp / (tp + fp + 1e-10)  # 精确率（避免误诊）
    recall = tp / (tp + fn + 1e-10)     # 召回率（避免漏诊）
    spec = MEDICAL_METRICS['特异度'](tn, fp)  # 特异度
    f1 = 2 * precision * recall / (precision + recall + 1e-10)

    # 医疗专属指标
    miss_rate = MEDICAL_METRICS['漏诊率'](recall)  # 漏诊率（核心关注）
    false_alarm = MEDICAL_METRICS['误诊率'](spec)  # 误诊率

    return {
        'Accuracy': accuracy, 'Precision': precision, 'Recall': recall,
        'F1 Score': f1, 'Specificity': spec, '漏诊率': miss_rate, '误诊率': false_alarm
    }

def save_results_to_csv(metrics, model_name, save_dir=EVAL_RESULTS_DIR):
    """保存指标到CSV（追加模式，带时间戳）"""
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / "medical_metrics.csv"

    data = {'Model': [model_name], 'Timestamp': [pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')]}
    data.update(metrics)
    df = pd.DataFrame(data)

    # 追加写入（表头仅第一次创建）
    df.to_csv(save_path, mode='a', header=not save_path.exists(), index=False, encoding='utf-8-sig')
    print(f"指标已保存至: {save_path}")
    return metrics

def plot_confusion_matrix(y_true, y_pred, model_name, save_dir=EVAL_RESULTS_DIR):
    """绘制混淆矩阵（标注漏诊/误诊）"""
    save_path = save_dir / f"{model_name}_confusion_matrix.png"
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Normal(X0)', 'TB(X1)'],
                yticklabels=['Normal(X0)', 'TB(X1)'])
    plt.title(f'{model_name} 混淆矩阵（漏诊率={MEDICAL_METRICS["漏诊率"](cm[1,1]/(cm[1,0]+cm[1,1]+1e-10)):.3f}）')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_roc_curve(y_true, y_probs, model_name, save_dir=EVAL_RESULTS_DIR):
    """绘制ROC曲线（修复未定义变量，标注AUC）"""
    save_path = save_dir / f"{model_name}_roc_curve.png"
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    auc = roc_auc_score(y_true, y_probs)

    plt.figure(figsize=(8,6))
    plt.plot(fpr, tpr, label=f'{model_name} (AUC={auc:.3f})', color='darkblue', linewidth=2)
    plt.plot([0,1], [0,1], 'k--', label='随机猜测', linewidth=1)  # 修复x/y值
    plt.xlabel('假阳性率（误诊率）')
    plt.ylabel('真阳性率（召回率）')
    plt.title('ROC曲线（医疗检测：优先降低漏诊率）')
    plt.legend(loc='lower right')
    plt.grid(linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()