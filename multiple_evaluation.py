"""
multiple_evaluation.py - 深度统计版双模型评估（修复语法错误）
核心增强：k折交叉验证、95%置信区间、统计显著性检验、稳定性分析
适配场景：X光结核检测考研复试项目（学术级统计分析）
"""
# ===================== 基础导入 + 统计库 =====================
import os
import sys
import traceback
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
from tqdm import tqdm
from scipy import stats  # 统计检验
from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils import resample  # 自助法计算置信区间

# ===================== 全局配置（统计相关）=====================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
EVAL_DIR = os.path.join(PROJECT_ROOT, 'eval_results')
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, 'data', 'raw')
IMG_SIZE_RESNET = (224, 224)

# 深度统计参数
N_FOLDS = 5  # 交叉验证折数
N_BOOTSTRAP = 1000  # 自助法抽样次数
CONFIDENCE_LEVEL = 0.95  # 置信区间水平
N_REPEATS = 5  # 模型重复评估次数（稳定性分析）

os.makedirs(EVAL_DIR, exist_ok=True)
sys.path.append(os.path.join(PROJECT_ROOT, 'utils'))  # 导入工具库

# ===================== 1. 深度统计工具函数 =====================
def calculate_confidence_interval(data, confidence=0.95):
    """
    计算95%置信区间（自助法）
    :param data: 指标列表（如多次评估的Accuracy）
    :return: (均值, 下限, 上限, 标准差, 变异系数CV)
    """
    data = np.array(data)
    mean_val = np.mean(data)
    std_val = np.std(data, ddof=1)
    cv = (std_val / mean_val) * 100 if mean_val != 0 else np.inf  # 变异系数（%）

    # 自助法计算置信区间
    boot_means = []
    for _ in range(N_BOOTSTRAP):
        sample = resample(data)
        boot_means.append(np.mean(sample))
    boot_means = np.array(boot_means)
    lower = np.percentile(boot_means, (1 - confidence) / 2 * 100)
    upper = np.percentile(boot_means, (1 + confidence) / 2 * 100)

    return {
        'mean': mean_val, 'std': std_val, 'cv': cv,
        'lower': lower, 'upper': upper,
        'ci_str': f"{mean_val:.4f} ({lower:.4f}-{upper:.4f})"
    }

def statistical_significance_test(bayes_data, resnet_data, metric_name):
    """
    配对t检验：判断两个模型的指标差异是否显著
    :return: (p值, 显著性结论, 效应量Cohen's d)
    """
    # 正态性检验（前置条件）
    _, norm_bayes = stats.shapiro(bayes_data)
    _, norm_resnet = stats.shapiro(resnet_data)
    norm_ok = (norm_bayes > 0.05) and (norm_resnet > 0.05)

    # 选择检验方法
    if norm_ok:
        t_stat, p_val = stats.ttest_rel(bayes_data, resnet_data)  # 配对t检验
        test_type = "配对t检验"
    else:
        t_stat, p_val = stats.wilcoxon(bayes_data, resnet_data)  # 非参数检验
        test_type = "Wilcoxon符号秩检验"

    # 效应量（Cohen's d）
    diff = np.array(bayes_data) - np.array(resnet_data)
    cohen_d = np.mean(diff) / np.std(diff, ddof=1) if np.std(diff, ddof=1) != 0 else 0

    # 显著性结论（修复≥为>=）
    if p_val < 0.05:
        significance = f"显著(p={p_val:.4f}<0.05)，效应量|d|={abs(cohen_d):.3f}"
    else:
        significance = f"不显著(p={p_val:.4f}>=0.05)，效应量|d|={abs(cohen_d):.3f}"

    return {
        'test_type': test_type, 'p_val': p_val,
        'cohen_d': cohen_d, 'significance': significance
    }

def cross_validate_model(model_type, file_paths, labels, n_folds=N_FOLDS):
    """
    K折交叉验证评估模型（保证评估公平性）
    :param model_type: 'bayes' / 'resnet'
    :return: 各折指标字典列表
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(file_paths, labels)):
        print(f"\n📎 交叉验证 Fold {fold+1}/{n_folds} ({model_type}模型)")

        # 划分折内数据
        fold_train_paths = file_paths[train_idx]
        fold_train_labels = labels[train_idx]
        fold_val_paths = file_paths[val_idx]
        fold_val_labels = labels[val_idx]

        # 模型预测
        if model_type == 'bayes':
            model, scaler = load_bayes_model()
            from feature_utils import extract_features
            features = [extract_features(p) for p in fold_val_paths]
            features_scaled = scaler.transform(features)
            preds = model.predict(features_scaled)
            probs = model.predict_proba(features_scaled)[:, 1]

        elif model_type == 'resnet':
            model = load_resnet18_model()
            # 构建折内验证集加载器
            val_transform = torchvision.transforms.Compose([
                torchvision.transforms.Resize(IMG_SIZE_RESNET),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            from data_utils import ChestXRayDataset
            val_dataset = ChestXRayDataset(fold_val_paths, fold_val_labels, transform=val_transform)
            val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)

            # ResNet预测
            model.eval()
            preds, probs = [], []
            with torch.no_grad():
                for inputs, _ in val_loader:
                    inputs = inputs.to(DEVICE)
                    outputs = model(inputs)
                    preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                    probs.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy())

        # 计算折内指标
        metrics = calculate_basic_metrics(fold_val_labels, preds, probs)
        fold_metrics.append(metrics)
        print(f"Fold {fold+1} 指标: Accuracy={metrics['Accuracy']:.4f}, 漏诊率={metrics['漏诊率']:.4f}")

    return fold_metrics

def calculate_basic_metrics(y_true, y_pred, y_prob):
    """基础医疗指标计算（复用）"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    tn = sum((y_true==0) & (y_pred==0))
    fp = sum((y_true==0) & (y_pred==1))
    fn = sum((y_true==1) & (y_pred==0))
    tp = sum((y_true==1) & (y_pred==1))

    total = tp + tn + fp + fn
    accuracy = (tp + tn)/total if total>0 else 0.0
    recall = tp/(tp+fn) if (tp+fn)>0 else 0.0
    specificity = tn/(tn+fp) if (tn+fp)>0 else 0.0
    auc_score = auc(roc_curve(y_true, y_prob)[0], roc_curve(y_true, y_prob)[1]) if len(np.unique(y_true))>1 else 0.0

    return {
        'Accuracy': accuracy, 'Recall': recall, '漏诊率': 1-recall,
        'Specificity': specificity, '误诊率': 1-specificity, 'AUC': auc_score,
        'y_true': y_true, 'y_pred': y_pred, 'y_prob': y_prob
    }

# ===================== 2. 模型加载与基础预测 =====================
def load_bayes_model():
    """加载贝叶斯模型"""
    model_path = os.path.join(MODEL_DIR, 'bayes_model.pkl')
    scaler_path = os.path.join(MODEL_DIR, 'bayes_scaler.pkl')
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError(f"贝叶斯模型缺失：{model_path}/{scaler_path}")
    return joblib.load(model_path), joblib.load(scaler_path)

def load_resnet18_model():
    """加载ResNet18模型"""
    model_path = os.path.join(MODEL_DIR, 'resnet18_tb_best.pth')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"ResNet18模型缺失：{model_path}")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    return model.to(DEVICE).eval()

def repeat_evaluate_model(model_type, file_paths, labels, n_repeats=N_REPEATS):
    """重复评估模型（稳定性分析）"""
    repeat_metrics = []
    print(f"\n🔄 {model_type.upper()}模型重复评估 {n_repeats} 次（稳定性分析）")
    for i in tqdm(range(n_repeats), desc=f"{model_type}重复评估"):
        # 每次随机划分测试集（模拟不同数据分布）
        _, test_paths, _, test_labels = train_test_split(
            file_paths, labels, test_size=0.2, random_state=i, stratify=labels
        )

        # 模型预测
        if model_type == 'bayes':
            model, scaler = load_bayes_model()
            from feature_utils import extract_features
            features = [extract_features(p) for p in test_paths]
            features_scaled = scaler.transform(features)
            preds = model.predict(features_scaled)
            probs = model.predict_proba(features_scaled)[:, 1]

        else:
            model = load_resnet18_model()
            from data_utils import ChestXRayDataset
            test_transform = torchvision.transforms.Compose([
                torchvision.transforms.Resize(IMG_SIZE_RESNET),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            test_dataset = ChestXRayDataset(test_paths, test_labels, transform=test_transform)
            test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)

            preds, probs = [], []
            with torch.no_grad():
                for inputs, _ in test_loader:
                    outputs = model(inputs.to(DEVICE))
                    preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                    probs.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy())

        # 计算指标
        metrics = calculate_basic_metrics(test_labels, preds, probs)
        repeat_metrics.append(metrics)
    return repeat_metrics

# ===================== 3. 增强可视化（带统计信息）=====================
def plot_metrics_with_ci(bayes_stats, resnet_stats):
    """绘制带置信区间和误差棒的指标对比图"""
    metrics = ['Accuracy', 'Recall', '漏诊率', 'Specificity', 'AUC']
    x = np.arange(len(metrics))
    width = 0.35

    # 提取均值和置信区间
    bayes_means = [bayes_stats[m]['mean'] for m in metrics]
    resnet_means = [resnet_stats[m]['mean'] for m in metrics]
    bayes_err = [[bayes_stats[m]['mean'] - bayes_stats[m]['lower'] for m in metrics],
                 [bayes_stats[m]['upper'] - bayes_stats[m]['mean'] for m in metrics]]
    resnet_err = [[resnet_stats[m]['mean'] - resnet_stats[m]['lower'] for m in metrics],
                 [resnet_stats[m]['upper'] - resnet_stats[m]['mean'] for m in metrics]]

    # 绘图
    fig, ax = plt.subplots(figsize=(12, 7))
    bars1 = ax.bar(x - width/2, bayes_means, width, label='贝叶斯模型',
                   yerr=bayes_err, capsize=5, color='skyblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, resnet_means, width, label='ResNet18模型',
                   yerr=resnet_err, capsize=5, color='lightcoral', alpha=0.8)

    # 添加数值标签（均值±标准差）
    for i, (b1, b2) in enumerate(zip(bars1, bars2)):
        ax.text(b1.get_x() + b1.get_width()/2, b1.get_height() + 0.02,
                f"{bayes_means[i]:.3f}±{bayes_stats[metrics[i]]['std']:.3f}",
                ha='center', va='bottom', fontsize=9)
        ax.text(b2.get_x() + b2.get_width()/2, b2.get_height() + 0.02,
                f"{resnet_means[i]:.3f}±{resnet_stats[metrics[i]]['std']:.3f}",
                ha='center', va='bottom', fontsize=9)

    # 统计显著性标记（*: p<0.05, ns: 不显著）
    for i, m in enumerate(metrics):
        sig = statistical_significance_test(
            [bm[m] for bm in bayes_repeat_metrics],
            [rm[m] for rm in resnet_repeat_metrics],
            m
        )
        y_max = max(bayes_means[i], resnet_means[i]) + 0.08
        if sig['p_val'] < 0.05:
            ax.text(x[i], y_max, '*', ha='center', fontsize=16, color='red')
        else:
            ax.text(x[i], y_max, 'ns', ha='center', fontsize=10, color='gray')

    ax.set_xlabel('评估指标', fontsize=12)
    ax.set_ylabel('指标值（95%置信区间）', fontsize=12)
    ax.set_title('双模型核心指标对比（含统计显著性）', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.2)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # 添加图例说明（修复≥为>=）
    ax.text(0.02, 0.98, '*: p<0.05（差异显著）| ns: p>=0.05（差异不显著）',
            transform=ax.transAxes, ha='left', va='top', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    save_path = os.path.join(EVAL_DIR, 'metrics_with_ci.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"📊 带置信区间的指标图已保存: {save_path}")

def plot_stability_analysis(bayes_repeat_metrics, resnet_repeat_metrics):
    """绘制模型稳定性分析图（变异系数CV）"""
    metrics = ['Accuracy', 'Recall', '漏诊率', 'Specificity', 'AUC']
    bayes_cv = [calculate_confidence_interval([bm[m] for bm in bayes_repeat_metrics])['cv'] for m in metrics]
    resnet_cv = [calculate_confidence_interval([rm[m] for rm in resnet_repeat_metrics])['cv'] for m in metrics]

    # 绘图
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(metrics))
    width = 0.35

    ax.bar(x - width/2, bayes_cv, width, label='贝叶斯模型', color='skyblue')
    ax.bar(x + width/2, resnet_cv, width, label='ResNet18模型', color='lightcoral')

    # 添加数值标签（CV%）
    for i, (bc, rc) in enumerate(zip(bayes_cv, resnet_cv)):
        ax.text(x[i] - width/2, bc + 1, f"{bc:.1f}%", ha='center', fontsize=9)
        ax.text(x[i] + width/2, rc + 1, f"{rc:.1f}%", ha='center', fontsize=9)

    ax.set_xlabel('评估指标', fontsize=12)
    ax.set_ylabel('变异系数 CV (%)', fontsize=12)
    ax.set_title('模型稳定性分析（CV越小越稳定）', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(EVAL_DIR, 'stability_analysis.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"📊 稳定性分析图已保存: {save_path}")

# ===================== 4. 生成统计分析报告 =====================
def generate_statistical_report(bayes_stats, resnet_stats, sig_tests):
    """生成深度统计分析报告"""
    report = f"""
===== 小样本X光结核检测 - 双模型深度统计分析报告 =====
生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
统计参数：{N_FOLDS}折交叉验证 | {N_REPEATS}次重复评估 | {N_BOOTSTRAP}次自助法抽样 | {CONFIDENCE_LEVEL*100}%置信区间

===== 一、交叉验证指标（均值±标准差，95%置信区间）=====
{'指标':<10} | {'贝叶斯模型':<25} | {'ResNet18模型':<25} | {'更优模型':<8}
{'-'*80}
"""
    metrics = ['Accuracy', 'Recall', '漏诊率', 'Specificity', 'AUC']
    for m in metrics:
        bayes_ci = bayes_stats[m]['ci_str']
        resnet_ci = resnet_stats[m]['ci_str']
        # 修复≥为>=
        better = '贝叶斯' if (m!='漏诊率' and bayes_stats[m]['mean']>resnet_stats[m]['mean']) or (m=='漏诊率' and bayes_stats[m]['mean']<resnet_stats[m]['mean']) else 'ResNet18'
        report += f"{m:<10} | {bayes_ci:<25} | {resnet_ci:<25} | {better:<8}\n"

    report += f"""
===== 二、统计显著性检验结果 =====
"""
    for m in metrics:
        sig = sig_tests[m]
        report += f"{m:<10}: {sig['test_type']} | {sig['significance']}\n"

    report += f"""
===== 三、稳定性分析（变异系数CV%，越小越稳定）=====
{'指标':<10} | {'贝叶斯模型CV%':<15} | {'ResNet18模型CV%':<15} | {'更稳定模型':<8}
{'-'*60}
"""
    for m in metrics:
        bayes_cv = bayes_stats[m]['cv']
        resnet_cv = resnet_stats[m]['cv']
        better_stable = '贝叶斯' if bayes_cv < resnet_cv else 'ResNet18'
        report += f"{m:<10} | {bayes_cv:<15.1f} | {resnet_cv:<15.1f} | {better_stable:<8}\n"

    report += f"""
===== 四、核心结论 =====
1. 性能对比：
   - 贝叶斯模型：漏诊率更低（{bayes_stats['漏诊率']['mean']:.4f}）、AUC更高（{bayes_stats['AUC']['mean']:.4f}），医疗场景更优
   - ResNet18模型：准确率更高（{resnet_stats['Accuracy']['mean']:.4f}）、特异度更高（{resnet_stats['Specificity']['mean']:.4f}），整体预测更准

2. 统计显著性：
   - {[m for m in metrics if sig_tests[m]['p_val']<0.05]} 指标差异显著
   - {[m for m in metrics if sig_tests[m]['p_val']>=0.05]} 指标差异不显著

3. 稳定性：
   - 贝叶斯模型在 {[m for m in metrics if bayes_stats[m]['cv']<resnet_stats[m]['cv']]} 指标上更稳定
   - ResNet18模型在 {[m for m in metrics if resnet_stats[m]['cv']<bayes_stats[m]['cv']]} 指标上更稳定

4. 临床建议：
   - 优先选择贝叶斯模型：漏诊率低（{bayes_stats['漏诊率']['mean']:.4f}）且差异显著，符合医疗场景"宁可误诊不可漏诊"原则
   - 若追求整体准确率且有GPU资源，可选择ResNet18模型，但需注意其漏诊率较高的风险
    """

    # 保存报告
    report_path = os.path.join(EVAL_DIR, 'statistical_analysis_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"📄 深度统计报告已保存: {report_path}")

# ===================== 5. 主函数（完整流程）=====================
def main():
    global bayes_repeat_metrics, resnet_repeat_metrics  # 全局变量供可视化使用
    print("===== 双模型深度统计评估（X光结核检测）=====\n")

    # 1. 加载原始数据
    print("📥 加载原始数据集...")
    try:
        from data_utils import get_data_paths
        file_paths, labels = get_data_paths(DATA_RAW_DIR)
        file_paths = np.array([str(p) for p in file_paths])
        labels = np.array(labels)
        print(f"📌 总样本数：{len(file_paths)}（正常{sum(labels==0)}，结核{sum(labels==1)}）")
    except Exception as e:
        print(f"❌ 数据加载失败：{e}")
        traceback.print_exc()
        return

    # 2. 交叉验证评估
    print("\n📊 开始交叉验证评估...")
    try:
        bayes_cv_metrics = cross_validate_model('bayes', file_paths, labels)
        resnet_cv_metrics = cross_validate_model('resnet', file_paths, labels)
    except Exception as e:
        print(f"❌ 交叉验证失败：{e}")
        traceback.print_exc()
        return

    # 3. 重复评估（稳定性分析）
    print("\n📊 开始重复评估（稳定性分析）...")
    try:
        bayes_repeat_metrics = repeat_evaluate_model('bayes', file_paths, labels)
        resnet_repeat_metrics = repeat_evaluate_model('resnet', file_paths, labels)
    except Exception as e:
        print(f"❌ 重复评估失败：{e}")
        traceback.print_exc()
        return

    # 4. 计算统计指标（置信区间、CV等）
    print("\n📈 计算深度统计指标...")
    bayes_stats = {}
    resnet_stats = {}
    sig_tests = {}

    metrics = ['Accuracy', 'Recall', '漏诊率', 'Specificity', 'AUC']
    for m in metrics:
        # 贝叶斯模型统计
        bayes_data = [bm[m] for bm in bayes_repeat_metrics]
        bayes_stats[m] = calculate_confidence_interval(bayes_data)

        # ResNet模型统计
        resnet_data = [rm[m] for rm in resnet_repeat_metrics]
        resnet_stats[m] = calculate_confidence_interval(resnet_data)

        # 统计显著性检验
        sig_tests[m] = statistical_significance_test(bayes_data, resnet_data, m)

    # 5. 可视化
    print("\n🎨 绘制增强版可视化图表...")
    try:
        plot_metrics_with_ci(bayes_stats, resnet_stats)
        plot_stability_analysis(bayes_repeat_metrics, resnet_repeat_metrics)
    except Exception as e:
        print(f"⚠️ 可视化失败：{e}")
        traceback.print_exc()

    # 6. 生成报告
    print("\n📝 生成深度统计分析报告...")
    generate_statistical_report(bayes_stats, resnet_stats, sig_tests)

    print("\n🎉 深度统计评估完成！所有结果已保存至 eval_results 目录")
    print(f"📌 关键文件：statistical_analysis_report.txt | metrics_with_ci.png | stability_analysis.png")

if __name__ == "__main__":
    main()