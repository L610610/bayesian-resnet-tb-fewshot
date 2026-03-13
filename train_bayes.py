"""
train_bayes.py - 高斯朴素贝叶斯模型训练（X光结核检测）
完整修复版：
1. 解决train_test_split未定义问题
2. 兼容Windows中文路径读取图像
3. 新增文件有效性检查（存在性/大小/格式）
4. 完善异常处理和调试信息
5. 输出医疗核心指标（漏诊率/召回率等）
适配场景：小样本X光结核检测，考研复试项目
"""
import numpy as np
import joblib
import os
import sys
from pathlib import Path
# 核心修复：导入train_test_split
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

# 解决matplotlib中文显示问题（提前配置）
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows
plt.rcParams['axes.unicode_minus'] = False

# 导入项目配置和工具函数（确保config.py和utils已创建）
try:
    from config import (
        PROJECT_ROOT, MODEL_PATHS, TEST_SIZE, RANDOM_STATE,
        EVAL_RESULTS_DIR, DATA_RAW_DIR, IMG_SIZE_BAYES
    )
    from utils.feature_utils import extract_features
    from utils.data_utils import get_data_paths
    from utils.metrics_utils import (
        calculate_medical_metrics, save_results_to_csv,
        plot_confusion_matrix, plot_roc_curve
    )
except ImportError as e:
    print(f"❌ 导入依赖失败：{e}")
    print("请确保：")
    print("  1. config.py文件存在于项目根目录")
    print("  2. utils文件夹下有feature_utils.py/data_utils.py/metrics_utils.py")
    sys.exit(1)

def load_features_and_labels(image_paths, labels):
    """
    加载特征（适配中文路径，跳过损坏文件）
    :param image_paths: 图像路径列表
    :param labels: 对应标签列表
    :return: 特征数组，有效标签数组
    """
    features, valid_labels = [], []
    total = len(image_paths)
    success = 0
    fail = 0

    print(f"\n🔍 开始提取{total}个文件的特征...")
    for idx, (path, label) in enumerate(zip(image_paths, labels)):
        # 进度提示
        if (idx + 1) % 10 == 0:
            print(f"   进度：{idx+1}/{total}")

        try:
            # 调用修复后的extract_features（兼容中文路径）
            feat = extract_features(path)
            features.append(feat)
            valid_labels.append(label)
            success += 1
        except Exception as e:
            print(f"⚠️ 跳过损坏文件 {path}: {e}")
            fail += 1

    # 特征提取统计
    print(f"\n📝 特征提取统计：")
    print(f"   成功提取：{success} 个文件")
    print(f"   跳过失败：{fail} 个文件")

    if success == 0:
        return np.array([]), np.array([])

    return np.array(features), np.array(valid_labels)

def main():
    """主训练流程（完整逻辑）"""
    print("=== 高斯朴素贝叶斯模型训练（X光结核检测）===")
    print(f"📅 运行时间：{np.datetime64('now')}")
    print(f"📁 数据根目录：{DATA_RAW_DIR}")

    # 1. 加载原始数据路径
    try:
        file_paths, labels = get_data_paths(DATA_RAW_DIR)
    except ValueError as e:
        print(f"❌ 数据加载失败：{e}")
        return
    except Exception as e:
        print(f"❌ 未知错误（数据加载）：{e}")
        return

    # 2. 文件有效性前置检查（过滤不存在/过小文件）
    print(f"\n📊 原始数据统计：")
    print(f"   总文件数：{len(file_paths)}")
    print(f"   正常样本（X0）：{sum(labels == 0)}")
    print(f"   结核样本（X1）：{sum(labels == 1)}")

    valid_indices = []
    for idx, path in enumerate(file_paths):
        # 检查文件是否存在
        if not os.path.exists(path):
            print(f"⚠️ 文件不存在：{path}")
            continue
        # 检查文件大小（<1KB判定为无效）
        file_size = os.path.getsize(path)
        if file_size < 1024:
            print(f"⚠️ 文件过小（{file_size}字节）：{path}")
            continue
        # 检查文件后缀（仅支持jpg/png/jpeg）
        suffix = Path(path).suffix.lower()
        if suffix not in ['.jpg', '.jpeg', '.png']:
            print(f"⚠️ 不支持的格式：{path}（仅支持jpg/png/jpeg）")
            continue
        valid_indices.append(idx)

    # 过滤无效文件
    if len(valid_indices) == 0:
        print("\n❌ 无有效数据文件！请检查：")
        print("  1. 数据路径是否正确（包含中文需确保feature_utils.py已修复）")
        print("  2. 文件是否存在且大小>1KB")
        print("  3. 文件格式为jpg/png/jpeg（后缀正确）")
        return

    file_paths = file_paths[valid_indices]
    labels = labels[valid_indices]
    print(f"✅ 有效文件数：{len(file_paths)}（过滤后）")
    print(f"   正常样本（X0）：{sum(labels == 0)}")
    print(f"   结核样本（X1）：{sum(labels == 1)}")

    # 3. 分层划分训练/测试集（保证样本分布均衡）
    try:
        train_paths, test_paths, train_labels, test_labels = train_test_split(
            file_paths, labels,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=labels  # 分层抽样，关键！
        )
        print(f"\n📚 数据集划分：")
        print(f"   训练集：{len(train_paths)} 个样本")
        print(f"   测试集：{len(test_paths)} 个样本")
    except Exception as e:
        print(f"❌ 数据集划分失败：{e}")
        return

    # 4. 提取特征（适配中文路径）
    X_train, y_train = load_features_and_labels(train_paths, train_labels)
    X_test, y_test = load_features_and_labels(test_paths, test_labels)

    # 检查特征是否为空
    if len(X_train) == 0 or len(X_test) == 0:
        print("\n❌ 有效特征数量为0！")
        print("可能原因：")
        print("  1. 所有图像读取失败（中文路径未修复）")
        print("  2. 图像格式损坏（虽能打开但OpenCV无法解析）")
        return

    print(f"\n📈 特征维度：")
    print(f"   训练集特征：{X_train.shape}")
    print(f"   测试集特征：{X_test.shape}")

    # 5. 特征标准化（贝叶斯模型对量纲敏感）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 6. 训练高斯朴素贝叶斯模型
    print("\n🚀 开始训练高斯朴素贝叶斯模型...")
    try:
        model = GaussianNB()
        model.fit(X_train_scaled, y_train)
        print("✅ 模型训练完成！")
    except Exception as e:
        print(f"❌ 模型训练失败：{e}")
        return

    # 7. 模型评估（医疗核心指标）
    print("\n📊 模型评估（测试集）：")
    y_pred = model.predict(X_test_scaled)
    y_probs = model.predict_proba(X_test_scaled)[:, 1]  # 正类（结核）概率

    # 计算医疗指标
    metrics = calculate_medical_metrics(y_test, y_pred)
    metrics['AUC'] = roc_auc_score(y_test, y_probs)  # 补充AUC

    # 打印核心指标
    print("   核心医疗指标：")
    print(f"   - 准确率（Accuracy）：{metrics['Accuracy']:.4f}")
    print(f"   - 召回率（Recall）：{metrics['Recall']:.4f}")
    print(f"   - 漏诊率（1-Recall）：{metrics['漏诊率']:.4f}")
    print(f"   - 特异度（Specificity）：{metrics['Specificity']:.4f}")
    print(f"   - 误诊率（1-Specificity）：{metrics['误诊率']:.4f}")
    print(f"   - AUC：{metrics['AUC']:.4f}")

    # 8. 保存模型/标准化器/结果
    # 创建保存目录
    MODEL_PATHS['Bayes'].parent.mkdir(parents=True, exist_ok=True)
    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 保存模型和标准化器
    joblib.dump(model, MODEL_PATHS['Bayes'])
    joblib.dump(scaler, MODEL_PATHS['BayesScaler'])

    # 保存指标和可视化
    save_results_to_csv(metrics, 'GaussianNB')
    plot_confusion_matrix(y_test, y_pred, 'GaussianNB')
    plot_roc_curve(y_test, y_probs, 'GaussianNB')

    # 9. 最终提示
    print("\n🎉 训练流程全部完成！")
    print(f"📌 模型保存路径：{MODEL_PATHS['Bayes']}")
    print(f"📌 标准化器保存路径：{MODEL_PATHS['BayesScaler']}")
    print(f"📌 评估结果保存路径：{EVAL_RESULTS_DIR}")

if __name__ == "__main__":
    # 固定随机种子（保证复现性）
    np.random.seed(RANDOM_STATE)
    # 启动主流程
    main()