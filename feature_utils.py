"""
utils/feature_utils.py - 特征工程（修复中文路径读取问题）
"""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from scipy import stats
from config import IMG_SIZE_BAYES, GLCM_LEVELS
import os  # 补充导入

def calculate_entropy(image):
    """计算图像信息熵（抗噪处理）"""
    hist, _ = np.histogram(image, bins=256, range=(0, 256))
    hist = hist.astype(float) / (hist.sum() + 1e-10)  # 防除零
    entropy = -np.sum(hist * np.log2(hist + 1e-10))   # 防对数零
    return entropy

def extract_features(image_path):
    """提取X光图像特征（修复中文路径读取）"""
    # ===== 核心修复：支持中文路径读取 =====
    # 将路径转为gbk编码（Windows下兼容中文），读取为二进制流
    try:
        # 方式1：兼容中文路径的读取逻辑
        stream = np.fromfile(image_path, dtype=np.uint8)
        img = cv2.imdecode(stream, cv2.IMREAD_GRAYSCALE)
        if img is None:
            # 方式2：备选方案（若方式1失败）
            img = cv2.imread(image_path.encode('utf-8').decode('gbk'), cv2.IMREAD_GRAYSCALE)
    except Exception as e:
        raise FileNotFoundError(f"读取图像失败（路径/编码问题）: {e}")

    if img is None:
        raise FileNotFoundError(f"图像读取失败（可能格式错误/路径不存在）: {image_path}")

    # 后续逻辑保持不变
    img = cv2.resize(img, IMG_SIZE_BAYES, interpolation=cv2.INTER_AREA)

    # 2. 基础统计特征（增加异常值处理）
    mean_val = np.nanmean(img)  # 处理nan
    std_val = np.nanstd(img)
    entropy_val = calculate_entropy(img)

    # 3. GLCM纹理特征（修复核心参数：distances=[1]是医学图像常用值）
    img_quantized = cv2.normalize(img, None, 0, GLCM_LEVELS-1, cv2.NORM_MINMAX).astype(np.uint8)
    glcm = graycomatrix(
        img_quantized,
        distances=[1],  # 修复：像素间隔1（必填）
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True
    )

    # 提取GLCM属性（取四方向均值，防nan）
    def safe_glcm_prop(prop):
        val = graycoprops(glcm, prop)
        return np.nanmean(val)  # 处理nan值

    contrast = safe_glcm_prop('contrast')
    dissimilarity = safe_glcm_prop('dissimilarity')
    homogeneity = safe_glcm_prop('homogeneity')
    energy = safe_glcm_prop('energy')
    correlation = safe_glcm_prop('correlation')
    ASM = safe_glcm_prop('ASM')

    # 4. 特征异常值过滤（复试亮点：鲁棒性处理）
    features = [mean_val, std_val, entropy_val, contrast, dissimilarity, homogeneity, energy, correlation, ASM]
    features = np.array(features)
    features[np.isnan(features)] = 0  # nan替换为0
    features[np.isinf(features)] = np.max(features[np.isfinite(features)])  # inf替换为有限值最大值

    return features