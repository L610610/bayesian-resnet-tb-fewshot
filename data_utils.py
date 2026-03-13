"""
utils/data_utils.py - 10折交叉验证版（路径拼接+中文路径兼容）
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split, StratifiedKFold  # 新增分层KFold

# ===================== 路径配置（全量字符串拼接，避免/运算）=====================
# 项目根目录（自动获取）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 原始数据目录（用os.path.join拼接，避免/运算）
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, 'data', 'raw')
# 配置参数（避免依赖外部config）
IMG_SIZE_RESNET = (224, 224)
BATCH_SIZE = 16
TEST_SIZE = 0.2  # 独立测试集占比（剩余80%做10折交叉验证）
RANDOM_STATE = 42
N_FOLDS = 10  # 10折交叉验证

class ChestXRayDataset(Dataset):
    """X光数据集（修复路径拼接+中文路径兼容）"""
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = [str(p) for p in file_paths]  # 确保是字符串路径
        self.labels = labels
        self.transform = transform
        self.img_size = IMG_SIZE_RESNET
        self.valid_indices = self._filter_valid_files()
        print(f"📌 数据集有效文件数：{len(self.valid_indices)}/{len(file_paths)}")

    def _filter_valid_files(self):
        """预过滤有效文件"""
        valid_indices = []
        for idx, path in enumerate(self.file_paths):
            # 检查文件是否存在
            if not os.path.exists(path):
                print(f"⚠️ 跳过不存在文件：{path}")
                continue
            # 检查文件大小
            if os.path.getsize(path) < 1024:
                print(f"⚠️ 跳过过小文件：{path}")
                continue
            # 检查后缀
            ext = os.path.splitext(path)[1].lower()
            if ext not in ['.jpg', '.png', '.jpeg']:
                print(f"⚠️ 跳过不支持格式：{path}")
                continue
            valid_indices.append(idx)
        return valid_indices

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        """中文路径读取+标签类型修复"""
        original_idx = self.valid_indices[idx]
        img_path = self.file_paths[original_idx]
        label = self.labels[original_idx]

        try:
            # 中文路径读取
            stream = np.fromfile(img_path, dtype=np.uint8)
            image = cv2.imdecode(stream, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise Exception("图像解码失败")

            # 灰度转3通道+调整尺寸
            image = np.stack((image,) * 3, axis=-1)
            image = cv2.resize(image, self.img_size, interpolation=cv2.INTER_AREA)
            image = transforms.ToPILImage()(image)

            # 数据增强/标准化
            if self.transform:
                image = self.transform(image)

            # 标签转为Long类型
            label_tensor = torch.tensor(label, dtype=torch.long)
            return image, label_tensor

        except Exception as e:
            print(f"❌ 读取图像失败 {img_path}：{e}")
            # 占位符
            placeholder = torch.zeros(3, self.img_size[0], self.img_size[1])
            placeholder_label = torch.tensor(0, dtype=torch.long)
            return placeholder, placeholder_label

def get_data_paths(data_dir=None):
    """获取数据路径（修复路径拼接，全用os.path.join）"""
    # 兼容外部传入的data_dir
    if data_dir is None:
        data_dir = DATA_RAW_DIR

    # 关键修复：用os.path.join代替/拼接路径
    normal_dir = os.path.join(data_dir, "normal")
    tb_dir = os.path.join(data_dir, "tuberculosis")

    # 检查目录是否存在
    if not os.path.exists(normal_dir):
        raise FileNotFoundError(f"正常样本目录不存在：{normal_dir}")
    if not os.path.exists(tb_dir):
        raise FileNotFoundError(f"结核样本目录不存在：{tb_dir}")

    # 遍历文件（兼容Path对象和字符串路径）
    normal_files = []
    for f in os.listdir(normal_dir):
        if f.lower().endswith(('.jpg', '.png')) and f.startswith('X0_'):
            normal_files.append(os.path.join(normal_dir, f))

    tb_files = []
    for f in os.listdir(tb_dir):
        if f.lower().endswith(('.jpg', '.png')) and f.startswith('X1_'):
            tb_files.append(os.path.join(tb_dir, f))

    if not normal_files or not tb_files:
        raise ValueError("数据集为空！请检查X0_001/X1_001命名规则")

    file_paths = normal_files + tb_files
    labels = [0]*len(normal_files) + [1]*len(tb_files)
    return np.array(file_paths), np.array(labels)

def create_kfold_data_loaders(data_dir=None, batch_size=BATCH_SIZE):
    """
    创建10折交叉验证的数据加载器
    返回：测试集加载器 + 10折交叉验证的迭代器（每折包含训练/验证加载器）
    """
    # 1. 获取全量数据路径和标签
    file_paths, labels = get_data_paths(data_dir)

    # 2. 先划分出独立的测试集（20%），剩余80%做10折交叉验证
    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        file_paths, labels, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=labels
    )

    # 3. 定义10折分层交叉验证器（保持类别分布均衡）
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # 4. 定义数据变换（训练集增强，验证/测试集仅标准化）
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),
        transforms.Resize(IMG_SIZE_RESNET),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE_RESNET),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 5. 创建测试集加载器
    test_dataset = ChestXRayDataset(test_paths, test_labels, transform=val_test_transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # 6. 生成10折交叉验证的训练/验证加载器迭代器
    def kfold_loader_generator():
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(train_val_paths, train_val_labels)):
            print(f"\n========== 第 {fold_idx+1}/{N_FOLDS} 折 ==========")

            # 按折划分数据
            fold_train_paths = train_val_paths[train_idx]
            fold_train_labels = train_val_labels[train_idx]
            fold_val_paths = train_val_paths[val_idx]
            fold_val_labels = train_val_labels[val_idx]

            # 创建数据集
            fold_train_dataset = ChestXRayDataset(fold_train_paths, fold_train_labels, transform=train_transform)
            fold_val_dataset = ChestXRayDataset(fold_val_paths, fold_val_labels, transform=val_test_transform)

            # 创建加载器
            fold_train_loader = DataLoader(fold_train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
            fold_val_loader = DataLoader(fold_val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

            yield fold_idx, fold_train_loader, fold_val_loader, fold_train_dataset, fold_val_dataset

    return test_loader, test_dataset, kfold_loader_generator()