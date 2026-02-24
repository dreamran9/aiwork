# download_datasets.py
import pandas as pd
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
import os

# 创建datasets文件夹
os.makedirs('datasets', exist_ok=True)

print("="*50)
print("开始下载测试数据集")
print("="*50)

# 1. 鸢尾花数据集（3分类）
iris = load_iris()
iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)
iris_df['target'] = iris.target
# 添加目标名称映射
target_names = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
iris_df['target_name'] = iris_df['target'].map(target_names)
iris_df.to_csv('datasets/iris.csv', index=False)
print(f"✅ 鸢尾花数据集: {iris_df.shape[0]}样本, {iris_df.shape[1]-2}特征, 3类别")
print(f"   保存位置: datasets/iris.csv")

# 2. 葡萄酒数据集（3分类）
wine = load_wine()
wine_df = pd.DataFrame(wine.data, columns=wine.feature_names)
wine_df['target'] = wine.target
wine_target_names = {0: 'class_0', 1: 'class_1', 2: 'class_2'}
wine_df['target_name'] = wine_df['target'].map(wine_target_names)
wine_df.to_csv('datasets/wine.csv', index=False)
print(f"✅ 葡萄酒数据集: {wine_df.shape[0]}样本, {wine_df.shape[1]-2}特征, 3类别")
print(f"   保存位置: datasets/wine.csv")

# 3. 乳腺癌数据集（2分类）
cancer = load_breast_cancer()
cancer_df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
cancer_df['target'] = cancer.target
cancer_target_names = {0: 'malignant', 1: 'benign'}
cancer_df['target_name'] = cancer_df['target'].map(cancer_target_names)
cancer_df.to_csv('datasets/breast_cancer.csv', index=False)
print(f"✅ 乳腺癌数据集: {cancer_df.shape[0]}样本, {cancer_df.shape[1]-2}特征, 2类别")
print(f"   保存位置: datasets/breast_cancer.csv")

# 4. 创建一个合成数据集（用于测试）
from sklearn.datasets import make_classification
X, y = make_classification(n_samples=1000, n_features=10, n_classes=3, 
                           n_informative=8, random_state=42)
synthetic_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(10)])
synthetic_df['target'] = y
synthetic_df.to_csv('datasets/synthetic.csv', index=False)
print(f"✅ 合成数据集: {synthetic_df.shape[0]}样本, {synthetic_df.shape[1]-1}特征, 3类别")
print(f"   保存位置: datasets/synthetic.csv")

print("\n" + "="*50)
print("所有数据集下载完成！")
print("="*50)

# 显示文件列表
print("\n📁 datasets 文件夹内容：")
for file in os.listdir('datasets'):
    if file.endswith('.csv'):
        size = os.path.getsize(f'datasets/{file}') / 1024  # KB
        print(f"   📄 {file}: {size:.1f} KB")

# 在 download_datasets.py 末尾添加
from sklearn.datasets import make_classification

# 创建一个更难的数据集（有噪声）
X, y = make_classification(
    n_samples=1000, 
    n_features=20, 
    n_informative=10, 
    n_redundant=5,
    n_classes=3,
    flip_y=0.05,  # 添加5%的噪声
    random_state=42
)

hard_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
hard_df['target'] = y
hard_df.to_csv('datasets/hard_classification.csv', index=False)
print("✅ 创建了复杂数据集: hard_classification.csv")