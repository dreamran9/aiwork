# 智能分类算法筛选器 MCP Server

## 📝 项目简介
这是一个基于 Flask 和 scikit-learn 的智能分类算法筛选系统。它能自动分析数据集特征，智能推荐最适合的分类算法，并提供一键训练、对比和预测功能。

## ✨ 功能特点
- **7种分类算法**：随机森林、SVM、K近邻、决策树、朴素贝叶斯、逻辑回归、梯度提升
- **智能推荐**：基于数据特征（样本数、特征数、类别平衡）自动推荐算法
- **数据分析**：自动检测缺失值、类别分布、特征相关性
- **模型对比**：多模型性能对比，可视化展示
- **Web界面**：友好的操作界面，无需编写代码

## 🛠️ 技术栈
- Python 3.9
- Flask (Web框架)
- scikit-learn (机器学习)
- pandas/numpy (数据处理)
- matplotlib/seaborn (可视化)

## 🚀 快速开始(本人用的anaconda)

### 1. 打开终端（CMD或PowerShell）

### 2. 进入项目目录
cd C:\My_p_Code\aiwork

### 3. 创建并激活虚拟环境
conda create -n ai_agent python=3.9 -y
conda activate ai_agent

### 4. 安装依赖（使用清华源加速）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

### 5. 启动服务器
python app.py

### 6. 打开浏览器访问
http://127.0.0.1:5000