# utils.py
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 解决GUI backend问题
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import json
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report,
                           roc_curve, auc)
from sklearn.model_selection import learning_curve
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    """模型评估工具类"""
    
    @staticmethod
    def evaluate_model(y_true, y_pred, y_prob=None, average='weighted'):
        """评估模型性能"""
        metrics = {
            '准确率': float(accuracy_score(y_true, y_pred)),
            '精确率': float(precision_score(y_true, y_pred, average=average, zero_division=0)),
            '召回率': float(recall_score(y_true, y_pred, average=average, zero_division=0)),
            'F1分数': float(f1_score(y_true, y_pred, average=average, zero_division=0))
        }
        
        # 如果是二分类且有概率，计算AUC
        if y_prob is not None and len(np.unique(y_true)) == 2:
            try:
                from sklearn.metrics import roc_auc_score
                if y_prob.shape[1] == 2:
                    auc_score = roc_auc_score(y_true, y_prob[:, 1])
                else:
                    auc_score = roc_auc_score(y_true, y_prob)
                metrics['AUC'] = float(auc_score)
            except:
                pass
        
        return metrics
    
    @staticmethod
    def get_classification_report(y_true, y_pred, target_names=None):
        """获取详细的分类报告"""
        report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
        return report
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, labels=None, title='混淆矩阵'):
        """绘制混淆矩阵并返回base64编码的图像"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=labels, yticklabels=labels)
        plt.title(title)
        plt.ylabel('真实标签')
        plt.xlabel('预测标签')
        plt.tight_layout()
        
        # 将图像转换为base64
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        image_png = buffer.getvalue()
        buffer.close()
        plt.close()
        
        return base64.b64encode(image_png).decode()
    
    @staticmethod
    def plot_feature_importance(model, feature_names, title='特征重要性', top_n=15):
        """绘制特征重要性（如果模型支持）"""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1][:top_n]
            
            plt.figure(figsize=(10, 6))
            plt.title(title)
            plt.bar(range(len(indices)), importances[indices])
            plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
            plt.xlabel('特征')
            plt.ylabel('重要性')
            plt.tight_layout()
            
            # 转换为base64
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            image_png = buffer.getvalue()
            buffer.close()
            plt.close()
            
            return base64.b64encode(image_png).decode()
        elif hasattr(model, 'coef_'):
            # 线性模型的系数
            coef = model.coef_
            if len(coef.shape) > 1:
                coef = np.mean(np.abs(coef), axis=0)
            else:
                coef = np.abs(coef)
            indices = np.argsort(coef)[::-1][:top_n]
            
            plt.figure(figsize=(10, 6))
            plt.title(title + ' (系数绝对值)')
            plt.bar(range(len(indices)), coef[indices])
            plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
            plt.xlabel('特征')
            plt.ylabel('系数绝对值')
            plt.tight_layout()
            
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            image_png = buffer.getvalue()
            buffer.close()
            plt.close()
            
            return base64.b64encode(image_png).decode()
        return None
    
    @staticmethod
    def plot_roc_curve(y_true, y_prob, title='ROC曲线'):
        """绘制ROC曲线（二分类）"""
        if len(np.unique(y_true)) != 2:
            return None
        
        fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1] if y_prob.shape[1] == 2 else y_prob)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC曲线 (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='随机猜测')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('假阳性率 (FPR)')
        plt.ylabel('真阳性率 (TPR)')
        plt.title(title)
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        image_png = buffer.getvalue()
        buffer.close()
        plt.close()
        
        return base64.b64encode(image_png).decode()
    
    @staticmethod
    def plot_learning_curve(estimator, X, y, title='学习曲线', cv=5, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5)):
        """绘制学习曲线"""
        plt.figure(figsize=(10, 6))
        plt.title(title)
        plt.xlabel("训练样本数")
        plt.ylabel("得分")
        
        train_sizes, train_scores, test_scores = learning_curve(
            estimator, X, y, cv=cv, n_jobs=n_jobs, train_sizes=train_sizes,
            scoring='accuracy'
        )
        
        train_scores_mean = np.mean(train_scores, axis=1)
        train_scores_std = np.std(train_scores, axis=1)
        test_scores_mean = np.mean(test_scores, axis=1)
        test_scores_std = np.std(test_scores, axis=1)
        
        plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                         train_scores_mean + train_scores_std, alpha=0.1, color="r")
        plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                         test_scores_mean + test_scores_std, alpha=0.1, color="g")
        plt.plot(train_sizes, train_scores_mean, 'o-', color="r", label="训练集得分")
        plt.plot(train_sizes, test_scores_mean, 'o-', color="g", label="交叉验证得分")
        
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        image_png = buffer.getvalue()
        buffer.close()
        plt.close()
        
        return base64.b64encode(image_png).decode()


class DataProcessor:
    """数据处理工具类"""
    
    @staticmethod
    def load_data(file):
        """加载上传的文件"""
        try:
            filename = file.filename.lower()
            if filename.endswith('.csv'):
                df = pd.read_csv(file)
            elif filename.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(file)
            else:
                return {'success': False, 'message': '不支持的文件格式，请上传CSV或Excel文件'}
            
            return {
                'success': True,
                'data': df,
                'columns': df.columns.tolist(),
                'shape': df.shape,
                'filename': file.filename
            }
        except Exception as e:
            return {'success': False, 'message': f'文件读取失败: {str(e)}'}
    
    @staticmethod
    def preprocess_data(df, target_column):
        """数据预处理"""
        try:
            # 分离特征和目标
            X = df.drop(columns=[target_column])
            y = df[target_column]
            
            # 记录原始信息
            original_info = {
                'shape': df.shape,
                'missing_before': df.isnull().sum().sum()
            }
            
            # 处理缺失值
            for col in X.columns:
                if X[col].dtype in ['float64', 'int64']:
                    # 数值型用均值填充
                    X[col].fillna(X[col].mean(), inplace=True)
                else:
                    # 类别型用众数填充
                    X[col].fillna(X[col].mode()[0] if len(X[col].mode()) > 0 else 'Unknown', inplace=True)
            
            # 编码分类变量
            categorical_cols = X.select_dtypes(include=['object']).columns
            if len(categorical_cols) > 0:
                X = pd.get_dummies(X, columns=categorical_cols)
            
            # 处理目标变量（如果是字符串）
            label_encoder = None
            if y.dtype == 'object':
                from sklearn.preprocessing import LabelEncoder
                label_encoder = LabelEncoder()
                y = label_encoder.fit_transform(y)
            
            return {
                'success': True,
                'X': X,
                'y': y,
                'feature_names': X.columns.tolist(),
                'label_encoder': label_encoder,
                'original_info': original_info,
                'missing_after': X.isnull().sum().sum()
            }
        except Exception as e:
            return {'success': False, 'message': f'预处理失败: {str(e)}'}
    
    @staticmethod
    def get_data_preview(df, rows=5):
        """获取数据预览"""
        return {
            'head': df.head(rows).to_dict('records'),
            'info': {
                'dtypes': df.dtypes.astype(str).to_dict(),
                'missing': df.isnull().sum().to_dict(),
                'describe': df.describe().to_dict() if len(df.select_dtypes(include=[np.number]).columns) > 0 else {}
            }
        }


class ResponseFormatter:
    """响应格式化工具类"""
    
    @staticmethod
    def success(data=None, message="操作成功"):
        return {
            'status': 'success',
            'message': message,
            'data': data
        }
    
    @staticmethod
    def error(message="操作失败", code=400, details=None):
        response = {
            'status': 'error',
            'message': message,
            'code': code
        }
        if details:
            response['details'] = details
        return response
    
    @staticmethod
    def warning(message="操作完成但有警告", data=None, warnings=None):
        response = {
            'status': 'warning',
            'message': message,
            'data': data
        }
        if warnings:
            response['warnings'] = warnings
        return response


class ModelComparator:
    """模型比较工具类"""
    
    @staticmethod
    def compare_models(models_results, metric='accuracy'):
        """比较多个模型的性能"""
        comparison = []
        for name, results in models_results.items():
            if metric in results:
                comparison.append({
                    'model': name,
                    'score': results[metric],
                    'all_metrics': results
                })
        
        # 按分数排序
        comparison.sort(key=lambda x: x['score'], reverse=True)
        return comparison
    
    @staticmethod
    def plot_comparison(models_results, metric='准确率', title='模型性能对比'):
        """绘制模型对比图"""
        model_names = list(models_results.keys())
        scores = [results.get(metric, 0) for results in models_results.values()]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(model_names, scores, color='skyblue')
        plt.title(title)
        plt.xlabel('模型')
        plt.ylabel(metric)
        plt.xticks(rotation=45, ha='right')
        
        # 在柱子上添加数值
        for bar, score in zip(bars, scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        image_png = buffer.getvalue()
        buffer.close()
        plt.close()
        
        return base64.b64encode(image_png).decode()