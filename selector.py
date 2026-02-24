# selector.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class ModelSelector:
    def __init__(self, data, target_column=None):
        """
        初始化数据选择器
        
        参数:
        data: DataFrame或文件路径
        target_column: 目标列名，如果为None则默认最后一列
        """
        # 加载数据
        if isinstance(data, str):
            self.data = pd.read_csv(data)
        else:
            self.data = data.copy()
        
        # 确定目标列
        if target_column:
            self.target_column = target_column
        else:
            self.target_column = self.data.columns[-1]
        
        # 分离特征和目标
        self.X = self.data.drop(columns=[self.target_column])
        self.y = self.data[self.target_column]
        
        # 处理目标变量（如果是字符串，进行编码）
        self.label_encoder = None
        if self.y.dtype == 'object':
            self.label_encoder = LabelEncoder()
            self.y = self.label_encoder.fit_transform(self.y)
        
        # 特征处理
        self.feature_names = self.X.columns.tolist()
        self.n_features = len(self.feature_names)
        self.n_samples = len(self.X)
        
        # 分析数据特征
        self.features = self._analyze_features()
        
    def _analyze_features(self):
        """详细分析数据特征"""
        features = {
            '样本数量': self.n_samples,
            '特征数量': self.n_features,
            '类别数量': len(np.unique(self.y)),
            '数据类型': {},
            '缺失值统计': {},
            '数据分布': {},
            '类别平衡': self._check_class_balance(),
            '特征相关性': self._check_feature_correlation()
        }
        
        # 分析每个特征
        for col in self.feature_names:
            dtype = str(self.X[col].dtype)
            features['数据类型'][col] = dtype
            
            # 统计缺失值
            missing = self.X[col].isnull().sum()
            features['缺失值统计'][col] = int(missing)
            
            # 数据分布（对于数值型）
            if 'float' in dtype or 'int' in dtype:
                features['数据分布'][col] = {
                    '均值': float(self.X[col].mean()) if not pd.isna(self.X[col].mean()) else 0,
                    '标准差': float(self.X[col].std()) if not pd.isna(self.X[col].std()) else 0,
                    '最小值': float(self.X[col].min()) if not pd.isna(self.X[col].min()) else 0,
                    '最大值': float(self.X[col].max()) if not pd.isna(self.X[col].max()) else 0
                }
        
        # 总体统计
        features['总缺失值'] = sum(features['缺失值统计'].values())
        features['缺失值比例'] = features['总缺失值'] / (self.n_samples * self.n_features) if self.n_samples * self.n_features > 0 else 0
        
        return features
    
    def _check_class_balance(self):
        """检查类别平衡情况"""
        class_counts = pd.Series(self.y).value_counts()
        max_count = class_counts.max()
        min_count = class_counts.min()
        
        imbalance_ratio = min_count / max_count if max_count > 0 else 0
        
        if imbalance_ratio > 0.8:
            level = '非常平衡'
        elif imbalance_ratio > 0.5:
            level = '基本平衡'
        elif imbalance_ratio > 0.2:
            level = '不平衡'
        else:
            level = '严重不平衡'
        
        return {
            '比例': float(imbalance_ratio),
            '级别': level,
            '各类别数量': class_counts.to_dict()
        }
    
    def _check_feature_correlation(self):
        """检查特征相关性"""
        # 只计算数值型特征
        numeric_cols = self.X.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:
            return {'最高相关性': 0, '平均相关性': 0, '级别': '低'}
        
        corr_matrix = self.X[numeric_cols].corr()
        # 去除对角线
        np.fill_diagonal(corr_matrix.values, 0)
        max_corr = abs(corr_matrix).max().max()
        mean_corr = abs(corr_matrix).mean().mean()
        
        if max_corr > 0.8:
            level = '高'
        elif max_corr > 0.5:
            level = '中'
        else:
            level = '低'
        
        return {
            '最高相关性': float(max_corr) if not pd.isna(max_corr) else 0,
            '平均相关性': float(mean_corr) if not pd.isna(mean_corr) else 0,
            '级别': level
        }
    
    def recommend_models(self):
        """
        根据数据特征智能推荐模型
        返回推荐列表和理由
        """
        recommendations = []
        
        n_samples = self.features['样本数量']
        n_features = self.features['特征数量']
        n_classes = self.features['类别数量']
        imbalance = self.features['类别平衡']['级别']
        correlation = self.features['特征相关性']['级别']
        
        # ========== 基于样本数量推荐 ==========
        if n_samples < 100:
            recommendations.append({
                'name': '朴素贝叶斯',
                'reason': '小数据集效果好，计算快，不易过拟合',
                'priority': '高',
                'score': 95
            })
            recommendations.append({
                'name': '决策树',
                'reason': '小数据集可解释性强，可限制深度防止过拟合',
                'priority': '中',
                'score': 85
            })
        elif n_samples < 1000:
            recommendations.append({
                'name': '支持向量机',
                'reason': '中等数据集表现稳定，核函数能处理复杂边界',
                'priority': '高',
                'score': 92
            })
            recommendations.append({
                'name': 'K近邻',
                'reason': '适合中等规模数据，无需训练',
                'priority': '中',
                'score': 82
            })
        else:
            recommendations.append({
                'name': '随机森林',
                'reason': '大数据集效果好，抗过拟合，能处理高维特征',
                'priority': '高',
                'score': 96
            })
            recommendations.append({
                'name': '梯度提升',
                'reason': '大数据集精度高，Boosting方法提升性能',
                'priority': '高',
                'score': 94
            })
        
        # ========== 基于特征数量推荐 ==========
        if n_features > 20:
            recommendations.append({
                'name': '随机森林',
                'reason': '高维数据特征选择能力强，能处理冗余特征',
                'priority': '高',
                'score': 95
            })
        elif n_features < 5:
            recommendations.append({
                'name': '逻辑回归',
                'reason': '低维数据解释性强，模型简单直观',
                'priority': '中',
                'score': 88
            })
        
        # ========== 基于类别平衡推荐 ==========
        if imbalance in ['不平衡', '严重不平衡']:
            recommendations.append({
                'name': '随机森林',
                'reason': '能处理不平衡数据（可调整类别权重）',
                'priority': '高',
                'score': 90
            })
        
        # ========== 基于特征相关性推荐 ==========
        if correlation == '高':
            recommendations.append({
                'name': '随机森林',
                'reason': '能处理高度相关的特征，自动选择重要特征',
                'priority': '高',
                'score': 92
            })
            recommendations.append({
                'name': '梯度提升',
                'reason': '对相关特征鲁棒性好',
                'priority': '中',
                'score': 88
            })
        
        # ========== 基于类别数量推荐 ==========
        if n_classes > 5:
            recommendations.append({
                'name': '随机森林',
                'reason': '多分类问题效果好',
                'priority': '高',
                'score': 93
            })
        elif n_classes == 2:
            recommendations.append({
                'name': '逻辑回归',
                'reason': '二分类问题的经典算法',
                'priority': '中',
                'score': 89
            })
        
        # 去重并合并分数
        model_scores = {}
        for rec in recommendations:
            name = rec['name']
            if name not in model_scores:
                model_scores[name] = {
                    'reasons': [],
                    'total_score': 0,
                    'count': 0,
                    'priority': rec['priority']
                }
            model_scores[name]['reasons'].append(rec['reason'])
            model_scores[name]['total_score'] += rec['score']
            model_scores[name]['count'] += 1
        
        # 计算平均分
        final_recommendations = []
        for name, info in model_scores.items():
            avg_score = info['total_score'] / info['count']
            final_recommendations.append({
                'name': name,
                'avg_score': round(avg_score, 1),
                'reasons': info['reasons'],
                'priority': info['priority']
            })
        
        # 按分数排序
        final_recommendations.sort(key=lambda x: x['avg_score'], reverse=True)
        
        return final_recommendations
    
    def split_data(self, test_size=0.2, random_state=42):
        """划分训练集和测试集"""
        return train_test_split(
            self.X, self.y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=self.y if self.features['类别数量'] > 1 else None
        )
    
    def preprocess_features(self, X_train, X_test):
        """特征预处理（标准化）"""
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, scaler
    
    def get_data_summary(self):
        """获取数据摘要信息"""
        return {
            '基本信息': {
                '样本数': self.features['样本数量'],
                '特征数': self.features['特征数量'],
                '类别数': self.features['类别数量'],
                '特征名称': self.feature_names[:5] + (['...'] if len(self.feature_names) > 5 else [])
            },
            '类别平衡': self.features['类别平衡'],
            '特征相关性': self.features['特征相关性'],
            '缺失值': {
                '总数': int(self.features['总缺失值']),
                '比例': f"{self.features['缺失值比例']:.2%}"
            },
            '推荐模型': self.recommend_models()
        }
    
    def quick_evaluate(self, models_dict, cv=5):
        """快速评估多个模型的交叉验证分数"""
        from sklearn.model_selection import cross_val_score
        
        results = {}
        X_scaled = StandardScaler().fit_transform(self.X)
        
        for name, model_info in models_dict.items():
            try:
                model = model_info['model']
                scores = cross_val_score(model, X_scaled, self.y, cv=min(cv, self.n_samples//10), scoring='accuracy')
                results[name] = {
                    'mean_accuracy': scores.mean(),
                    'std_accuracy': scores.std(),
                    'scores': scores.tolist()
                }
            except Exception as e:
                results[name] = {
                    'error': str(e)
                }
        
        return results