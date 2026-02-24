# models.py
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
import joblib
import os

class ClassificationModels:
    def __init__(self):
        """初始化所有分类模型"""
        self.models = {
            '随机森林': {
                'model': RandomForestClassifier(n_estimators=100, random_state=42),
                'description': '集成学习，适合处理高维数据，不易过拟合',
                'best_for': '大数据集，特征多的数据',
                'category': 'ensemble'
            },
            '支持向量机': {
                'model': SVC(kernel='rbf', probability=True, random_state=42),
                'description': '通过核函数映射到高维空间，适合小数据集',
                'best_for': '小数据集，边界复杂的数据',
                'category': 'svm'
            },
            'K近邻': {
                'model': KNeighborsClassifier(n_neighbors=5),
                'description': '基于距离的简单算法，适合低维数据',
                'best_for': '数据分布有明显聚类特征',
                'category': 'lazy'
            },
            '决策树': {
                'model': DecisionTreeClassifier(max_depth=5, random_state=42),
                'description': '树形结构，可解释性强',
                'best_for': '需要解释模型决策过程的情况',
                'category': 'tree'
            },
            '朴素贝叶斯': {
                'model': GaussianNB(),
                'description': '基于概率论，计算速度快',
                'best_for': '高维数据，文本分类',
                'category': 'bayes'
            },
            '逻辑回归': {
                'model': LogisticRegression(max_iter=1000, random_state=42),
                'description': '线性模型，输出概率',
                'best_for': '线性可分的数据',
                'category': 'linear'
            },
            '梯度提升': {
                'model': GradientBoostingClassifier(n_estimators=100, random_state=42),
                'description': 'Boosting集成方法，精度高',
                'best_for': '追求最高准确率的情况',
                'category': 'ensemble'
            }
        }
        self.trained_models = {}  # 保存训练好的模型
        self.model_performances = {}  # 保存模型性能
        
    def get_model(self, name):
        """根据名称获取模型"""
        if name in self.models:
            return self.models[name]['model']
        return None
    
    def get_model_info(self, name):
        """获取模型信息"""
        if name in self.models:
            return {
                'name': name,
                'description': self.models[name]['description'],
                'best_for': self.models[name]['best_for'],
                'category': self.models[name]['category']
            }
        return None
    
    def get_all_models(self):
        """获取所有模型信息"""
        return [
            {
                'name': name,
                'description': info['description'],
                'best_for': info['best_for'],
                'category': info['category']
            }
            for name, info in self.models.items()
        ]
    
    def get_models_by_category(self, category):
        """按类别获取模型"""
        return [
            {
                'name': name,
                'description': info['description']
            }
            for name, info in self.models.items()
            if info['category'] == category
        ]
    
    def train_model(self, name, X_train, y_train):
        """训练指定模型"""
        if name not in self.models:
            return {'success': False, 'message': f'模型 {name} 不存在'}
        
        try:
            model = self.models[name]['model']
            model.fit(X_train, y_train)
            
            # 保存训练好的模型
            self.trained_models[name] = model
            
            return {
                'success': True,
                'message': f'{name} 训练成功',
                'model_params': str(model.get_params())
            }
        except Exception as e:
            return {
                'success': False,
                'message': f'训练失败: {str(e)}'
            }
    
    def predict(self, name, X_test):
        """使用训练好的模型进行预测"""
        if name not in self.trained_models:
            return {'success': False, 'message': f'模型 {name} 未训练'}
        
        try:
            model = self.trained_models[name]
            predictions = model.predict(X_test)
            probabilities = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
            
            return {
                'success': True,
                'predictions': predictions.tolist(),
                'probabilities': probabilities.tolist() if probabilities is not None else None
            }
        except Exception as e:
            return {
                'success': False,
                'message': f'预测失败: {str(e)}'
            }
    
    def save_model(self, name, filepath='saved_models'):
        """保存训练好的模型"""
        if name not in self.trained_models:
            return {'success': False, 'message': f'模型 {name} 未训练'}
        
        os.makedirs(filepath, exist_ok=True)
        filename = f"{filepath}/{name}.joblib"
        joblib.dump(self.trained_models[name], filename)
        
        return {'success': True, 'message': f'模型已保存到 {filename}', 'filename': filename}
    
    def load_model(self, name, filename):
        """加载训练好的模型"""
        try:
            model = joblib.load(filename)
            self.trained_models[name] = model
            return {'success': True, 'message': f'模型 {name} 加载成功'}
        except Exception as e:
            return {'success': False, 'message': f'加载失败: {str(e)}'}
    
    def record_performance(self, name, metrics):
        """记录模型性能"""
        self.model_performances[name] = metrics
        
    def get_best_model(self, metric='accuracy'):
        """获取性能最好的模型"""
        if not self.model_performances:
            return None
        
        best_model = max(self.model_performances.items(), 
                        key=lambda x: x[1].get(metric, 0))
        return {
            'name': best_model[0],
            'metrics': best_model[1]
        }