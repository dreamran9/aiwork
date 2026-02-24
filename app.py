# app.py
from flask import Flask, request, jsonify, render_template, send_file
import pandas as pd
import numpy as np
import json
import os
from werkzeug.utils import secure_filename
import time

from models import ClassificationModels
from selector import ModelSelector
from utils import ModelEvaluator, DataProcessor, ResponseFormatter, ModelComparator

app = Flask(__name__)

# 配置文件
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'csv', 'xlsx', 'xls'}

# 确保上传文件夹存在
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('saved_models', exist_ok=True)

# 全局变量
model_library = ClassificationModels()
current_data = None
current_selector = None
current_split = None
current_scaler = None
training_results = {}

def allowed_file(filename):
    """检查文件格式是否允许"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

# ============ MCP Server 接口 ============

@app.route('/tools/analyze_data', methods=['POST'])
def analyze_data():
    """工具1：分析上传的数据集"""
    try:
        # 检查是否有文件
        if 'file' not in request.files:
            return jsonify(ResponseFormatter.error('没有上传文件'))
        
        file = request.files['file']
        if file.filename == '':
            return jsonify(ResponseFormatter.error('没有选择文件'))
        
        if not allowed_file(file.filename):
            return jsonify(ResponseFormatter.error('不支持的文件格式，请上传CSV或Excel文件'))
        
        # 保存文件
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # 获取目标列（如果有）
        target_column = request.form.get('target_column')
        
        # 加载数据
        global current_data, current_selector
        current_selector = ModelSelector(filepath, target_column)
        current_data = current_selector.data
        
        # 获取数据分析结果
        data_summary = current_selector.get_data_summary()
        
        # 获取数据预览
        preview = DataProcessor.get_data_preview(current_data)
        
        return jsonify(ResponseFormatter.success({
            'data_summary': data_summary,
            'preview': preview,
            'filename': filename,
            'columns': current_data.columns.tolist()
        }, '数据分析完成'))
        
    except Exception as e:
        return jsonify(ResponseFormatter.error(f'分析失败: {str(e)}'))

@app.route('/tools/recommend_models', methods=['GET'])
def recommend_models():
    """工具2：获取模型推荐"""
    global current_selector
    if current_selector is None:
        return jsonify(ResponseFormatter.error('请先上传数据'))
    
    try:
        recommendations = current_selector.recommend_models()
        return jsonify(ResponseFormatter.success({
            'recommendations': recommendations,
            'total_models': len(recommendations)
        }, '模型推荐完成'))
    except Exception as e:
        return jsonify(ResponseFormatter.error(f'推荐失败: {str(e)}'))

@app.route('/tools/train_model', methods=['POST'])
def train_model():
    """工具3：训练指定模型"""
    global current_selector, current_split, current_scaler, training_results
    
    if current_selector is None:
        return jsonify(ResponseFormatter.error('请先上传数据'))
    
    try:
        data = request.get_json()
        model_name = data.get('model_name')
        test_size = float(data.get('test_size', 0.2))
        
        if not model_name:
            return jsonify(ResponseFormatter.error('请指定模型名称'))
        
        # 划分数据集
        X_train, X_test, y_train, y_test = current_selector.split_data(test_size=test_size)
        current_split = (X_train, X_test, y_train, y_test)
        
        # 特征预处理
        X_train_scaled, X_test_scaled, scaler = current_selector.preprocess_features(X_train, X_test)
        current_scaler = scaler
        
        # 训练模型
        result = model_library.train_model(model_name, X_train_scaled, y_train)
        
        if not result['success']:
            return jsonify(ResponseFormatter.error(result['message']))
        
        # 预测
        pred_result = model_library.predict(model_name, X_test_scaled)
        
        if not pred_result['success']:
            return jsonify(ResponseFormatter.error(pred_result['message']))
        
        # 评估模型
        y_pred = pred_result['predictions']
        y_prob = pred_result.get('probabilities')
        
        metrics = ModelEvaluator.evaluate_model(y_test, y_pred, y_prob)
        
        # 记录性能
        model_library.record_performance(model_name, metrics)
        
        # 保存训练结果到全局变量
        training_results[model_name] = {
            'metrics': metrics,
            'test_size': test_size,
            'timestamp': time.time()
        }
        
        # 调试信息
        print(f"✅ 模型 {model_name} 训练完成")
        print(f"   metrics: {metrics}")
        print(f"   training_results: {list(training_results.keys())}")
        
        return jsonify(ResponseFormatter.success({
            'model_name': model_name,
            'metrics': metrics,
            'message': result['message'],
            'all_trained_models': list(training_results.keys())
        }, f'{model_name}训练完成'))
        
    except Exception as e:
        print(f"❌ 训练失败: {str(e)}")
        return jsonify(ResponseFormatter.error(f'训练失败: {str(e)}'))

@app.route('/tools/compare_models', methods=['GET'])
def compare_models():
    """工具4：比较已训练模型"""
    global training_results, model_library
    
    # 调试信息
    print("\n" + "="*50)
    print("开始模型对比")
    print(f"training_results: {training_results}")
    print(f"model_performances: {model_library.model_performances}")
    print("="*50)
    
    # 合并所有训练结果
    all_results = {}
    
    # 从 training_results 获取
    for model_name, data in training_results.items():
        all_results[model_name] = data['metrics']
        print(f"从 training_results 添加: {model_name} -> {data['metrics']}")
    
    # 从 model_performances 获取
    for model_name, metrics in model_library.model_performances.items():
        if model_name not in all_results:
            all_results[model_name] = metrics
            print(f"从 model_performances 添加: {model_name} -> {metrics}")
    
    if not all_results:
        print("❌ 没有找到任何训练好的模型")
        return jsonify(ResponseFormatter.error('还没有训练好的模型'))
    
    try:
        comparator = ModelComparator()
        
        # 获取对比图
        plot_data = comparator.plot_comparison(all_results)
        
        # 获取排名
        ranking = comparator.compare_models(all_results)
        
        print(f"✅ 对比完成，共 {len(ranking)} 个模型")
        print(f"排名: {[r['model'] for r in ranking]}")
        
        return jsonify(ResponseFormatter.success({
            'ranking': ranking,
            'plot': plot_data,
            'total_models': len(ranking),
            'all_models': list(all_results.keys())
        }, '模型对比完成'))
        
    except Exception as e:
        print(f"❌ 对比失败: {str(e)}")
        return jsonify(ResponseFormatter.error(f'对比失败: {str(e)}'))

@app.route('/tools/predict', methods=['POST'])
def predict():
    """工具5：使用训练好的模型进行预测"""
    try:
        data = request.get_json()
        model_name = data.get('model_name')
        input_data = data.get('data')
        
        if not model_name:
            return jsonify(ResponseFormatter.error('请指定模型名称'))
        
        if not input_data:
            return jsonify(ResponseFormatter.error('请提供预测数据'))
        
        # 转换输入数据
        df = pd.DataFrame([input_data])
        
        # 预处理（需要和训练时一样）
        if current_scaler:
            df_scaled = current_scaler.transform(df)
        else:
            df_scaled = df
        
        # 预测
        pred_result = model_library.predict(model_name, df_scaled)
        
        if not pred_result['success']:
            return jsonify(ResponseFormatter.error(pred_result['message']))
        
        return jsonify(ResponseFormatter.success({
            'model_name': model_name,
            'predictions': pred_result['predictions'],
            'probabilities': pred_result.get('probabilities')
        }, '预测完成'))
        
    except Exception as e:
        return jsonify(ResponseFormatter.error(f'预测失败: {str(e)}'))

# ============ 资源接口 ============

@app.route('/resources/models', methods=['GET'])
def list_models():
    """资源1：列出所有可用模型"""
    models = model_library.get_all_models()
    return jsonify(ResponseFormatter.success({
        'models': models,
        'count': len(models)
    }, '获取模型列表成功'))

@app.route('/resources/model/<name>', methods=['GET'])
def get_model_info(name):
    """资源2：获取单个模型详细信息"""
    model_info = model_library.get_model_info(name)
    if model_info:
        return jsonify(ResponseFormatter.success(model_info))
    return jsonify(ResponseFormatter.error(f'模型 {name} 不存在'))

@app.route('/resources/trained_models', methods=['GET'])
def list_trained_models():
    """资源3：列出已训练的模型（修复版）"""
    global training_results
    
    # 从 model_library 获取已训练的模型
    trained_from_library = list(model_library.trained_models.keys())
    
    # 从 training_results 获取已训练的模型
    trained_from_results = list(training_results.keys())
    
    # 合并两个列表（去重）
    all_trained = list(set(trained_from_library + trained_from_results))
    
    # 构建性能数据
    performances = {}
    for model_name in all_trained:
        if model_name in training_results:
            performances[model_name] = training_results[model_name]['metrics']
        elif model_name in model_library.model_performances:
            performances[model_name] = model_library.model_performances[model_name]
    
    print(f"📋 已训练模型列表:")
    print(f"  - 从 model_library: {trained_from_library}")
    print(f"  - 从 training_results: {trained_from_results}")
    print(f"  - 合并后: {all_trained}")
    print(f"  - 性能数据: {performances}")
    
    return jsonify(ResponseFormatter.success({
        'trained_models': all_trained,
        'count': len(all_trained),
        'performances': performances
    }))

@app.route('/resources/datasets', methods=['GET'])
def list_datasets():
    """资源4：列出可用的测试数据集"""
    datasets = []
    if os.path.exists('datasets'):
        for file in os.listdir('datasets'):
            if file.endswith('.csv'):
                filepath = os.path.join('datasets', file)
                size = os.path.getsize(filepath) / 1024  # KB
                datasets.append({
                    'name': file,
                    'size': f'{size:.1f} KB',
                    'path': filepath
                })
    return jsonify(ResponseFormatter.success({
        'datasets': datasets,
        'count': len(datasets)
    }))

# ============ 提示模板 ============

@app.route('/prompts/train_suggestion', methods=['GET'])
def get_training_prompt():
    """提示模板1：训练建议"""
    prompt = """
    # 模型训练建议流程
    
    ## 步骤1：数据准备
    - 上传你的数据集（CSV或Excel格式）
    - 确保数据包含特征列和目标列
    - 目标列通常是最后一列
    
    ## 步骤2：数据分析
    - 调用 `/tools/analyze_data` 上传并分析数据
    - 查看数据摘要，了解样本数、特征数、类别分布
    - 检查是否有缺失值
    
    ## 步骤3：获取推荐
    - 调用 `/tools/recommend_models` 获取推荐模型
    - 根据推荐选择最适合你数据的模型
    
    ## 步骤4：训练模型
    - 调用 `/tools/train_model` 训练选定的模型
    - 可以调整测试集比例（默认0.2）
    
    ## 步骤5：模型对比
    - 训练多个模型后，调用 `/tools/compare_models` 对比性能
    - 选择表现最好的模型用于预测
    
    ## 步骤6：进行预测
    - 调用 `/tools/predict` 使用训练好的模型对新数据进行预测
    """
    return jsonify(ResponseFormatter.success({'prompt': prompt}))

@app.route('/prompts/model_selection', methods=['GET'])
def get_model_selection_prompt():
    """提示模板2：模型选择指南"""
    prompt = """
    # 模型选择指南
    
    ## 随机森林 🌲
    **适用场景**：大数据集、高维特征、需要处理不平衡数据
    **优点**：精度高、抗过拟合、能评估特征重要性
    **缺点**：模型较大、预测速度较慢
    
    ## 支持向量机 ⚡
    **适用场景**：小数据集、边界复杂、二分类问题
    **优点**：泛化能力强、通过核函数处理非线性
    **缺点**：大数据集训练慢、参数调优复杂
    
    ## K近邻 📍
    **适用场景**：低维数据、有明显聚类特征
    **优点**：简单直观、无需训练
    **缺点**：预测速度慢、对高维数据效果差
    
    ## 决策树 📊
    **适用场景**：需要解释模型决策过程
    **优点**：可解释性强、可视化直观
    **缺点**：容易过拟合、不稳定
    
    ## 朴素贝叶斯 📈
    **适用场景**：高维数据、文本分类
    **优点**：计算快、小数据集效果好
    **缺点**：特征独立性假设强
    
    ## 逻辑回归 📉
    **适用场景**：线性可分数据、二分类
    **优点**：简单高效、输出概率
    **缺点**：不能处理复杂非线性
    
    ## 梯度提升 🚀
    **适用场景**：追求最高准确率
    **优点**：精度高、Boosting方法
    **缺点**：训练慢、容易过拟合
    """
    return jsonify(ResponseFormatter.success({'prompt': prompt}))

# ============ 调试接口 ============

@app.route('/debug/status', methods=['GET'])
def debug_status():
    """调试接口：查看当前状态"""
    return jsonify({
        'has_data': current_data is not None,
        'has_selector': current_selector is not None,
        'has_split': current_split is not None,
        'trained_models': list(model_library.trained_models.keys()),
        'training_results': list(training_results.keys()),
        'training_results_data': training_results,
        'upload_folder': app.config['UPLOAD_FOLDER'],
        'upload_folder_exists': os.path.exists(app.config['UPLOAD_FOLDER'])
    })

@app.route('/debug/clear', methods=['POST'])
def debug_clear():
    """调试接口：清除当前状态"""
    global current_data, current_selector, current_split, current_scaler, training_results
    current_data = None
    current_selector = None
    current_split = None
    current_scaler = None
    training_results = {}
    model_library.trained_models = {}
    model_library.model_performances = {}
    print("🔄 状态已清除")
    return jsonify(ResponseFormatter.success(message='状态已清除'))

# ============ 文档接口 ============

@app.route('/docs', methods=['GET'])
def get_docs():
    """API文档"""
    docs = {
        'name': '智能分类算法筛选器 MCP Server',
        'version': '1.0.0',
        'description': '集成多种分类算法，根据数据特征智能推荐最合适的模型',
        'tools': [
            {'name': 'analyze_data', 'method': 'POST', 'description': '分析上传的数据集'},
            {'name': 'recommend_models', 'method': 'GET', 'description': '获取模型推荐'},
            {'name': 'train_model', 'method': 'POST', 'description': '训练指定模型'},
            {'name': 'compare_models', 'method': 'GET', 'description': '比较已训练模型'},
            {'name': 'predict', 'method': 'POST', 'description': '使用模型进行预测'}
        ],
        'resources': [
            {'name': 'models', 'method': 'GET', 'description': '列出所有可用模型'},
            {'name': 'model/<name>', 'method': 'GET', 'description': '获取单个模型信息'},
            {'name': 'trained_models', 'method': 'GET', 'description': '列出已训练的模型'},
            {'name': 'datasets', 'method': 'GET', 'description': '列出可用数据集'}
        ],
        'prompts': [
            {'name': 'train_suggestion', 'method': 'GET', 'description': '训练建议'},
            {'name': 'model_selection', 'method': 'GET', 'description': '模型选择指南'}
        ]
    }
    return jsonify(docs)

if __name__ == '__main__':
    print("="*50)
    print("智能分类算法筛选器 MCP Server")
    print("="*50)
    print("已加载的模型:")
    for model in model_library.get_all_models():
        print(f"  - {model['name']}: {model['description']}")
    print("="*50)
    print("启动服务器...")
    print("访问地址: http://127.0.0.1:5000")
    print("API文档: http://127.0.0.1:5000/docs")
    print("="*50)
    app.run(debug=True, host='0.0.0.0', port=5000)