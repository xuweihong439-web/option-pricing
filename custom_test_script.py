#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
美式期权模型自定义测试脚本
功能：
1. 生成20个测试期权数据
2. 预测窗口为10，生成x-10+1个样本点
3. 每个样本点的预测值与原始滑动窗口10个时间步的最后一步为真实值
4. 可视化120个样本点，按期权价格均值从大到小排列
5. 计算误差指标：MSE, RMSE, MAE, MAPE
6. 显示定价拟合时长
7. 生成随机五个期权的单个期权样本点拟合图
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import os
import warnings
from datetime import datetime
import joblib

# 动态导入模型类 - 放在文件顶部
from utiles.american_model import American_Attention_lstm_model

# 全面的中文字体设置，确保matplotlib能正确渲染中文
import matplotlib
import matplotlib.font_manager

# 设置全局字体
plt.rcParams['font.family'] = ['sans-serif']
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号
plt.rcParams['figure.figsize'] = (12, 8)  # 默认图表大小
plt.rcParams['font.size'] = 10  # 默认字体大小
plt.rcParams['axes.titleweight'] = 'normal'  # 标题字体权重
plt.rcParams['axes.labelweight'] = 'normal'  # 标签字体权重
plt.rcParams['xtick.labelsize'] = 8  # x轴刻度字体大小
plt.rcParams['ytick.labelsize'] = 8  # y轴刻度字体大小

# 禁用数学文本使用rm字体，避免中文渲染问题
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'sans'
plt.rcParams['mathtext.it'] = 'sans:italic'
plt.rcParams['mathtext.bf'] = 'sans:bold'


class CustomAmericanOptionTester:
    """自定义美式期权模型测试类"""
    
    def __init__(self, model_path='model/american_model_final.pth', seq_len=10):
        """初始化测试类
        
        Args:
            model_path: 模型文件路径
            seq_len: 序列长度（预测窗口大小）
        """
        self.model_path = model_path
        self.seq_len = seq_len
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.feature_scaler = None
        self.target_scaler = None
        
        # 使用统一的配置文件
        from config import FEATURE_COLUMNS, TARGET_COLUMN
        
        # 特征和目标变量的列名
        self.feature_columns = FEATURE_COLUMNS
        self.target_column = TARGET_COLUMN
        
        # 加载模型和标准化器
        self.load_model_and_scalers()
        
        # 生成测试数据
        self.test_data = None
        self.original_data = None
    
    def load_model_and_scalers(self):
        """加载训练好的模型和标准化器"""
        print("=== 加载模型和标准化器 ===")
        
        # 加载模型
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        
        # 加载模型状态
        checkpoint = torch.load(self.model_path, map_location=self.device)
        model_params = checkpoint['model_params']
        
        # 创建模型
        self.model = American_Attention_lstm_model(**model_params)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"模型加载成功: {self.model_path}")
        print(f"设备: {self.device}")
        
        # 加载标准化器
        # 确保使用与训练时完全一致的保存路径
        model_dir = os.path.dirname(self.model_path)
        feature_scaler_path = os.path.join(model_dir, 'feature_scaler.pkl')
        target_scaler_path = os.path.join(model_dir, 'target_scaler.pkl')
        
        # 如果不存在，使用默认路径
        if not os.path.exists(feature_scaler_path):
            feature_scaler_path = 'model/feature_scaler.pkl'
        if not os.path.exists(target_scaler_path):
            target_scaler_path = 'model/target_scaler.pkl'
        
        # 检查标准化器文件是否存在
        if not os.path.exists('model'):
            os.makedirs('model', exist_ok=True)
        
        # 加载特征标准化器
        if os.path.exists(feature_scaler_path):
            self.feature_scaler = joblib.load(feature_scaler_path)
            print(f"已加载特征标准化器: {feature_scaler_path}")
        else:
            raise FileNotFoundError(f"特征标准化器不存在: {feature_scaler_path}\n请先运行训练脚本生成标准化器")
        
        # 加载目标变量标准化器
        if os.path.exists(target_scaler_path):
            self.target_scaler = joblib.load(target_scaler_path)
            print(f"已加载目标变量标准化器: {target_scaler_path}")
        else:
            raise FileNotFoundError(f"目标变量标准化器不存在: {target_scaler_path}\n请先运行训练脚本生成标准化器")
    
    def generate_test_data(self, num_options=20, seed=None):
        """生成测试数据
        
        Args:
            num_options: 期权数量
            seed: 随机数种子，默认为None，此时会生成一个随机种子
        """
        print(f"=== 生成 {num_options} 个测试期权数据 ===")
        
        # 设置随机数种子
        if seed is None:
            # 生成一个随机种子
            seed = np.random.randint(0, 10000)
        
        self.seed = seed  # 保存种子，方便后续使用
        print(f"使用随机数种子: {seed}")
        
        # 设置numpy随机种子
        np.random.seed(seed)
        
        # 动态导入数据生成函数
        from generate_american_data import AmericanOptionSimulator
        
        # 创建模拟器实例，并传递随机种子
        simulator = AmericanOptionSimulator(seed=seed)
        
        # 生成市场数据，并传递随机种子
        market_data = simulator.generate_market_data_simple(num_samples=num_options, seed=seed)
        
        # 保存原始数据
        self.original_data = market_data.copy()
        
        # 不提前标准化，直接使用原始数据
        self.test_data = market_data.copy()
        
        print(f"测试数据生成完成，共 {len(market_data)} 条记录")
        print(f"包含 {num_options} 个期权")
    
    def create_dataset(self):
        """创建数据集
        
        Returns:
            dataset: 数据集对象
        """
        from utiles.american_data import AmericanOptionDataset
        return AmericanOptionDataset(
            data=self.test_data, 
            seq_len=self.seq_len, 
            has_labels=True,
            feature_scaler=self.feature_scaler,  # 传入标准化器
            target_scaler=self.target_scaler  # 传入标准化器
        )
    
    def predict(self, batch_size=64):
        """使用模型进行预测

        Args:
            batch_size: 批量大小
            
        Returns:
            continuation_values: 继续价值预测
            stop_probs: 时停概率预测
            option_values: 模型直接预测的期权价值
            targets: 目标值
            should_exercise: 提前执行决策标签
            spot_raw: 原始标的价格
            strike_raw: 原始执行价格
            option_types: 期权类型
            prediction_time: 预测时间
        """
        print("=== 模型预测 ===")
        
        from torch.utils.data import DataLoader
        
        # 创建数据集和数据加载器
        dataset = self.create_dataset()
        dataloader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            drop_last=False
        )
        
        all_continuation_values = []
        all_stop_probs = []
        all_option_values = []
        all_targets = []
        all_should_exercise = []
        all_spot_raw = []
        all_strike_raw = []
        all_option_types = []
        
        # 记录预测时间
        start_time = time.time()
        
        with torch.no_grad():
            for batch in dataloader:
                # 灵活处理不同格式的数据
                window_spot_raw = None
                window_strike_raw = None
                
                if len(batch) == 6:
                    inputs, targets, option_types, should_exercise, spot_raw_batch, strike_raw_batch = batch
                    spot_raw_batch = spot_raw_batch.to(self.device)
                    strike_raw_batch = strike_raw_batch.to(self.device)
                elif len(batch) == 4:
                    inputs, targets, option_types, should_exercise = batch
                    spot_raw_batch = None
                    strike_raw_batch = None
                else:
                    raise ValueError(f"无法解析的数据格式，batch长度: {len(batch)}")
                
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                should_exercise = should_exercise.to(self.device)
                option_type_tensor = option_types.to(self.device)
                
                # 前向传播 - 测试模式使用硬决策
                if spot_raw_batch is not None and strike_raw_batch is not None:
                    continuation_values, stop_probs, option_values = self.model(inputs, option_type_tensor, spot_raw_batch, strike_raw_batch, training=False)
                else:
                    # 只传入option_type参数
                    continuation_values, stop_probs, option_values = self.model(inputs, option_type_tensor, training=False)
                
                # 保存结果
                all_continuation_values.append(continuation_values.cpu().numpy())
                all_stop_probs.append(stop_probs.cpu().numpy())
                all_option_values.append(option_values.cpu().numpy())
                all_targets.append(targets.cpu().numpy())
                all_should_exercise.append(should_exercise.cpu().numpy())
                all_option_types.append(option_types.cpu().numpy())
                
                if spot_raw_batch is not None:
                    all_spot_raw.append(spot_raw_batch.cpu().numpy())
                    all_strike_raw.append(strike_raw_batch.cpu().numpy())
        
        prediction_time = time.time() - start_time
        
        # 合并结果
        continuation_values = np.concatenate(all_continuation_values, axis=0)
        stop_probs = np.concatenate(all_stop_probs, axis=0)
        option_values = np.concatenate(all_option_values, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        should_exercise = np.concatenate(all_should_exercise, axis=0)
        option_types = np.concatenate(all_option_types, axis=0)
        
        # 处理原始价格
        spot_raw = np.concatenate(all_spot_raw, axis=0) if all_spot_raw else None
        strike_raw = np.concatenate(all_strike_raw, axis=0) if all_strike_raw else None
        
        print(f"预测完成，耗时: {prediction_time:.4f} 秒")
        print(f"平均每个样本耗时: {prediction_time/len(continuation_values)*1000:.4f} 毫秒")
        
        return continuation_values, stop_probs, option_values, targets, should_exercise, spot_raw, strike_raw, option_types, prediction_time
    
    def process_predictions(self, continuation_values, stop_probs, option_values, targets, should_exercise, spot_raw, strike_raw, option_types):
        """处理预测结果，获取每个样本点的预测值与真实值

        Args:
            continuation_values: 继续价值预测
            stop_probs: 时停概率预测
            option_values: 模型直接预测的期权价值
            targets: 目标值
            should_exercise: 提前执行决策标签
            spot_raw: 原始标的价格
            strike_raw: 原始执行价格
            option_types: 期权类型
            
        Returns:
            samples_df: 样本点数据
        """
        print("=== 处理预测结果 ===")
        
        all_samples = []
        
        # 获取所有期权ID，并计算每个期权的平均价格
        all_opt_ids = self.original_data['optID'].unique()
        opt_avg_prices = {}
        
        for opt_id in all_opt_ids:
            opt_data = self.original_data[self.original_data['optID'] == opt_id]
            opt_avg_prices[opt_id] = opt_data['option_price'].mean()
        
        # 遍历每个样本
        for sample_idx in range(len(continuation_values)):
            # 获取当前样本的期权信息
            current_opt_id = sample_idx // ((len(self.original_data) // len(all_opt_ids)) - self.seq_len + 1)
            current_opt_id = all_opt_ids[min(current_opt_id, len(all_opt_ids) - 1)]
            
            # 获取原始数据
            opt_original = self.original_data[self.original_data['optID'] == current_opt_id].sort_values('time')
            
            # 计算窗口索引
            window_idx = sample_idx % ((len(opt_original) - self.seq_len + 1) if len(opt_original) >= self.seq_len else 1)
            
            if len(opt_original) >= self.seq_len and window_idx <= len(opt_original) - self.seq_len:
                # 获取窗口数据
                start_idx = window_idx
                end_idx = window_idx + self.seq_len
                window_data = opt_original.iloc[start_idx:end_idx]
                
                # 获取真实值
                true_value = window_data['option_price'].iloc[-1]
                
                # 获取原始价格
                spot_last = window_data['spot'].iloc[-1]
                strike_last = window_data['strike'].iloc[-1]
                
                # 获取期权类型
                option_type = window_data['option_type'].iloc[0]
                
                # 计算立即执行价值（使用原始价格）
                immediate_value = max(spot_last - strike_last, 0.0) if option_type == 1 else max(strike_last - spot_last, 0.0)
                
                # 反归一化模型输出（统一尺度转换）
                continuation_last = continuation_values[sample_idx][-1]
                option_value_last = option_values[sample_idx][-1]
                
                # 统一的反标准化处理
                continuation_original = self.target_scaler.inverse_transform([[continuation_last]])[0, 0]
                option_value_original = self.target_scaler.inverse_transform([[option_value_last]])[0, 0]
                
                # 确保非负值
                continuation_original = max(continuation_original, 0.0)
                option_value_original = max(option_value_original, 0.0)
                
                # 模型预测的期权价值
                model_predicted_value = option_value_original
                
                # 获取时停概率
                stop_prob = stop_probs[sample_idx][-1]
                
                # 简单的预测值计算：取模型预测和立即执行价值的最大值
                predicted_value = max(model_predicted_value, immediate_value)
                
                # 获取真实的提前执行决策
                true_exercise = should_exercise[sample_idx][-1] if should_exercise is not None else 0.0
                
                # 使用0.5作为执行概率阈值
                predicted_exercise = 1.0 if stop_prob > 0.5 else 0.0
                
                # 保存样本信息
                sample_info = {
                    'optID': current_opt_id,
                    'sample_idx': sample_idx,
                    'true_value': true_value,
                    'predicted_value': predicted_value,
                    'option_type': option_type,
                    'window_start': start_idx,
                    'window_end': end_idx,
                    'avg_option_price': opt_avg_prices[current_opt_id],
                    'true_should_exercise': true_exercise,
                    'predicted_stop_prob': stop_prob,
                    'predicted_should_exercise': predicted_exercise
                }
                
                all_samples.append(sample_info)
        
        # 转换为DataFrame
        samples_df = pd.DataFrame(all_samples)
        print(f"共生成 {len(samples_df)} 个样本点")
        
        # 计算时停决策准确率
        if 'true_should_exercise' in samples_df.columns and 'predicted_should_exercise' in samples_df.columns:
            stop_accuracy = (samples_df['true_should_exercise'] == samples_df['predicted_should_exercise']).mean()
            print(f"时停决策准确率: {stop_accuracy:.4f}")
        
        return samples_df
    
    def calculate_metrics(self, samples_df):
        """计算误差指标
        
        Args:
            samples_df: 样本点数据
            
        Returns:
            metrics: 误差指标字典
        """
        print("=== 计算误差指标 ===")
        
        # 获取真实值和预测值
        y_true = samples_df['true_value'].values
        y_pred = samples_df['predicted_value'].values
        
        # 计算MSE
        mse = np.mean((y_pred - y_true) ** 2)
        
        # 计算RMSE
        rmse = np.sqrt(mse)
        
        # 计算MAE
        mae = np.mean(np.abs(y_pred - y_true))
        
        # 计算MAPE（忽略零值和极小值，避免除以接近零的数导致结果异常）
        threshold = 0.1  # 设置阈值，只考虑真实值大于等于0.1的样本
        mask = y_true >= threshold
        if np.sum(mask) > 0:
            mape = np.mean(np.abs((y_pred[mask] - y_true[mask]) / y_true[mask])) * 100
        else:
            # 如果没有符合条件的样本，使用所有非零样本
            mask_nonzero = y_true > 1e-6
            if np.sum(mask_nonzero) > 0:
                mape = np.mean(np.abs((y_pred[mask_nonzero] - y_true[mask_nonzero]) / y_true[mask_nonzero])) * 100
            else:
                mape = 0.0
        
        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape
        }
        
        # 打印误差指标
        for name, value in metrics.items():
            if name == 'MAPE':
                print(f"  {name}: {value:.4f}%")
            else:
                print(f"  {name}: {value:.4f}")
        
        return metrics
    
    def plot_samples(self, samples_df, metrics, prediction_time):
        """绘制样本点拟合图
        
        Args:
            samples_df: 样本点数据
            metrics: 误差指标
            prediction_time: 预测时间
        """
        print("=== 生成样本点拟合图 ===")
        
        # 显示前120个样本点
        display_points = 120
        num_points = min(display_points, len(samples_df))
        samples_subset = samples_df.head(num_points)
        
        # 准备数据
        y_true = samples_subset['true_value'].values
        y_pred = samples_subset['predicted_value'].values
        sample_indices = np.arange(num_points)
        
        # 获取执行点数据
        true_exercise = samples_subset['true_should_exercise'].values
        predicted_stop_prob = samples_subset['predicted_stop_prob'].values
        predicted_exercise = (predicted_stop_prob > 0.5).astype(int)  # 使用0.5作为执行概率阈值
        
        # 创建双图布局
        fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(20, 15), sharex=True, gridspec_kw={'height_ratios': [3, 2]})
        
        # 主图：绘制真实值和预测值
        ax1.plot(sample_indices, y_true, 'b-', linewidth=1.5, label='真实值', alpha=0.8)
        ax1.plot(sample_indices, y_pred, 'r--', linewidth=1.5, label='预测值', alpha=0.8)
        
        # 标记真实执行点（绿色+）
        true_exercise_indices = sample_indices[true_exercise == 1]
        true_exercise_values = y_true[true_exercise == 1]
        ax1.scatter(true_exercise_indices, true_exercise_values, color='green', marker='+', s=100, label='真实执行点', alpha=0.9, zorder=5)
        
        # 标记模型预测执行点（橙色+）
        predicted_exercise_indices = sample_indices[predicted_exercise == 1]
        predicted_exercise_values = y_pred[predicted_exercise == 1]
        ax1.scatter(predicted_exercise_indices, predicted_exercise_values, color='orange', marker='+', s=100, label='模型预测执行点', alpha=0.9, zorder=5)
        
        # 标记期权边界
        opt_boundaries = []
        current_opt_id = samples_subset['optID'].iloc[0]
        
        for i in range(1, num_points):
            if samples_subset['optID'].iloc[i] != current_opt_id:
                opt_boundaries.append(i - 0.5)
                current_opt_id = samples_subset['optID'].iloc[i]
        
        # 绘制期权边界线
        for boundary in opt_boundaries:
            ax1.axvline(x=boundary, color='gray', linestyle='--', alpha=0.5, linewidth=1)
        
        # 设置主图属性
        ax1.set_title(f'美式期权样本点预测 - 显示前{num_points}个样本点（按期权价格均值排序）', fontsize=16)
        ax1.set_ylabel('期权价格 ($)', fontsize=14)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(fontsize=14, loc='upper right')
        
        # 添加误差指标和时间信息
        metrics_text = f"误差指标:\n"
        for name, value in metrics.items():
            if name == 'MAPE':
                metrics_text += f"  {name}: {value:.4f}%\n"
            else:
                metrics_text += f"  {name}: {value:.4f}\n"
        metrics_text += f"\n显示样本数: {num_points}\n"
        metrics_text += f"总样本数: {len(samples_df)}\n"
        metrics_text += f"定价时间: {prediction_time:.4f} 秒\n"
        metrics_text += f"平均每个样本点耗时: {prediction_time/len(samples_df)*1000:.4f} 毫秒"
        
        ax1.text(0.02, 0.95, metrics_text, fontsize=12, 
                transform=ax1.transAxes,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                verticalalignment='top')
        
        # 子图：绘制执行概率曲线
        ax2.plot(sample_indices, predicted_stop_prob, 'purple', linewidth=1.5, label='执行概率', alpha=0.8)
        
        # 绘制阈值线
        ax2.axhline(y=0.5, color='red', linestyle='--', linewidth=1.0, label='执行阈值 (0.5)')
        
        # 标记概率超过阈值的区域
        ax2.fill_between(sample_indices, predicted_stop_prob, 0.5, where=(predicted_stop_prob > 0.5), 
                         color='lightcoral', alpha=0.3, label='执行概率>0.5')
        
        # 设置子图属性
        ax2.set_title('执行概率变化曲线', fontsize=14)
        ax2.set_xlabel('样本点索引', fontsize=14)
        ax2.set_ylabel('执行概率', fontsize=14)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.legend(fontsize=12, loc='upper right')
        ax2.set_ylim([0, 1.1])  # 概率范围0-1
        
        # 调整x轴刻度
        plt.xticks(np.arange(0, num_points, step=20), rotation=45)
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        os.makedirs('results', exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = f'results/comprehensive_sample_fit_{num_points}_points_{timestamp}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"综合样本点拟合图已保存: {save_path}")
        
        # 显示图表
        plt.show()
    
    def plot_individual_options(self, samples_df):
        """绘制随机五个期权的单个期权样本点拟合图
        
        Args:
            samples_df: 样本点数据
        """
        print("=== 生成随机五个期权的单个期权样本点拟合图 ===")
        
        # 获取所有唯一的期权ID
        all_opt_ids = samples_df['optID'].unique()
        
        # 随机选择五个期权，不设置固定随机种子，让每次运行都生成不同的结果
        selected_opt_ids = np.random.choice(all_opt_ids, min(5, len(all_opt_ids)), replace=False)
        
        # 创建合并图表
        fig, axes = plt.subplots(nrows=len(selected_opt_ids), ncols=1, figsize=(15, 4*len(selected_opt_ids)), sharex=True)
        
        # 确保axes是数组
        if len(selected_opt_ids) == 1:
            axes = [axes]
        
        for i, opt_id in enumerate(selected_opt_ids):
            # 获取当前期权的所有样本点
            opt_samples = samples_df[samples_df['optID'] == opt_id]
            
            if len(opt_samples) == 0:
                continue
            
            # 获取真实值和预测值
            y_true = opt_samples['true_value'].values
            y_pred = opt_samples['predicted_value'].values
            sample_indices = np.arange(len(opt_samples))
            
            # 绘制真实值和预测值
            axes[i].plot(sample_indices, y_true, 'b-', linewidth=2, label='真实值', alpha=0.8)
            axes[i].plot(sample_indices, y_pred, 'r--', linewidth=2, label='预测值', alpha=0.8)
            
            # 获取期权信息
            opt_data = self.original_data[self.original_data['optID'] == opt_id]
            option_type = '看涨' if opt_data['option_type'].iloc[0] == 1 else '看跌'
            avg_price = opt_data['option_price'].mean()
            max_price = opt_data['option_price'].max()
            
            # 设置图表属性
            axes[i].set_title(f'期权 {opt_id} (类型: {option_type}, 平均价格: ${avg_price:.2f}, 最高价格: ${max_price:.2f})', fontsize=12)
            axes[i].set_ylabel('期权价格 ($)', fontsize=10)
            axes[i].grid(True, alpha=0.3, linestyle='--')
            axes[i].legend(fontsize=10)
            
            # 添加期权基本信息
            info_text = f"初始标的价格: ${opt_data['spot'].iloc[0]:.2f}\n"
            info_text += f"执行价格: ${opt_data['strike'].iloc[0]:.2f}\n"
            info_text += f"到期时间: {opt_data['maturity'].iloc[0]:.2f}年\n"
            info_text += f"样本点数: {len(opt_samples)}"
            axes[i].text(0.02, 0.98, info_text, transform=axes[i].transAxes, 
                        fontsize=9, verticalalignment='top', 
                        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        # 设置共享x轴
        axes[-1].set_xlabel('样本点索引', fontsize=12)
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = f'results/individual_option_fits_{timestamp}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"单个期权样本点拟合图已保存: {save_path}")
        
        # 显示图表
        plt.show()
    
    def run_test(self, num_options=20, seed=None):
        """运行完整测试

        Args:
            num_options: 期权数量
            seed: 随机数种子，默认为None，此时会生成一个随机种子
        """
        print("\n" + "="*60)
        print("美式期权模型测试")
        print("="*60)
        
        # 生成测试数据
        self.generate_test_data(num_options=num_options, seed=seed)
        
        # 进行预测
        continuation_values, stop_probs, option_values, targets, should_exercise, spot_raw, strike_raw, option_types, prediction_time = self.predict()
        
        # 处理预测结果
        samples_df = self.process_predictions(continuation_values, stop_probs, option_values, targets, should_exercise, spot_raw, strike_raw, option_types)
        
        # 计算误差指标
        metrics = self.calculate_metrics(samples_df)
        
        # 绘制样本点拟合图
        self.plot_samples(samples_df, metrics, prediction_time)
        
        # 绘制单个期权样本点拟合图
        self.plot_individual_options(samples_df)
        
        # 打印总结
        print("\n" + "="*60)
        print("测试总结")
        print("="*60)
        print(f"测试期权数量: {num_options}")
        print(f"总样本点数量: {len(samples_df)}")
        print(f"显示样本点数量: {min(120, len(samples_df))}")
        print(f"定价总时间: {prediction_time:.4f} 秒")
        print(f"平均每个样本点耗时: {prediction_time/len(samples_df)*1000:.4f} 毫秒")
        print("\n误差指标:")
        for name, value in metrics.items():
            if name == 'MAPE':
                print(f"  {name}: {value:.4f}%")
            else:
                print(f"  {name}: {value:.4f}")
        
        # 打印时停决策准确率
        if 'true_should_exercise' in samples_df.columns and 'predicted_should_exercise' in samples_df.columns:
            stop_accuracy = (samples_df['true_should_exercise'] == samples_df['predicted_should_exercise']).mean()
            print(f"\n时停决策准确率: {stop_accuracy:.4f}")
        
        print("="*60)


def main():
    """主函数"""
    # 直接设置随机数种子，用户可以在这里手动修改
    # ========== 种子号 ==========
    seed = 666  # 用户可以直接修改这里的种子号
    # ===========================
    
    # 直接设置期权数量，用户可以在这里手动修改
    # ========== 期权数量 ==========
    num_options = 20  # 用户可以直接修改这里的期权数量
    # ===========================
    
    print(f"使用随机数种子: {seed}")
    print(f"生成期权数量: {num_options}")
    
    tester = CustomAmericanOptionTester()
    tester.run_test(num_options=num_options, seed=seed)


if __name__ == '__main__':
    main()
