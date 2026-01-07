from utiles.american_model import American_Attention_lstm_model
from utiles.american_loss import AmericanOptionLoss, optimal_stopping_loss, martingale_loss
from utiles.american_data import create_american_option_data_loader, generate_synthetic_american_data
from utiles.function import Normalization
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import sys

plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


def train_american_option_model(model, train_loader, optimizer, criterion,
                                num_epochs, device='cuda', save_path='model', patience=50, min_improvement=0.005,
                                model_params=None):
    """
    训练美式期权定价模型

    Args:
        model: 美式期权模型
        train_loader: 训练数据加载器
        optimizer: 优化器
        criterion: 损失函数
        num_epochs: 训练轮数
        device: 设备 ('cuda' 或 'cpu')
        save_path: 模型保存路径
        patience: 早停机制的耐心值，即检查损失下降的轮数
        min_improvement: 最小改进比例，低于此值则认为没有改进

    Returns:
        training_history: 训练历史记录
    """
    model = model.to(device)
    model.train()

    training_history = {
        'total_loss': [],
        'prediction_loss': [],
        'stop_loss': [],
        'continuation_loss': [],
        'learning_rate': []
    }

    # 创建学习率调度器 - 优化调度策略
    scheduler = MultiStepLR(optimizer, milestones=[50, 150], gamma=0.1)

    print(f"开始训练美式期权模型，共 {num_epochs} 个epoch...")
    print(f"早停机制: 如果各项损失在 {patience} 轮内下降低于 {min_improvement*100}%，则自动结束训练")

    for epoch in range(num_epochs):
        epoch_losses = {
            'total_loss': 0.0,
            'prediction_loss': 0.0,
            'stop_loss': 0.0,
            'continuation_loss': 0.0
        }
        num_batches = 0

        # 使用tqdm创建实时进度条，显示详细的训练进度
        print(f"Epoch {epoch + 1}/{num_epochs}: 开始训练")
        total_batches = len(train_loader)
        
        # 创建tqdm进度条
        with tqdm(total=total_batches, desc=f"Epoch {epoch+1}/{num_epochs}", 
                 unit="batch", ncols=120) as pbar:
            for batch_idx, batch in enumerate(train_loader):
                # 检查是否有原始价格信息
                if len(batch) == 6:  # (inputs, targets, option_types, should_exercise, spot_raw, strike_raw)
                    inputs, targets, option_types, should_exercise, spot_raw, strike_raw = batch
                    spot_raw = spot_raw.to(device)
                    strike_raw = strike_raw.to(device)
                else:  # 没有原始价格信息
                    inputs, targets, option_types, should_exercise = batch
                    spot_raw = None
                    strike_raw = None
                
                inputs = inputs.to(device)
                targets = targets.to(device)
                should_exercise = should_exercise.to(device)
                option_type_tensor = option_types.to(device)

                # 提取参数
                spot_scaled = inputs[:, 0, :, 0]  # 标准化后的标的价格
                strike_scaled = inputs[:, 0, :, 1]  # 标准化后的执行价格
                time_steps = inputs[:, 0, :, 4]  # 剩余时间

                optimizer.zero_grad()
                
                # 前向传播 - 训练模式使用软决策
                if spot_raw is not None and strike_raw is not None:
                    # 传入option_type和原始价格参数
                    continuation_values, stop_probs, option_values = model(inputs, option_type_tensor, spot_raw, strike_raw, training=True)
                else:
                    # 只传入option_type参数
                    continuation_values, stop_probs, option_values = model(inputs, option_type_tensor, training=True)
                
                # 计算损失 - 传递training参数，使用标准化后的价格
                total_loss, individual_losses = criterion(
                    continuation_values, stop_probs, targets,
                    spot_scaled, strike_scaled, time_steps, option_type_tensor, option_values, should_exercise,
                    spot_raw, strike_raw, training=True
                )

                # 反向传播，添加梯度裁剪防止梯度爆炸
                total_loss.backward()
                
                # 添加梯度裁剪，防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()

                # 累积损失
                epoch_losses['total_loss'] += total_loss.item()
                epoch_losses['prediction_loss'] += individual_losses['prediction_loss'].item()
                epoch_losses['stop_loss'] += individual_losses['stop_loss'].item()
                epoch_losses['continuation_loss'] += individual_losses['continuation_loss'].item()
                num_batches += 1

                # 更新进度条，并在进度条中显示实时损失
                pbar.set_postfix({
                    '总损失': f'{total_loss.item():.4f}',
                    '预测损失': f'{individual_losses["prediction_loss"].item():.4f}',
                    '时停损失': f'{individual_losses["stop_loss"].item():.4f}',
                    '继续价值损失': f'{individual_losses["continuation_loss"].item():.4f}'
                })
                pbar.update(1)

        # 计算平均损失
        avg_total_loss = epoch_losses['total_loss'] / num_batches
        avg_pred_loss = epoch_losses['prediction_loss'] / num_batches
        avg_stop_loss = epoch_losses['stop_loss'] / num_batches
        avg_cont_loss = epoch_losses['continuation_loss'] / num_batches

        # 记录训练历史
        training_history['total_loss'].append(avg_total_loss)
        training_history['prediction_loss'].append(avg_pred_loss)
        training_history['stop_loss'].append(avg_stop_loss)
        training_history['continuation_loss'].append(avg_cont_loss)
        training_history['learning_rate'].append(optimizer.param_groups[0]['lr'])

        # 更新学习率
        scheduler.step()

        # 打印epoch结果
        print(f"Epoch {epoch + 1}/{num_epochs}:")
        print(f"  总损失: {avg_total_loss:.4f}")
        print(f"  预测损失: {avg_pred_loss:.4f}")
        print(f"  时停损失: {avg_stop_loss:.4f}")
        print(f"  继续价值损失: {avg_cont_loss:.4f}")
        print(f"  学习率: {optimizer.param_groups[0]['lr']:.6f}")
        print()

        # 保存模型
        if (epoch + 1) % 10 == 0:
            os.makedirs(save_path, exist_ok=True)
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'training_history': training_history,
                'model_params': model_params if model_params is not None else {}
            }, f'{save_path}/american_model_epoch_{epoch + 1}.pth')
            print(f"模型已保存到 {save_path}/american_model_epoch_{epoch + 1}.pth")
        
        # 早停机制检查
        if epoch + 1 >= patience:
            # 获取当前损失和patience轮前的损失
            current_losses = {
                'total_loss': avg_total_loss,
                'prediction_loss': avg_pred_loss,
                'stop_loss': avg_stop_loss,
                'continuation_loss': avg_cont_loss
            }
            
            past_losses = {
                'total_loss': training_history['total_loss'][epoch + 1 - patience],
                'prediction_loss': training_history['prediction_loss'][epoch + 1 - patience],
                'stop_loss': training_history['stop_loss'][epoch + 1 - patience],
                'continuation_loss': training_history['continuation_loss'][epoch + 1 - patience]
            }
            
            # 计算损失改进比例
            improvements = {}
            for loss_name in current_losses.keys():
                improvements[loss_name] = 1 - (current_losses[loss_name] / past_losses[loss_name])
            
            # 打印改进情况
            print("损失改进情况 (过去{}轮):".format(patience))
            for loss_name, improvement in improvements.items():
                print(f"  {loss_name}: {improvement*100:.2f}%")
            
            # 检查是否所有损失的改进都低于阈值
            all_stopped_improving = True
            for improvement in improvements.values():
                if improvement > min_improvement:
                    all_stopped_improving = False
                    break
            
            if all_stopped_improving:
                print(f"\n早停机制触发: 各项损失在 {patience} 轮内下降低于 {min_improvement*100}%")
                print("提前结束训练...")
                
                # 保存最终模型
                os.makedirs(save_path, exist_ok=True)
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'training_history': training_history,
                    'model_params': model_params if model_params is not None else {}
                }, f'{save_path}/american_model_final.pth')
                print(f"最终模型已保存到 {save_path}/american_model_final.pth")
                
                return training_history

    return training_history


def evaluate_model(model, test_loader, criterion, device='cuda'):
    """
    评估美式期权模型

    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        criterion: 损失函数
        device: 设备

    Returns:
        evaluation_results: 评估结果
    """
    model = model.to(device)
    model.eval()

    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            # 检查是否有原始价格信息
            if len(batch) == 6:  # (inputs, targets, option_types, should_exercise, spot_raw, strike_raw)
                inputs, targets, option_types, should_exercise, spot_raw, strike_raw = batch
                spot_raw = spot_raw.to(device)
                strike_raw = strike_raw.to(device)
            else:  # 没有原始价格信息
                inputs, targets, option_types, should_exercise = batch
                spot_raw = None
                strike_raw = None
            
            inputs = inputs.to(device)
            targets = targets.to(device)
            should_exercise = should_exercise.to(device)
            option_type_tensor = option_types.to(device)

            # 提取参数
            spot_scaled = inputs[:, 0, :, 0]  # 标准化后的标的价格
            strike_scaled = inputs[:, 0, :, 1]  # 标准化后的执行价格
            time_steps = inputs[:, 0, :, 4]

            # 前向传播 - 测试模式使用硬决策
            if spot_raw is not None and strike_raw is not None:
                # 传入option_type和原始价格参数
                continuation_values, stop_probs, option_values = model(inputs, option_type_tensor, spot_raw, strike_raw, training=False)
            else:
                # 只传入option_type参数
                continuation_values, stop_probs, option_values = model(inputs, option_type_tensor, training=False)
            
            # 计算损失 - 传递training参数，使用标准化后的价格
            loss, individual_losses = criterion(
                continuation_values, stop_probs, targets,
                spot_scaled, strike_scaled, time_steps, option_type_tensor, option_values, should_exercise,
                spot_raw, strike_raw, training=False
            )

            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches

    return {
        'average_loss': avg_loss,
        'num_batches': num_batches
    }


def plot_training_history(history, save_path='results'):
    """
    绘制训练历史

    Args:
        history: 训练历史
        save_path: 保存路径
    """
    os.makedirs(save_path, exist_ok=True)

    # 绘制损失曲线
    plt.figure(figsize=(15, 10))

    plt.subplot(2, 3, 1)
    plt.plot(history['total_loss'], label='总损失')
    plt.title('总损失变化')
    plt.xlabel('Epoch')
    plt.ylabel('损失')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 3, 2)
    plt.plot(history['prediction_loss'], label='预测损失', color='blue')
    plt.title('预测损失变化')
    plt.xlabel('Epoch')
    plt.ylabel('损失')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 3, 3)
    plt.plot(history['stop_loss'], label='时停损失', color='red')
    plt.title('时停损失变化')
    plt.xlabel('Epoch')
    plt.ylabel('损失')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 3, 4)
    plt.plot(history['continuation_loss'], label='继续价值损失', color='green')
    plt.title('继续价值损失变化')
    plt.xlabel('Epoch')
    plt.ylabel('损失')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 3, 5)
    plt.plot(history['learning_rate'], label='学习率', color='orange')
    plt.title('学习率变化')
    plt.xlabel('Epoch')
    plt.ylabel('学习率')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 3, 6)
    # 损失分解对比
    plt.plot(history['prediction_loss'], label='预测损失', alpha=0.7)
    plt.plot(history['stop_loss'], label='时停损失', alpha=0.7)
    plt.plot(history['continuation_loss'], label='继续价值损失', alpha=0.7)
    plt.title('损失分解对比')
    plt.xlabel('Epoch')
    plt.ylabel('损失')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(f'{save_path}/training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

    print(f"训练历史图表已保存到 {save_path}/training_history.png")


def prepare_scalers(train_data, test_data):
    """
    集中处理标准化，避免重复标准化
    创建独立的标准化器函数，统一创建和保存标准化器
    
    Args:
        train_data: 训练数据
        test_data: 测试数据
        
    Returns:
        tuple: (feature_scaler, target_scaler, train_data_scaled, test_data_scaled)
            feature_scaler: 特征标准化器
            target_scaler: 目标变量标准化器
            train_data_scaled: 标准化后的训练数据
            test_data_scaled: 标准化后的测试数据
    """
    from sklearn.preprocessing import RobustScaler
    import joblib
    from config import FEATURE_COLUMNS, TARGET_COLUMN
    
    print("执行数据标准化处理...")
    
    # 分离特征和目标
    X_train = train_data[FEATURE_COLUMNS]
    y_train = train_data[TARGET_COLUMN]
    X_test = test_data[FEATURE_COLUMNS]
    y_test = test_data[TARGET_COLUMN]
    
    # 创建并训练特征标准化器
    feature_scaler = RobustScaler()
    X_train_scaled = feature_scaler.fit_transform(X_train)
    X_test_scaled = feature_scaler.transform(X_test)
    
    # 创建并训练目标变量标准化器
    target_scaler = RobustScaler()
    # 确保y_train和y_test是二维数组
    y_train_2d = y_train.values.reshape(-1, 1) if y_train.ndim == 1 else y_train.values
    y_test_2d = y_test.values.reshape(-1, 1) if y_test.ndim == 1 else y_test.values
    
    y_train_scaled = target_scaler.fit_transform(y_train_2d)
    y_test_scaled = target_scaler.transform(y_test_2d)
    
    # 保存标准化器
    import os
    os.makedirs('model', exist_ok=True)
    joblib.dump(feature_scaler, 'model/feature_scaler.pkl')
    joblib.dump(target_scaler, 'model/target_scaler.pkl')
    print("√ 标准化器已保存！")
    
    # 创建新的DataFrame（包含标准化后的特征和原始特征用于其他列）
    train_data_scaled = train_data.copy()
    test_data_scaled = test_data.copy()
    
    # 保存原始价格列
    if 'spot' in train_data.columns:
        train_data_scaled['spot_raw'] = train_data['spot'].values
        test_data_scaled['spot_raw'] = test_data['spot'].values
    if 'strike' in train_data.columns:
        train_data_scaled['strike_raw'] = train_data['strike'].values
        test_data_scaled['strike_raw'] = test_data['strike'].values
    
    # 更新标准化后的特征
    for i, col in enumerate(FEATURE_COLUMNS):
        train_data_scaled[col] = X_train_scaled[:, i]
        test_data_scaled[col] = X_test_scaled[:, i]
    
    # 更新标准化后的目标变量
    train_data_scaled[TARGET_COLUMN] = y_train_scaled.flatten()
    test_data_scaled[TARGET_COLUMN] = y_test_scaled.flatten()
    
    # 保存标准化后的数据
    os.makedirs('data', exist_ok=True)
    train_data_scaled.to_csv('data/normalized_train.csv', index=False)
    test_data_scaled.to_csv('data/normalized_test.csv', index=False)
    
    print("√ 数据标准化完成！")
    print(f"标准化后spot范围: {train_data_scaled['spot'].min():.2f} - {train_data_scaled['spot'].max():.2f}")
    print(f"标准化后option_price范围: {train_data_scaled['option_price'].min():.2f} - {train_data_scaled['option_price'].max():.2f}")
    
    return feature_scaler, target_scaler, train_data_scaled, test_data_scaled


def predict_american_option_price(model, spot, strike, volatility, interest_rate,
                                  time_to_maturity, device='cuda', 
                                  volume=100, moneyness=None, delta=0.5, vix=20,
                                  dividend_yield=0, skew=0, kurtosis=3, price_change=0, 
                                  vol_ma=None, historical_vol=None, option_type=1):
    """
    预测美式期权价格

    Args:
        model: 训练好的模型
        spot: 标的价格
        strike: 执行价格
        volatility: 波动率
        interest_rate: 无风险利率
        time_to_maturity: 到期时间
        device: 设备
        volume: 交易量
        moneyness: 虚实程度（默认值为spot/strike）
        delta: Delta值
        vix: VIX指数
        dividend_yield: 股息收益率
        skew: 偏度
        kurtosis: 峰度
        price_change: 价格变化率
        vol_ma: 波动率移动平均
        historical_vol: 历史波动率
        option_type: 期权类型 (1=看涨, 0=看跌)

    Returns:
        predicted_price: 预测的期权价格
    """
    import joblib
    import numpy as np
    
    model = model.to(device)
    model.eval()

    # 计算moneyness（如果未提供）
    if moneyness is None:
        moneyness = spot / strike
    
    # 设置默认值
    if vol_ma is None:
        vol_ma = volatility
    if historical_vol is None:
        historical_vol = volatility
    if price_change is None:
        price_change = (spot - strike) / strike

    # 加载保存的标准化器
    feature_scaler = joblib.load('model/feature_scaler.pkl')
    target_scaler = joblib.load('model/target_scaler.pkl')
    
    # 对所有15个特征进行标准化，与训练时保持一致
    all_features = np.array([[spot, strike, volatility, interest_rate, time_to_maturity,
                             moneyness, delta, vix, dividend_yield, volume,
                             skew, kurtosis, price_change, vol_ma, historical_vol]])
    
    # 对所有特征进行标准化
    scaled_features = feature_scaler.transform(all_features)
    
    # 提取标准化后的特征
    scaled_spot = scaled_features[0, 0]
    scaled_strike = scaled_features[0, 1]
    scaled_volatility = scaled_features[0, 2]
    scaled_interest_rate = scaled_features[0, 3]
    scaled_time_to_maturity = scaled_features[0, 4]
    scaled_moneyness = scaled_features[0, 5]
    scaled_delta = scaled_features[0, 6]
    scaled_vix = scaled_features[0, 7]
    scaled_dividend_yield = scaled_features[0, 8]
    scaled_volume = scaled_features[0, 9]
    scaled_skew = scaled_features[0, 10]
    scaled_kurtosis = scaled_features[0, 11]
    scaled_price_change = scaled_features[0, 12]
    scaled_vol_ma = scaled_features[0, 13]
    scaled_historical_vol = scaled_features[0, 14]

    with torch.no_grad():
        # 构建输入张量 - 格式: [batch, channels, time_steps, features]
        # 与AmericanOptionDataset保持一致的通道特征组合
        time_steps = 10
        
        # 创建3通道输入张量
        input_tensor = torch.zeros((1, 3, time_steps, 5), dtype=torch.float32).to(device)
        
        # 通道0: 价格相关特征 (标的价格, 执行价格, 波动率, 利率, 剩余时间)
        # 与AmericanOptionDataset.process_data()中channel0完全一致
        for t in range(time_steps):
            # 对于单个预测，我们只有当前时刻的特征值，所以重复填充
            # 但为了模拟时间序列，我们可以让time_to_maturity随时间减少
            current_time_to_maturity = scaled_time_to_maturity - (t * 0.05)  # 假设每个时间步代表0.05年
            input_tensor[0, 0, t, 0] = scaled_spot
            input_tensor[0, 0, t, 1] = scaled_strike
            input_tensor[0, 0, t, 2] = scaled_volatility
            input_tensor[0, 0, t, 3] = scaled_interest_rate
            input_tensor[0, 0, t, 4] = max(current_time_to_maturity, 0.0)  # 确保剩余时间不为负
        
        # 通道1: 技术指标特征 - 与AmericanOptionDataset一致
        # 与AmericanOptionDataset.process_data()中channel1完全一致
        for t in range(time_steps):
            current_moneyness = scaled_moneyness + (t * 0.01)  # 模拟时间序列变化
            input_tensor[0, 1, t, 0] = current_moneyness  # moneyness
            input_tensor[0, 1, t, 1] = scaled_delta  # delta
            input_tensor[0, 1, t, 2] = scaled_vix  # vix
            input_tensor[0, 1, t, 3] = scaled_dividend_yield  # dividend_yield
            input_tensor[0, 1, t, 4] = scaled_volume  # volume
        
        # 通道2: 市场统计特征 - 与AmericanOptionDataset一致
        # 与AmericanOptionDataset.process_data()中channel2完全一致
        for t in range(time_steps):
            input_tensor[0, 2, t, 0] = scaled_skew  # skew
            input_tensor[0, 2, t, 1] = scaled_kurtosis  # kurtosis
            input_tensor[0, 2, t, 2] = scaled_price_change  # price_change
            input_tensor[0, 2, t, 3] = scaled_vol_ma  # vol_ma
            input_tensor[0, 2, t, 4] = scaled_historical_vol  # historical_vol
        
        # 与模型训练时保持一致，对输入进行clamp操作
        input_tensor = torch.clamp(input_tensor, min=-50.0, max=50.0)

        # 预测 - 测试模式使用硬决策
        option_type_tensor = torch.tensor([option_type], dtype=torch.float32, device=device)
        continuation_values, stop_probs, option_values = model(input_tensor, option_type_tensor, training=False)

        # 提取第一个时间步的期权价值（模型直接预测）
        scaled_option_value = option_values[0, 0].item()
        
        # 对期权价值进行反标准化
        predicted_option_value = target_scaler.inverse_transform(np.array([[scaled_option_value]]))[0, 0]
        
        # 计算真实尺度的立即执行价值
        if option_type == 1:  # 看涨期权
            immediate_value = max(spot - strike, 0)
        else:  # 看跌期权
            immediate_value = max(strike - spot, 0)
        
        # 计算最优价值：取模型预测值和立即执行价值中的较大值
        optimal_value = max(immediate_value, predicted_option_value)
        
        # 使用0.5作为执行概率阈值
        predicted_exercise = 1.0 if stop_probs[0, 0].item() > 0.5 else 0.0

        return optimal_value, stop_probs[0, 0].item()


# 全局变量 - 调整模型参数，增加复杂度
model_params = {
    'in_channel': 3,
    'input_size': 5,  # 实际每个通道的特征数量为5
    'lstm_hdsize': 50,  # 增加LSTM隐藏单元数，从20到50
    'num_lstm_layers': 2,  # 减少LSTM层数，从4到2，避免过深
    'drop_out': 0.3,  # 增加dropout，从0.05到0.2，防止过拟合
    'num_heads': 2,  # 增加注意力头数，从2到4
    'out_channel': 3,
    'middle_channel': 6,
    'num_step': 10,
    'threshold': 0.7  # 添加阈值参数
}


def main():
    """
    主函数 - 使用真实的美式期权数据
    """
    print("=== 美式期权模型训练（使用真实数据） ===")

    # 参数设置
    batch_size = 64  # 减小批量大小，提高模型的学习能力
    num_epochs = 30 # 增加训练轮数，给模型更多学习机会
    learning_rate = 0.001  # 进一步降低学习率，提高收敛稳定性
    seq_len = 10

    # 模型参数
    model_params['num_step'] = seq_len

    # 损失函数参数 - 进一步增加预测损失的权重，减少其他损失项的比重
    # 针对预测值系统性偏低问题，提高预测损失权重
    loss_params = {
        'lambda_stop': 0.2,
        'lambda_continuation': 0.2,
        'lambda_prediction': 0.6  # 进一步增加预测损失权重，从0.4到0.6，提高对预测准确性的关注度
    }

    # 设备设置 - 强制使用CUDA（如果可用）
    if torch.cuda.is_available():
        device = torch.device('cuda:0')  # 指定使用第一个CUDA设备
        print(f"使用设备: {device} (CUDA可用，设备名称: {torch.cuda.get_device_name(0)})")
        print(f"CUDA设备数量: {torch.cuda.device_count()}")
        # 清理GPU内存
        torch.cuda.empty_cache()
    else:
        device = torch.device('cpu')
        print(f"使用设备: {device} (CUDA不可用)")

    # 使用真实的美式期权数据
    train_data_path = 'data/american_train_data.csv'
    test_data_path = 'data/american_test_data.csv'

    # 检查数据文件是否存在
    if not os.path.exists(train_data_path):
        print(f"错误: 训练数据文件不存在 {train_data_path}")
        print("请先运行 generate_american_data.py 生成数据")
        return

    if not os.path.exists(test_data_path):
        print(f"错误: 测试数据文件不存在 {test_data_path}")
        print("请先运行 generate_american_data.py 生成数据")
        return

    print(f"加载训练数据: {train_data_path}")
    print(f"加载测试数据: {test_data_path}")
    # 读取数据
    train_data = pd.read_csv(train_data_path)
    test_data = pd.read_csv(test_data_path)

    # 检查并确保所有需要的列都存在
    from config import FEATURE_COLUMNS
    required_columns = FEATURE_COLUMNS + ['optID', 'time', 'option_type', 'option_price', 'maturity']
    missing_cols = [col for col in required_columns if col not in train_data.columns]
    if missing_cols:
        print(f"警告：训练数据缺少列: {missing_cols}")
        # 可以根据需要添加默认值或恢复生成
    
    # 使用专门的标准化器准备函数处理数据
    feature_scaler, target_scaler, train_data_scaled, test_data_scaled = prepare_scalers(train_data, test_data)
    
    # 使用标准化后的数据集
    train_data = train_data_scaled
    test_data = test_data_scaled
    
    print("√ 标准化数据将直接用于训练，确保与预测时的特征处理一致")
    print(f"使用的特征标准化器: {feature_scaler.__class__.__name__}")
    print(f"使用的目标变量标准化器: {target_scaler.__class__.__name__}")

    # 创建数据加载器
    print("创建数据加载器...")

    # 使用create_american_option_data_loader函数创建数据加载器
    from utiles.american_data import create_american_option_data_loader
    
    # 创建训练数据加载器
    train_loader, train_dataset = create_american_option_data_loader(
        data=train_data_scaled,  # 使用标准化后的数据
        seq_len=seq_len,
        has_labels=True,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        is_scaled=True  # 明确表示数据已经标准化
    )

    # 创建测试数据加载器
    test_loader, test_dataset = create_american_option_data_loader(
        data=test_data_scaled, 
        seq_len=seq_len, 
        has_labels=True,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        is_scaled=True  # 明确表示数据已经标准化
    )

    print(f"训练数据集大小: {len(train_dataset)}")
    print(f"测试数据集大小: {len(test_dataset)}")

    # 创建模型
    print("创建美式期权模型...")
    model = American_Attention_lstm_model(**model_params)

    # 创建损失函数
    print("创建损失函数...")
    criterion = AmericanOptionLoss(**loss_params)

    # 创建优化器 - 使用更新后的学习率
    print("创建优化器...")
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=5e-5)  # 降低权重衰减，减少正则化强度

    # 训练模型 - 调整早停机制参数，允许模型有更多时间学习
    print("开始训练模型...")
    training_history = train_american_option_model(
        model, train_loader, optimizer, criterion,
        num_epochs, device=device, save_path='model',
        patience=30,  # 进一步增加耐心值，从20到30
        min_improvement=0.003,  # 进一步降低最小改进比例，从0.005到0.003
        model_params=model_params  # 传递model_params作为参数
    )

    # 评估模型
    print("评估模型...")
    test_results = evaluate_model(model, test_loader, criterion, device)
    print(f"测试集平均损失: {test_results['average_loss']:.4f}")

    # 绘制训练历史
    print("绘制训练历史...")
    plot_training_history(training_history)

    # 保存标准化器（已经在前面的代码中保存过了）
    print(f"特征标准化器已保存到 model/feature_scaler.pkl")
    print(f"目标变量标准化器已保存到 model/target_scaler.pkl")
    
    # 保存最终模型
    final_save_path = 'model/american_model_final.pth'
    os.makedirs('model', exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'training_history': training_history,
        'model_params': model_params,
        'loss_params': loss_params,
        'test_results': test_results
    }, final_save_path)
    print(f"最终模型已保存到 {final_save_path}")




    print("\n√ 美式期权模型训练完成！")
    print("\n模型文件保存在:")
    print("- model/american_model_final.pth (最终模型)")
    print("- model/american_model_epoch_*.pth (中间检查点)")
    print("- results/training_history.png (训练历史)")


if __name__ == '__main__':
    main()