import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal
from scipy.stats import norm
import numpy as np


class AmericanOptionLoss(nn.Module):
    """
    美式期权定价损失函数
    
    包含三个主要损失项：
    1. 预测值损失：模型输出与真实期权价格的差异
    2. 时停损失项：学习美式期权的自由边界
    3. 继续价值损失项：确保继续价值准确预测未来期望收益
    """
    
    def __init__(self, lambda_stop=0.4, lambda_continuation=0.2, lambda_prediction=0.4,
                 risk_free_rate=0.05, entropy_weight=0.001):
        super(AmericanOptionLoss, self).__init__()
        self.lambda_stop = lambda_stop  # 时停损失权重
        self.lambda_continuation = lambda_continuation  # 继续价值损失权重
        self.lambda_prediction = lambda_prediction  # 预测损失权重
        self.risk_free_rate = risk_free_rate  # 无风险利率，用于计算折扣因子
        self.entropy_weight = entropy_weight  # 熵正则化权重，降低到0.001以减少对模型的约束
        
    @staticmethod
    def normalize_option_type(option_type, continuation_values):
        """
        标准化期权类型形状，确保其与continuation_values兼容
        
        Args:
            option_type: 期权类型张量，形状可能为[batch]、[batch, 1]或[batch, num_steps]
            continuation_values: 继续价值张量，形状为[batch, num_steps]
            
        Returns:
            normalized_option_type: 标准化后的期权类型张量，形状为[batch, num_steps]
        """
        if option_type is None:
            return None
            
        batch_size, num_steps = continuation_values.shape
        
        # 确保option_type是张量
        if not isinstance(option_type, torch.Tensor):
            option_type = torch.tensor(option_type, device=continuation_values.device)
        
        # 根据不同形状进行标准化
        if option_type.dim() == 1:
            # [batch] -> [batch, num_steps]
            return option_type.unsqueeze(1).expand(-1, num_steps)
        elif option_type.dim() == 2 and option_type.shape[1] == 1:
            # [batch, 1] -> [batch, num_steps]
            return option_type.expand(-1, num_steps)
        elif option_type.dim() == 3:
            # [batch, 1, num_steps] -> [batch, num_steps]
            return option_type.squeeze(1)
        elif option_type.dim() == 2 and option_type.shape[1] == num_steps:
            # 已经是正确形状[batch, num_steps]
            return option_type
        else:
            # 其他形状，输出警告并返回默认值（看涨期权）
            print(f"WARNING: Unexpected option_type shape: {option_type.shape}, defaulting to看涨期权")
            return torch.ones(batch_size, num_steps, device=continuation_values.device)
    
    def compute_immediate_value(self, spot, strike, option_type):
        """
        计算立即执行价值，确保所有输入都是标准化尺度
        
        Args:
            spot: 标准化后的标的价格 [batch, num_steps]
            strike: 标准化后的执行价格 [batch, num_steps]
            option_type: 标准化后的期权类型 [batch, num_steps]
            
        Returns:
            immediate_values: 立即执行价值 [batch, num_steps]
        """
        # 看涨期权价值: max(spot - strike, 0)
        call_values = torch.clamp(spot - strike, min=0.0)
        # 看跌期权价值: max(strike - spot, 0)
        put_values = torch.clamp(strike - spot, min=0.0)
        
        # 根据期权类型选择正确的立即执行价值
        return option_type * call_values + (1 - option_type) * put_values
    
    def forward(self, continuation_values, stop_probs, target_values, 
                spot_scaled, strike_scaled, time_steps, option_type=None, option_values=None, 
                should_exercise=None, spot_raw=None, strike_raw=None, training=True):
        """
        计算美式期权损失函数

        Args:
            continuation_values: 继续价值预测 [batch, num_step]
            stop_probs: 时停概率预测 [batch, num_step]
            target_values: 目标期权价值 [batch, num_step]
            spot_scaled: 标准化后的标的价格 [batch, num_step]
            strike_scaled: 标准化后的执行价格 [batch, num_step]
            time_steps: 时间步信息 [batch, num_step]
            option_type: 期权类型 (1=看涨, 0=看跌) [batch] 或 [batch, 1, num_steps]
            option_values: 模型直接预测的期权价值 [batch, num_step]
            should_exercise: 真实的提前执行决策标签 [batch, num_step]
            
        Returns:
            total_loss: 总损失
            individual_losses: 各项损失的字典
        """
        batch_size, num_steps = continuation_values.shape
        
        # 确保所有输入张量都在合理范围内
        continuation_values = torch.clamp(continuation_values, min=0.0, max=200.0)
        stop_probs = torch.clamp(stop_probs, min=1e-7, max=1 - 1e-7)
        target_values = torch.clamp(target_values, min=0.0, max=200.0)
        spot_scaled = torch.clamp(spot_scaled, min=0.0, max=2000.0)
        strike_scaled = torch.clamp(strike_scaled, min=0.0, max=2000.0)
        time_steps = torch.clamp(time_steps, min=0.0, max=2.0)
        
        # 标准化期权类型形状
        option_type = self.normalize_option_type(option_type, continuation_values)
        
        # 处理期权类型，确保只有0或1值
        if option_type is not None:
            option_type = torch.clamp(option_type, min=0.0, max=1.0)
            option_type = torch.round(option_type)  # 确保是整数
        else:
            # 默认看涨期权
            option_type = torch.ones(batch_size, num_steps, device=continuation_values.device)
        
        # 1. 预测值损失 - 直接比较模型预测的期权价值与目标值
        target_values = torch.clamp(target_values, min=0.0, max=1000.0)  # 限制目标值范围
        
        # 计算立即执行价值，统一使用标准化价格
        immediate_values = self.compute_immediate_value(spot_scaled, strike_scaled, option_type)
        
        # 如果模型直接返回了期权价值，使用该值计算预测损失
        if option_values is not None:
            # 使用模型直接预测的期权价值
            prediction_loss = nn.MSELoss()(option_values, target_values)
        else:
            # 否则使用传统方法计算最优价值
            continuation_values = torch.clamp(continuation_values, min=0.0, max=1000.0)
            
            optimal_values = torch.max(immediate_values, continuation_values)  # 最优价值
            optimal_values = torch.clamp(optimal_values, min=0.0, max=1000.0)  # 确保最优价值在合理范围内
            prediction_loss = nn.MSELoss()(optimal_values, target_values)
        
        # 2. 时停损失项 - 确保时停决策符合最优停止理论
        # 当继续价值 < 立即执行价值时，时停概率应该接近1
        # 当继续价值 > 立即执行价值时，时停概率应该接近0
        
        # 使用标准化价格计算moneyness
        moneyness = spot_scaled / strike_scaled
        expected_stop_probs = torch.zeros_like(continuation_values)
        
        # 扩展期权类型维度
        option_type_expanded = self.normalize_option_type(option_type, continuation_values)
        
        # 基于价值差异的连续概率
        value_diff = immediate_values - continuation_values
        # 将价值差异缩放到0-1范围
        normalized_diff = torch.tanh(value_diff * 10)  # 放大差异，tanh限制在[-1,1]
        base_prob = (normalized_diff + 1) / 2  # 映射到[0,1]
        
        # 时间调整：越接近到期，执行概率越高
        time_factor = 1.0 / (time_steps + 0.01)  # 时间越短，因子越大
        time_factor = torch.clamp(time_factor, max=2.0)  # 限制最大2倍
        
        # 期权类型调整
        call_mask = option_type_expanded == 1.0
        put_mask = option_type_expanded == 0.0
        
        expected_stop_probs = base_prob.clone()
        # 看涨期权：考虑股息和到期时间
        expected_stop_probs[call_mask] = base_prob[call_mask] * time_factor[call_mask]
        # 看跌期权：深度实值时更容易执行
        expected_stop_probs[put_mask] = base_prob[put_mask] * (1 + time_factor[put_mask]) / 2
        
        # 确保在[0,1]范围内
        expected_stop_probs = torch.clamp(expected_stop_probs, 0.0, 1.0)
        
        # 确保stop_probs在[0, 1]范围内，防止BCELoss断言错误
        stop_probs_clamped = torch.clamp(stop_probs, min=1e-7, max=1.0 - 1e-7)
        
        # 时停概率损失 - 让模型学习正确的停止时机
        stop_loss = nn.BCELoss()(stop_probs_clamped, expected_stop_probs)
        
        # 如果提供了真实的should_exercise标签，使用该标签计算时停损失
        if should_exercise is not None:
            # 使用真实的should_exercise标签计算损失
            true_stop_probs = should_exercise.float()
            # 计算与真实标签的损失
            true_stop_loss = nn.BCELoss()(stop_probs_clamped, true_stop_probs)
            # 结合两种损失，更关注真实标签
            stop_loss = 0.7 * true_stop_loss + 0.3 * stop_loss
        
        # 添加熵正则化，鼓励模型输出更确定的概率，但权重降低
        entropy_loss = -torch.mean(stop_probs_clamped * torch.log(stop_probs_clamped) + 
                                  (1 - stop_probs_clamped) * torch.log(1 - stop_probs_clamped))
        
        # 将熵正则化添加到时停损失中，使用降低后的权重
        stop_loss = stop_loss + self.entropy_weight * entropy_loss
        
        # 3. 继续价值损失项 - 确保继续价值是准确的
        # 继续价值应该是未来期望收益的无偏估计
        
        # 计算时间折扣因子，确保数值稳定，使用可调整的无风险利率
        discount_factor = torch.exp(-self.risk_free_rate * time_steps)  # 使用初始化时传入的无风险利率
        discount_factor = torch.clamp(discount_factor, min=1e-7, max=1.0)  # 限制折扣因子范围
        
        # 期望的继续价值应该接近下一期的最优价值
        continuation_loss = 0.0
        
        # 使用向量化操作计算继续价值损失，避免循环
        if num_steps > 1:
            try:
                # 计算下一期的立即执行价值（向量化）
                next_option_type = option_type[:, 1:]
                next_immediate = self.compute_immediate_value(spot_scaled[:, 1:], strike_scaled[:, 1:], next_option_type)
                
                # 计算下一期的最优价值（向量化）
                next_continuation = continuation_values[:, 1:]
                next_optimal = torch.max(next_immediate, next_continuation)
                
                # 当前继续价值（向量化）
                current_continuation = continuation_values[:, :-1]
                
                # 折扣因子（向量化）
                current_discount = discount_factor[:, :-1]
                
                # 计算折扣后的下一期最优价值（向量化）
                discounted_next = current_discount * next_optimal
                
                # 计算MSE损失（向量化）
                continuation_loss = nn.MSELoss()(current_continuation, discounted_next)
            except Exception as e:
                print(f"ERROR in continuation loss calculation: {e}")
                continuation_loss = 0.0
        
        # 总损失 - 加权组合
        total_loss = (
            self.lambda_prediction * prediction_loss +
            self.lambda_stop * stop_loss +
            self.lambda_continuation * continuation_loss
        )
        
        individual_losses = {
            'prediction_loss': prediction_loss,
            'stop_loss': stop_loss,
            'continuation_loss': continuation_loss,
            'total_loss': total_loss
        }
        
        # 如果提供了真实的should_exercise标签，计算时停决策的准确率
        if should_exercise is not None:
            # 将概率转换为二进制决策（>0.5为执行）
            predicted_stop = (stop_probs > 0.5).float()
            # 计算准确率
            stop_accuracy = (predicted_stop == should_exercise).float().mean()
            individual_losses['stop_accuracy'] = stop_accuracy
        
        return total_loss, individual_losses


def optimal_stopping_loss(continuation_values, stop_probs, spot_scaled, strike_scaled, option_type=None):
    """
    最优停止理论的约束损失
    
    确保模型的决策符合最优停止理论：
    - 如果继续价值 >= 立即执行价值，应该继续持有
    - 如果继续价值 < 立即执行价值，应该立即执行
    
    Args:
        continuation_values: 继续价值 [batch, num_step]
        stop_probs: 时停概率 [batch, num_step]
        spot_scaled: 标准化后的标的价格 [batch, num_step]
        strike_scaled: 标准化后的执行价格 [batch, num_step]
        option_type: 期权类型 (1=看涨, 0=看跌) [batch] 或 [batch, num_step]，默认为看涨期权
    
    Returns:
        constraint_loss: 约束损失
    """
    # 标准化期权类型
    if option_type is not None:
        # 使用AmericanOptionLoss类的normalize_option_type方法
        option_type = AmericanOptionLoss.normalize_option_type(option_type, continuation_values)
    else:
        # 默认看涨期权
        batch_size, num_steps = continuation_values.shape
        option_type = torch.ones(batch_size, num_steps, device=continuation_values.device)
    
    # 计算立即执行价值，统一使用标准化价格
    call_values = torch.clamp(spot_scaled - strike_scaled, min=0)
    put_values = torch.clamp(strike_scaled - spot_scaled, min=0)
    
    # 根据期权类型选择正确的立即执行价值
    immediate_values = call_values * option_type + put_values * (1 - option_type)
    
    # 理论上的最优决策
    should_stop = (continuation_values < immediate_values).float()
    
    # 实际预测的决策概率，确保在合理范围内
    predicted_stop_prob = torch.clamp(stop_probs, min=1e-7, max=1.0 - 1e-7)
    
    # 约束损失：鼓励预测符合理论
    constraint_loss = nn.BCELoss()(predicted_stop_prob, should_stop)
    
    return constraint_loss


def martingale_loss(continuation_values, spot_scaled, time_steps, risk_free_rate=0.05):
    """
    鞅性质损失函数
    
    确保期权价格在风险中性测度下满足鞅性质
    """
    batch_size, num_steps = continuation_values.shape
    martingale_loss = 0.0
    
    for t in range(num_steps - 1):
        # 假设简单的价格模型：S_{t+1} = S_t * exp((r - 0.5*sigma^2)*dt + sigma*sqrt(dt)*W)
        # 这里简化为线性增长
        expected_next_value = continuation_values[:, t] * torch.exp(-risk_free_rate * (time_steps[:, t+1] - time_steps[:, t]))
        
        # 当前继续价值应该等于期望的未来价值
        martingale_loss += nn.MSELoss()(continuation_values[:, t], expected_next_value)
    
    return martingale_loss / (num_steps - 1)


if __name__ == '__main__':
    # 测试损失函数
    batch_size, num_steps = 32, 10
    
    continuation_values = torch.randn(batch_size, num_steps)
    stop_probs = torch.sigmoid(torch.randn(batch_size, num_steps))
    target_values = torch.randn(batch_size, num_steps)
    spot_scaled = 100 + torch.randn(batch_size, num_steps)
    strike_scaled = torch.full((batch_size, num_steps), 100.0)
    time_steps = torch.linspace(0, 1, num_steps).repeat(batch_size, 1)
    
    criterion = AmericanOptionLoss()
    total_loss, individual_losses = criterion(
        continuation_values, stop_probs, target_values, 
        spot_scaled, strike_scaled, time_steps
    )
    
    print(f"总损失: {total_loss.item():.4f}")
    for key, value in individual_losses.items():
        print(f"{key}: {value.item():.4f}")