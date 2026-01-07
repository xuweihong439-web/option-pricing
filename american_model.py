from torch import nn
import torch
import torch.nn.functional as F


class ThresholdStrategy:
    """阈值策略管理"""
    
    @staticmethod
    def fixed_threshold(prob, threshold=0.7):
        """固定阈值"""
        return (prob > threshold).float()
    
    @staticmethod
    def adaptive_threshold(prob, immediate, continuation):
        """自适应阈值：根据立即执行价值与继续价值的差异调整"""
        diff = immediate - continuation
        # 差异越大，执行阈值越低
        threshold = 0.5 - torch.tanh(diff) * 0.2  # 在0.3-0.7之间调整
        return (prob > threshold).float()
    
    @staticmethod
    def time_adjusted_threshold(prob, time_to_maturity):
        """时间调整阈值：越接近到期，越容易执行"""
        # 到期时间越短，阈值越低
        threshold = 0.5 + 0.3 * time_to_maturity  # 在0.5-0.8之间调整
        return (prob > threshold).float()


class AmericanOptionDecision(nn.Module):
    """美式期权决策模块"""
    
    def __init__(self, threshold=0.7):
        super().__init__()
        self.threshold = threshold
    
    def forward(self, continuation_values, stop_probs, immediate_values, training=True):
        if training:
            # 训练：软决策
            return stop_probs * immediate_values + (1 - stop_probs) * continuation_values
        else:
            # 测试：硬决策
            execute = (stop_probs > self.threshold).float()
            return execute * immediate_values + (1 - execute) * continuation_values
    
    def get_decision(self, stop_probs):
        """获取执行决策：0=继续持有，1=立即执行"""
        return (stop_probs > self.threshold).long()


class American_Attention_lstm_model(nn.Module):
    """
    美式期权定价模型 - 基于注意力LSTM
    针对美式期权的可提前执行特性进行改进
    
    主要改进：
    1. 每个时间步输出二维：继续价值和时停概率
    2. 通过sigmoid激活函数计算时停概率
    3. 结合最优时停理论进行训练
    """
    
    def __init__(self, in_channel, input_size, lstm_hdsize, num_lstm_layers,
                 drop_out, num_heads, out_channel, middle_channel, num_step, threshold=0.7):
        super(American_Attention_lstm_model, self).__init__()

        self.in_channel = in_channel
        self.input_size = input_size
        self.lstm_hdsize = lstm_hdsize
        self.num_lstm_layers = num_lstm_layers
        self.drop_out = drop_out
        self.num_heads = num_heads
        self.out_channel = out_channel
        self.num_step = num_step
        self.attention_emdsize = 2 * lstm_hdsize
        self.middle_channel = middle_channel
        self.threshold = threshold
        
        # 初始化决策模块
        self.decision_module = AmericanOptionDecision(threshold)

        # 卷积特征提取层 - 使用ReLU激活函数提高稳定性
        self.conv_block = nn.Sequential(
            nn.Conv2d(self.in_channel, self.middle_channel, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(self.middle_channel),
            nn.Conv2d(self.middle_channel, self.middle_channel, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(self.middle_channel),
            nn.Conv2d(self.middle_channel, self.middle_channel, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(self.middle_channel),
            nn.Conv2d(self.middle_channel, self.out_channel, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(self.out_channel)
        )
        
        # 双向LSTM层
        # 动态计算LSTM输入维度
        self.lstm_input_size = self.out_channel * input_size  # 动态计算
        self.lstm_layer = nn.LSTM(
            input_size=self.lstm_input_size,  # 使用动态计算的维度
            hidden_size=self.lstm_hdsize,
            num_layers=self.num_lstm_layers, 
            batch_first=True, 
            bidirectional=True, 
            dropout=self.drop_out
        )

        # 多头注意力层 - 注意：PyTorch 1.13.1不支持batch_first参数
        self.multi_attention = nn.MultiheadAttention(
            embed_dim=self.attention_emdsize, 
            num_heads=self.num_heads
        )
        self.layer_norm_2 = nn.LayerNorm(self.attention_emdsize)
        
        # 美式期权特有的输出层 - 每个时间步输出2个值：继续价值和时停概率
        # 增强输出层深度，提高模型表达能力
        self.output_layer = nn.Sequential(
            nn.Linear(in_features=self.attention_emdsize, out_features=self.attention_emdsize * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.drop_out),
            nn.Linear(in_features=self.attention_emdsize * 2, out_features=self.attention_emdsize),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.drop_out),
            nn.Linear(in_features=self.attention_emdsize, out_features=2)  # 每个时间步2个输出
        )
        
        # 增强时停概率的输出层
        self.stop_prob_layer = nn.Sequential(
            nn.Linear(in_features=self.attention_emdsize, out_features=self.attention_emdsize),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.drop_out),
            nn.Linear(in_features=self.attention_emdsize, out_features=1),
            nn.Sigmoid()  # 确保输出在0-1之间
        )
        
        # 参数初始化
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight.data)
                m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight.data)
                # 特别处理: 最后一层（输出层）的偏置初始化
                if m.out_features == 2:  # 双输出层
                    # 第一个输出（继续价值）偏置为0
                    # 第二个输出（时停概率logit）偏置为0，这样sigmoid(0)=0.5
                    m.bias.data.zero_()
                else:
                    m.bias.data.zero_()

    def forward(self, x, option_type=None, spot_raw=None, strike_raw=None, training=True):
        """前向传播函数
        
        Args:
            x: 输入张量 [batch, channel, num_step, features]
            option_type: 期权类型 (1=看涨, 0=看跌) [batch] 或 [batch, 1]
            spot_raw: 原始标的价格 [batch, num_step] - 用于计算原始尺度的立即执行价值
            strike_raw: 原始执行价格 [batch, num_step] - 用于计算原始尺度的立即执行价值
            training: 是否处于训练模式
            
        Returns:
            continuation_values: 继续价值 [batch, num_step]
            stop_probs: 时停概率 [batch, num_step]
            option_values: 期权价值 [batch, num_step]
        """
        batch_size = x.shape[0]
        
        # 数据维度验证
        assert x.dim() == 4, f"输入张量维度应为4，实际为{x.dim()}"
        assert x.shape[1] == 3, f"输入通道数应为3，实际为{x.shape[1]}"
        assert x.shape[3] == 5, f"每通道特征数应为5，实际为{x.shape[3]}"

        # 只在输入处进行一次clamp，移除过多的中间层clamp操作
        # 确保输入中没有NaN/Inf，使用合理的范围
        x = torch.clamp(x, min=-100.0, max=100.0)
        
        # 从输入中提取标准化价格
        spot_scaled = x[:, 0, :, 0]  # 标准化后的标的价格
        strike_scaled = x[:, 0, :, 1]  # 标准化后的执行价格
        time_factor = x[:, 0, :, 4]  # 标准化后的剩余时间
        
        # 处理option_type，确保统一格式
        if option_type is not None:
            # 确保option_type是张量
            if not isinstance(option_type, torch.Tensor):
                option_type = torch.tensor(option_type, dtype=torch.float32, device=x.device)
            
            # 确保option_type是2D张量：[batch, 1]
            if option_type.dim() == 1:
                option_type = option_type.unsqueeze(1)
            
            # 扩展到所有时间步
            option_type_expanded = option_type.expand(batch_size, self.num_step)
        else:
            # 默认看涨期权
            option_type_expanded = torch.ones(batch_size, self.num_step, device=x.device)
        
        # 卷积特征提取
        conv_out = self.conv_block(x)  # [batch, out_channel, num_step, input_size]
        
        # 残差连接：只有当通道数相同时才使用残差连接，否则直接使用卷积输出
        if self.in_channel == self.out_channel:
            residual_out = conv_out + x
        else:
            residual_out = conv_out
        
        # 正确重塑为LSTM输入格式
        conv_out_permuted = residual_out.permute(0, 2, 1, 3)
        actual_features_per_channel = conv_out_permuted.shape[3]
        lstm_input = conv_out_permuted.reshape(batch_size, self.num_step, self.out_channel * actual_features_per_channel)
        
        # LSTM特征提取
        lstm_out, _ = self.lstm_layer(lstm_input)  # [batch, num_step, 2*lstm_hdsize]
        
        # 多头注意力机制
        lstm_out_transposed = lstm_out.transpose(0, 1)  # 转换为[seq_len, batch, embed_dim]
        attention_out_transposed, _ = self.multi_attention(
            lstm_out_transposed, lstm_out_transposed, lstm_out_transposed
        )
        attention_out = attention_out_transposed.transpose(0, 1)  # 转换回[batch, seq_len, embed_dim]
        
        # 残差连接和归一化
        norm_out_2 = self.layer_norm_2(attention_out + lstm_out)
        
        # 批量处理所有时间步
        flat_features = norm_out_2.reshape(batch_size * self.num_step, self.attention_emdsize)
        flat_output = self.output_layer(flat_features)  # [batch*num_step, 2]
        output_reshaped = flat_output.reshape(batch_size, self.num_step, 2)
        
        # 分离继续价值
        continuation_values = output_reshaped[:, :, 0]  # 继续价值
        continuation_values = F.relu(continuation_values)  # 确保非负值
        continuation_values = torch.clamp(continuation_values, min=0.0)  # 只保留下限限制
        
        # 计算时停概率
        if option_type is not None and spot_raw is not None and strike_raw is not None:
            # 计算moneyness和时间因子
            moneyness = spot_raw / strike_raw
            
            # 将这些因素融入时停概率计算
            features_reshaped = flat_features.reshape(batch_size, self.num_step, self.attention_emdsize)
            
            # 使用专门的时停概率层计算
            stop_probs_flat = self.stop_prob_layer(features_reshaped.reshape(batch_size * self.num_step, self.attention_emdsize))
            stop_probs = stop_probs_flat.reshape(batch_size, self.num_step)
        else:
            # 原始逻辑：使用sigmoid激活
            stop_probs = torch.sigmoid(output_reshaped[:, :, 1])  # 时停概率 (0-1)

        # 确保时停概率在合理范围内
        stop_probs = torch.clamp(stop_probs, min=1e-7, max=1 - 1e-7)

        # 计算标准化后的立即执行价值（与模型输出尺度一致）
        call_immediate_scaled = torch.clamp(spot_scaled - strike_scaled, min=0.0)
        put_immediate_scaled = torch.clamp(strike_scaled - spot_scaled, min=0.0)
        
        # 根据期权类型选择立即执行价值
        immediate_values_scaled = option_type_expanded * call_immediate_scaled + (1 - option_type_expanded) * put_immediate_scaled
        
        # 使用决策模块计算期权价值
        option_values = self.decision_module(
            continuation_values, 
            stop_probs, 
            immediate_values_scaled, 
            training=training
        )

        return continuation_values, stop_probs, option_values
    
    def compute_option_value(self, continuation_values, stop_probs, strike_prices, spot_prices, option_type=None):
        """
        计算美式期权的实际价值
        
        Args:
            continuation_values: 继续价值 [batch, num_step]
            stop_probs: 时停概率 [batch, num_step]
            strike_prices: 执行价格 [batch, num_step]
            spot_prices: 标的价格 [batch, num_step]
            option_type: 期权类型 (1=看涨, 0=看跌) [batch] 或 [batch, num_step]，默认为看涨期权
            
        Returns:
            immediate_values: 立即执行价值 [batch, num_step]
            optimal_values: 最优执行价值 [batch, num_step]，使用stop_probs计算
        """
        # 计算立即执行价值，支持看涨和看跌期权
        if option_type is None:
            # 默认看涨期权
            immediate_values = torch.clamp(spot_prices - strike_prices, min=0)
        else:
            # 处理期权类型形状
            if len(option_type.shape) == 1:
                # [batch] -> [batch, num_step]
                option_type = option_type.unsqueeze(1).expand(-1, continuation_values.shape[1])
            
            # 看涨期权和看跌期权的立即执行价值
            call_immediate = torch.clamp(spot_prices - strike_prices, min=0)
            put_immediate = torch.clamp(strike_prices - spot_prices, min=0)
            
            # 根据期权类型选择正确的立即执行价值
            immediate_values = call_immediate * option_type + put_immediate * (1 - option_type)
        
        # 使用stop_probs计算期权价值：option_values = stop_probs * immediate + (1 - stop_probs) * continuation
        # 这是一种软决策方法，考虑了执行和继续的概率
        optimal_values = stop_probs * immediate_values + (1 - stop_probs) * continuation_values
        
        return immediate_values, optimal_values


if __name__ == '__main__':
    # 测试模型
    input = torch.normal(0, 1, size=(64, 3, 10, 5))
    
    model = American_Attention_lstm_model(
        in_channel=3, 
        input_size=5, 
        lstm_hdsize=20,
        num_lstm_layers=2,
        drop_out=0.1,
        num_heads=2, 
        out_channel=3, 
        middle_channel=6,
        num_step=10,
        threshold=0.7
    )
    
    # 测试训练模式（软决策）
    print("=== 测试训练模式（软决策）===")
    continuation_values, stop_probs, option_values_train = model(input, training=True)
    print(f"继续价值形状: {continuation_values.shape}")  # [64, 10]
    print(f"时停概率形状: {stop_probs.shape}")  # [64, 10]
    print(f"期权价值形状: {option_values_train.shape}")  # [64, 10]
    print(f"时停概率范围: [{stop_probs.min().item():.3f}, {stop_probs.max().item():.3f}]")
    print(f"期权价值范围: [{option_values_train.min().item():.3f}, {option_values_train.max().item():.3f}]")
    
    # 测试测试模式（硬决策）
    print("\n=== 测试测试模式（硬决策）===")
    continuation_values, stop_probs, option_values_test = model(input, training=False)
    print(f"期权价值形状: {option_values_test.shape}")  # [64, 10]
    print(f"期权价值范围: [{option_values_test.min().item():.3f}, {option_values_test.max().item():.3f}]")
    
    # 测试决策获取
    decisions = model.decision_module.get_decision(stop_probs)
    print(f"决策结果形状: {decisions.shape}")  # [64, 10]
    print(f"执行决策比例: {decisions.float().mean().item():.3f}")