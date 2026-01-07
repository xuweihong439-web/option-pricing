import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset
from tqdm import trange
from scipy.stats import norm
import os
import sys
from config import FEATURE_COLUMNS, CHANNEL_CONFIG, REQUIRED_COLUMNS
# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))



class AmericanOptionDataset(Dataset):
    """
    美式期权数据集
    
    不同于欧式期权，美式期权可以提前执行，
    因此需要为每个时间步提供完整的市场信息
    """
    def __init__(self, csv_path=None, data=None, seq_len=10, has_labels=True, include_raw_prices=True, feature_scaler=None, target_scaler=None, is_scaled=False):
        
        # 支持从CSV文件或直接从DataFrame读取数据
        if data is not None:
            self.data = data.copy()
        elif csv_path is not None:
            self.data = pd.read_csv(csv_path)
        else:
            raise ValueError("必须提供csv_path或data参数")
        
        # 初始化参数
        self.seq_len = seq_len
        self.has_labels = has_labels
        self.include_raw_prices = include_raw_prices
        self.feature_scaler = feature_scaler
        self.target_scaler = target_scaler
        self.is_scaled = is_scaled
        
        # 存储原始价格信息
        if self.include_raw_prices:
            # 如果数据中没有spot_raw和strike_raw列，从原始spot和strike列复制
            if 'spot_raw' not in self.data.columns and 'spot' in self.data.columns:
                self.data['spot_raw'] = self.data['spot'].values
            if 'strike_raw' not in self.data.columns and 'strike' in self.data.columns:
                self.data['strike_raw'] = self.data['strike'].values
            
            # 保存原始价格
            if 'spot_raw' in self.data.columns:
                self.spot_raw = self.data['spot_raw'].values
                self.strike_raw = self.data['strike_raw'].values
            else:
                self.spot_raw = None
                self.strike_raw = None
        else:
            self.spot_raw = None
            self.strike_raw = None
        
        # 如果有标准化器且数据未标准化，对数据进行标准化
        if not self.is_scaled and self.feature_scaler is not None:
            self.apply_normalization(self.feature_scaler, self.target_scaler)
        
        # 数据预处理
        self.process_data()

        
    def apply_normalization(self, feature_scaler, target_scaler):
        """应用标准化
        
        Args:
            feature_scaler: 特征标准化器
            target_scaler: 目标变量标准化器
        """
        from config import FEATURE_COLUMNS, TARGET_COLUMN
        
        # 标准化特征
        feature_data = self.data[FEATURE_COLUMNS]
        scaled_features = feature_scaler.transform(feature_data)
        
        # 更新标准化后的特征
        for i, col in enumerate(FEATURE_COLUMNS):
            self.data[col] = scaled_features[:, i]
        
        # 标准化目标变量（如果有标签）
        if self.has_labels and target_scaler is not None:
            target_data = self.data[TARGET_COLUMN].values.reshape(-1, 1)
            scaled_target = target_scaler.transform(target_data)
            self.data[TARGET_COLUMN] = scaled_target.flatten()
    
    def process_data(self):
        """处理原始数据，生成训练样本

        注意：根据配置，此处使用标准化后的数据或原始数据
        """
        
        data_input = []
        data_target = []
        data_params = []  # 存储期权参数
        data_should_exercise = []  # 存储提前执行决策标签
        self.sample_indices = []  # 存储每个样本对应的原始数据索引
        
        print(f"处理数据中，共有 {self.data['optID'].unique().shape[0]} 个唯一期权...")
        
        # 检查必要的列是否存在
        required_columns = REQUIRED_COLUMNS.copy()
        for channel_features in CHANNEL_CONFIG.values():
            required_columns.extend(channel_features)
        required_columns = list(set(required_columns))
        
        missing_cols = [col for col in required_columns if col not in self.data.columns]
        if missing_cols:
            raise ValueError(f"数据中缺少必要的列: {missing_cols}")
        
        # 获取所有数据的索引，用于存储样本对应的原始数据位置
        all_opt_ids = self.data['optID'].unique()
        
        for i in trange(len(all_opt_ids)):
            option_id = all_opt_ids[i]
            option_data = self.data[self.data['optID'] == option_id].copy()
            
            # 按时间排序
            option_data = option_data.sort_values('time').reset_index(drop=True)
            
            # 为每个时间窗生成样本
            for index in range(len(option_data) - self.seq_len + 1):
                # 提取时间窗口内的数据
                window_data = option_data.iloc[index:index + self.seq_len]
                
                # 确定每个通道的最大特征数量，动态创建输入张量
                max_features_per_channel = max(len(features) for features in CHANNEL_CONFIG.values())
                input_tensor = torch.zeros((3, self.seq_len, 5))

                # 通道0: 价格相关特征
                for i, feature in enumerate(CHANNEL_CONFIG[0]):
                    input_tensor[0, :, i] = torch.tensor(window_data[feature].values, dtype=torch.float32)
                
                # 通道1: 技术指标特征
                for i, feature in enumerate(CHANNEL_CONFIG[1]):
                    values = window_data[feature].values
                    # 填充缺失值
                    if window_data[feature].isnull().any():
                        if feature == 'delta':
                            values = window_data[feature].fillna(0).values
                        elif feature == 'vix':
                            values = window_data[feature].fillna(20).values
                        elif feature == 'dividend_yield':
                            values = window_data[feature].fillna(0).values
                        elif feature == 'volume':
                            values = window_data[feature].fillna(0).values
                    input_tensor[1, :, i] = torch.tensor(values, dtype=torch.float32)
                
                # 通道2: 市场统计特征
                for i, feature in enumerate(CHANNEL_CONFIG[2]):
                    values = window_data[feature].values
                    # 填充缺失值
                    if window_data[feature].isnull().any():
                        if feature == 'skew':
                            values = window_data[feature].fillna(0).values
                        elif feature == 'kurtosis':
                            values = window_data[feature].fillna(3).values
                        elif feature == 'price_change':
                            values = window_data[feature].fillna(0).values
                        elif feature in ['vol_ma', 'historical_vol']:
                            values = window_data[feature].fillna(window_data['volatility']).values
                    input_tensor[2, :, i] = torch.tensor(values, dtype=torch.float32)
                
                data_input.append(input_tensor)
                
                # 存储原始数据索引
                original_index = window_data.index[0]
                self.sample_indices.append(original_index)
                
                if self.has_labels:
                    # 标签：美式期权的真实价值（每个时间步）
                    labels = torch.tensor(window_data['option_price'].values, dtype=torch.float32)
                    data_target.append(labels)
                    
                    # 处理提前执行决策标签
                    if 'should_exercise' in window_data.columns:
                        should_exercise = torch.tensor(window_data['should_exercise'].values, dtype=torch.float32)
                    else:
                        # 如果没有should_exercise列，根据二叉树模型结果生成
                        should_exercise = torch.zeros(self.seq_len, dtype=torch.float32)
                    data_should_exercise.append(should_exercise)
                    
                    # 参数信息
                    # 确保option_type是数值类型，处理各种可能的输入格式
                    option_type_val = window_data['option_type'].iloc[0]
                    
                    # 处理各种可能的输入格式
                    try:
                        if isinstance(option_type_val, str):
                            # 字符串类型转换
                            option_type_val = option_type_val.strip().lower()
                            if option_type_val in ['call', 'c', '1', 'long']:
                                option_type_val = 1.0
                            elif option_type_val in ['put', 'p', '0', 'short']:
                                option_type_val = 0.0
                            else:
                                # 无法识别的字符串，尝试转换为数值
                                try:
                                    option_type_val = float(option_type_val)
                                except ValueError:
                                    # 默认视为看涨期权
                                    option_type_val = 1.0
                        else:
                            # 非字符串类型，直接转换为float
                            option_type_val = float(option_type_val)
                            # 确保值为0或1
                            if option_type_val not in [0.0, 1.0]:
                                # 四舍五入到最近的整数
                                option_type_val = float(round(option_type_val))
                                # 再次确保值在有效范围内
                                option_type_val = max(0.0, min(1.0, option_type_val))
                    except Exception as e:
                        # 任何异常情况下，默认视为看涨期权
                        option_type_val = 1.0
                    
                    params = {
                        'option_type': option_type_val,
                        'strike': window_data['strike'].iloc[-1],
                        'maturity': window_data['maturity'].iloc[0],
                        'option_id': option_id
                    }
                    data_params.append(params)
        
        self.inputs = torch.stack(data_input)
        if self.has_labels:
            self.targets = torch.stack(data_target)
            self.should_exercise = torch.stack(data_should_exercise) if len(data_should_exercise) > 0 else None
            self.params = data_params
            print(f"生成了 {len(self.inputs)} 个训练样本")
        else:
            self.targets = None
            self.should_exercise = None
            self.params = data_params
            print(f"生成了 {len(self.inputs)} 个预测样本")
            
    def __len__(self):
        return len(self.inputs)
        
    def __getitem__(self, idx):
        if self.has_labels:
            # 返回option_type、should_exercise以及原始价格（如果可用）
            if self.spot_raw is not None and self.strike_raw is not None:
                # 获取当前窗口的原始价格，使用存储的索引
                start_idx = self.sample_indices[idx]  # 使用存储的索引
                spot_raw_tensor = torch.tensor(self.spot_raw[start_idx:start_idx + self.seq_len], dtype=torch.float32)
                strike_raw_tensor = torch.tensor(self.strike_raw[start_idx:start_idx + self.seq_len], dtype=torch.float32)
                return (
                    self.inputs[idx], 
                    self.targets[idx], 
                    torch.tensor(self.params[idx]['option_type'], dtype=torch.float32),
                    self.should_exercise[idx] if self.should_exercise is not None else torch.zeros(self.seq_len),
                    spot_raw_tensor,
                    strike_raw_tensor
                )
            else:
                return (
                    self.inputs[idx], 
                    self.targets[idx], 
                    torch.tensor(self.params[idx]['option_type'], dtype=torch.float32),
                    self.should_exercise[idx] if self.should_exercise is not None else torch.zeros(self.seq_len)
                )
        else:
            # 只返回option_type，确保返回格式统一
            return (
                self.inputs[idx], 
                torch.tensor(self.params[idx]['option_type'], dtype=torch.float32)
            )


def create_american_option_data_loader(csv_path, batch_size=256, seq_len=10, 
                                     num_workers=4, shuffle=True, has_labels=True, data=None, 
                                     feature_scaler=None, target_scaler=None, is_scaled=False):
    """创建美式期权数据加载器"""
    dataset = AmericanOptionDataset(
        csv_path=csv_path,
        data=data,
        seq_len=seq_len,
        has_labels=has_labels,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        is_scaled=is_scaled
    )
    
    if has_labels:
        # 训练模式：返回(inputs, targets, option_type, should_exercise, spot_raw, strike_raw)
        dataloader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            num_workers=num_workers, 
            shuffle=shuffle, 
            drop_last=False
        )
    else:
        # 预测模式：返回(inputs, option_type)
        dataloader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            num_workers=num_workers, 
            shuffle=False, 
            drop_last=False
        )
    
    return dataloader, dataset


def binomial_tree_american_option(S, K, r, q, sigma, T, option_type, num_steps=100):
    """
    使用二叉树模型计算美式期权价值
    
    Args:
        S: 标的资产当前价格
        K: 执行价格
        r: 无风险利率
        q: 连续股息收益率
        sigma: 波动率
        T: 到期时间（年）
        option_type: 0=看跌, 1=看涨
        num_steps: 二叉树步数
        
    Returns:
        美式期权价值
    """
    dt = T / num_steps
    u = np.exp(sigma * np.sqrt(dt))  # 上涨倍数
    d = 1 / u  # 下跌倍数
    disc = np.exp(-r * dt)  # 贴现因子
    p = (np.exp((r - q) * dt) - d) / (u - d)  # 上涨概率
    
    # 创建价格树
    prices = np.zeros((num_steps + 1, num_steps + 1))
    for i in range(num_steps + 1):
        for j in range(i + 1):
            prices[j, i] = S * (u ** (i - j)) * (d ** j)
    
    # 计算到期时期权价值
    option_values = np.zeros((num_steps + 1, num_steps + 1))
    for i in range(num_steps + 1):
        if option_type == 1:  # 看涨期权
            option_values[i, num_steps] = max(prices[i, num_steps] - K, 0)
        else:  # 看跌期权
            option_values[i, num_steps] = max(K - prices[i, num_steps], 0)
    
    # 从后往前计算期权价值
    for i in range(num_steps - 1, -1, -1):
        for j in range(i + 1):
            # 继续持有价值
            continuation_value = disc * (p * option_values[j, i + 1] + (1 - p) * option_values[j + 1, i + 1])
            
            # 立即执行价值
            if option_type == 1:  # 看涨期权
                exercise_value = max(prices[j, i] - K, 0)
            else:  # 看跌期权
                exercise_value = max(K - prices[j, i], 0)
            
            # 选择最优策略，确保期权价值不为负
            option_values[j, i] = max(continuation_value, exercise_value, 0.0)
    
    return option_values[0, 0]


def generate_synthetic_american_data(num_options=1000, num_time_steps=50, seq_len=10):
    """
    生成合成美式期权数据用于测试，更符合实际金融市场情况
    
    Args:
        num_options: 期权数量
        num_time_steps: 每个期权的时间步数
        seq_len: 序列长度
        
    Returns:
        DataFrame格式的数据
    """
    np.random.seed(42)  # 设置随机种子，确保结果可复现
    data_list = []
    
    for option_id in range(num_options):
        # 随机生成期权参数 - 使用更符合实际市场的范围
        option_type = np.random.choice([0, 1], p=[0.5, 0.5])  # 0=看跌, 1=看涨，均衡分布
        
        # 标的资产价格范围：更真实的股票价格范围
        spot_initial = np.random.uniform(50, 200)  # 从50到200，更符合实际股票价格
        
        # 执行价格：更合理的范围，避免极端的实值或虚值期权
        # 生成moneyness在0.8到1.2之间，更符合实际交易的期权
        moneyness_initial = np.random.uniform(0.8, 1.2)
        strike = spot_initial / moneyness_initial
        
        # 波动率：更符合实际市场的范围
        volatility = np.random.uniform(0.1, 0.4)  # 10%到40%，更符合实际波动率
        
        # 无风险利率：更符合实际市场的范围
        interest_rate = np.random.uniform(0.01, 0.06)  # 1%到6%，更符合实际利率
        
        # 股息收益率：更合理的范围
        dividend_yield = np.random.uniform(0, 0.03)  # 0%到3%，更符合实际股息率
        
        # 到期时间：更合理的范围
        maturity = np.random.uniform(0.1, 2.0)  # 1.2个月到2年，更符合实际期权期限
        
        # 生成价格路径 (几何布朗运动，更真实的价格走势)
        dt = maturity / num_time_steps
        prices = [spot_initial]
        
        # 生成更真实的价格路径，考虑不同的市场状态
        # 随机选择市场状态：牛市、熊市或震荡市
        market_state = np.random.choice(['bull', 'bear', 'sideways'], p=[0.3, 0.3, 0.4])
        
        for t in range(1, num_time_steps):
            # 根据市场状态调整价格路径
            if market_state == 'bull':
                # 牛市：轻微上升趋势
                drift = (interest_rate - dividend_yield - 0.5 * volatility**2) * dt + 0.001
            elif market_state == 'bear':
                # 熊市：轻微下降趋势
                drift = (interest_rate - dividend_yield - 0.5 * volatility**2) * dt - 0.001
            else:
                # 震荡市：无明显趋势
                drift = (interest_rate - dividend_yield - 0.5 * volatility**2) * dt
            
            dW = np.random.normal(0, np.sqrt(dt))
            price_t = prices[-1] * np.exp(drift + volatility * dW)
            prices.append(price_t)
        
        # 生成VIX数据：与波动率相关，更真实
        base_vix = 15 + volatility * 50  # VIX与波动率相关
        
        # 为每个时间步创建记录
        for t in range(num_time_steps):
            time_to_maturity = maturity - t * dt
            spot = prices[t]
            
            # 计算当前moneyness
            moneyness = spot / strike
            
            if time_to_maturity > 1e-8:  # 避免到期时间为0的情况
                # 使用二叉树模型计算美式期权价值
                option_price = binomial_tree_american_option(
                    S=spot,
                    K=strike,
                    r=interest_rate,
                    q=dividend_yield,
                    sigma=volatility,
                    T=time_to_maturity,
                    option_type=option_type,
                    num_steps=50  # 使用50步二叉树，平衡精度和速度
                )
            else:
                # 到期时期权价值
                if option_type == 1:  # 看涨期权
                    option_price = max(spot - strike, 0)
                else:  # 看跌期权
                    option_price = max(strike - spot, 0)
            
            # 其他特征：更合理的生成方式
            
            # VIX：与波动率相关，并有一定的随机性
            vix = base_vix + np.random.normal(0, 2)  # VIX围绕基础值波动
            vix = max(vix, 10)  # 确保VIX不会过低
            
            # 交易量：与期权价格和moneyness相关，更合理的生成方式
            # 实值期权和近到期期权交易量更大
            volume_base = 100 + option_price * 10  # 价格越高，交易量越大
            volume_factor = 2.0 if (0.95 <= moneyness <= 1.05) else 1.0  # 平值期权交易量更大
            volume_factor *= (2.0 - time_to_maturity / maturity)  # 近到期期权交易量更大
            volume = np.random.poisson(volume_base * volume_factor)
            
            # 计算希腊字母 (更准确的计算)
            if time_to_maturity > 1e-8:
                d1 = (np.log(spot/strike) + (interest_rate - dividend_yield + 0.5*volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
                d2 = d1 - volatility * np.sqrt(time_to_maturity)
                if option_type == 1:  # 看涨期权
                    delta = np.exp(-dividend_yield * time_to_maturity) * norm.cdf(d1)
                else:  # 看跌期权
                    delta = -np.exp(-dividend_yield * time_to_maturity) * norm.cdf(-d1)
            else:
                # 到期时的delta
                if option_type == 1:
                    delta = 1.0 if spot > strike else 0.0
                else:
                    delta = -1.0 if spot < strike else 0.0
            
            # 期权Delta：确保在合理范围内
            delta = max(min(delta, 1.0), -1.0)
            
            # 其他希腊字母：简化计算
            gamma = 0.0
            theta = 0.0
            vega = 0.0
            if time_to_maturity > 1e-8:
                gamma = np.exp(-dividend_yield * time_to_maturity) * norm.pdf(d1) / (spot * volatility * np.sqrt(time_to_maturity))
                theta = - (spot * volatility * np.exp(-dividend_yield * time_to_maturity) * norm.pdf(d1)) / (2 * np.sqrt(time_to_maturity))
                vega = spot * np.exp(-dividend_yield * time_to_maturity) * norm.pdf(d1) * np.sqrt(time_to_maturity)
            
            # Skew和Kurtosis：更合理的生成
            skew = np.random.normal(0, 0.1)  # 偏度
            kurtosis = np.random.normal(3, 0.5)  # 峰度，接近正态分布
            
            data_list.append({
                'optID': option_id,
                'option_type': option_type,
                'spot': spot,
                'strike': strike,
                'volatility': volatility,
                'interest_rate': interest_rate,
                'dividend_yield': dividend_yield,
                'time_to_maturity': time_to_maturity,
                'maturity': maturity,
                'moneyness': moneyness,
                'option_price': option_price,
                'vix': vix,
                'volume': volume,
                'delta': delta,
                'gamma': gamma,
                'theta': theta,
                'vega': vega,
                'skew': skew,
                'kurtosis': kurtosis,
                'time': t,
                'market_state': market_state  # 新增：市场状态
            })
    
    df = pd.DataFrame(data_list)
    
    # 数据后处理：确保数据合理性
    df['option_price'] = df['option_price'].clip(lower=0.0)
    df['volume'] = df['volume'].clip(lower=0)
    
    # 保存生成的数据用于调试
    if num_options < 1000:  # 仅在生成少量数据时保存
        df.to_csv('synthetic_american_data.csv', index=False)
        print(f"生成了 {len(df)} 条记录，保存到 synthetic_american_data.csv")
    
    return df


if __name__ == '__main__':
    # 生成测试数据
    print("生成合成美式期权数据...")
    synthetic_data = generate_synthetic_american_data(num_options=100, num_time_steps=30)
    
    # 保存数据
    synthetic_data.to_csv('synthetic_american_data.csv', index=False)
    print(f"生成了 {len(synthetic_data)} 条记录")
    
    # 测试数据加载器
    dataloader, dataset = create_american_option_data_loader(
        'synthetic_american_data.csv', 
        batch_size=32, 
        seq_len=10
    )
    
    # 获取一个批次
    for batch_idx, (inputs, targets, params) in enumerate(dataloader):
        print(f"批次 {batch_idx}:")
        print(f"输入形状: {inputs.shape}")  # [32, 3, 10, 5]
        print(f"目标形状: {targets.shape}")  # [32, 10]
        print(f"参数示例: {params[0]}")
        break