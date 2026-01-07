# 统一的特征配置

# 用于模型训练和测试的特征列表
# config.py - 修正版本
FEATURE_COLUMNS = [
    'spot', 'strike', 'volatility', 'interest_rate', 'time_to_maturity',
    'moneyness', 'delta', 'vix', 'dividend_yield', 'volume',
    'skew', 'kurtosis', 'price_change', 'vol_ma', 'historical_vol'
    # 移除 maturity，因为它和 time_to_maturity 重复
]
# 目标变量
TARGET_COLUMN = 'option_price'

# 必要的额外列（非特征，用于数据处理）
REQUIRED_COLUMNS = [
    'optID', 'time', 'option_type', 'option_price', 'should_exercise',
    'maturity'  # 添加这个
]

# 通道配置 - 定义每个通道使用的特征
# 每个通道5个特征，通道0包含maturity

CHANNEL_CONFIG = {  # 修正变量名，去掉多余的"C"
    0: ['spot', 'strike', 'volatility', 'interest_rate', 'time_to_maturity'],
    1: ['moneyness', 'delta', 'vix', 'dividend_yield', 'volume'],
    2: ['skew', 'kurtosis', 'price_change', 'vol_ma', 'historical_vol']
}
# 标准化配置
NORMALIZATION_CONFIG = {
    'method': 'robust',  # 使用robust标准化方法
    'feature_scaler_path': 'model/feature_scaler.pkl',
    'target_scaler_path': 'model/target_scaler.pkl'
}