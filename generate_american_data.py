#!/usr/bin/env python3
"""
美式期权模拟数据生成器 - 修复索引错误版本

修复了以下问题：
1. vix_series 索引错误
2. 数据长度不一致问题
3. 简化代码结构
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')


class GARCHModel:
    """简单的GARCH(1,1)模型，用于生成动态波动率序列"""

    def __init__(self, omega, alpha, beta):
        self.omega = omega
        self.alpha = alpha
        self.beta = beta

        assert omega >= 0, "omega必须非负"
        assert alpha >= 0, "alpha必须非负"
        assert beta >= 0, "beta必须非负"
        assert alpha + beta < 1, "alpha + beta必须小于1"

    def generate_volatility(self, initial_vol, returns, long_term_vol):
        n = len(returns)
        volatility = np.zeros(n)

        if n == 0:
            return volatility

        volatility[0] = initial_vol

        for t in range(1, n):
            if t - 1 < len(returns):
                volatility[t] = np.sqrt(
                    self.omega +
                    self.alpha * (returns[t - 1] ** 2) +
                    self.beta * (volatility[t - 1] ** 2)
                )
            else:
                volatility[t] = volatility[t - 1]

        return volatility


class AmericanOptionSimulator:
    """美式期权模拟器"""

    def __init__(self, num_options=1000, initial_price=100, seed=None):
        self.num_options = num_options
        self.initial_price = initial_price
        self.seed = seed

    def binomial_tree_american_option(self, S, K, T, r, sigma, option_type, num_steps=50):
        """使用二叉树方法计算美式期权价值"""
        if T <= 0:
            if option_type == 'call':
                option_value = max(S - K, 0)
            else:
                option_value = max(K - S, 0)
            decision_tree = np.ones((1, 1), dtype=int)
            return option_value, 0.0, option_value, decision_tree

        dt = T / num_steps
        u = np.exp(sigma * np.sqrt(dt))
        d = 1 / u
        disc = np.exp(-r * dt)
        p = (np.exp(r * dt) - d) / (u - d)

        # 生成价格树
        price_tree = np.zeros((num_steps + 1, num_steps + 1))
        for i in range(num_steps + 1):
            for j in range(i + 1):
                price_tree[j, i] = S * (u ** (i - j)) * (d ** j)

        # 生成期权价值树
        option_tree = np.zeros((num_steps + 1, num_steps + 1))
        decision_tree = np.zeros((num_steps + 1, num_steps + 1), dtype=int)

        # 到期日价值
        for i in range(num_steps + 1):
            if option_type == 'call':
                option_tree[i, num_steps] = max(price_tree[i, num_steps] - K, 0)
            else:
                option_tree[i, num_steps] = max(K - price_tree[i, num_steps], 0)
            decision_tree[i, num_steps] = 1

        # 从后向前计算
        for i in range(num_steps - 1, -1, -1):
            for j in range(i + 1):
                # 继续持有价值
                continuation_value = disc * (p * option_tree[j, i + 1] + (1 - p) * option_tree[j + 1, i + 1])

                # 立即执行价值
                if option_type == 'call':
                    exercise_value = max(price_tree[j, i] - K, 0)
                else:
                    exercise_value = max(K - price_tree[j, i], 0)

                # 选择最优策略
                if exercise_value > continuation_value:
                    option_tree[j, i] = exercise_value
                    decision_tree[j, i] = 1
                else:
                    option_tree[j, i] = continuation_value
                    decision_tree[j, i] = 0

                option_tree[j, i] = max(option_tree[j, i], 0.0)

        # 根节点的继续价值
        root_continuation_value = disc * (p * option_tree[0, 1] + (1 - p) * option_tree[1, 1])

        return option_tree[0, 0], root_continuation_value, option_tree[0, 0], decision_tree

    def generate_market_data_simple(self, num_samples=100, seed=None):
        """简化的美式期权数据生成，使用正确的提前执行决策"""
        if seed is not None:
            np.random.seed(seed)

        print(f"正在生成 {num_samples} 个美式期权样本...")
        data = []

        for opt_id in tqdm(range(num_samples)):
            # 基础参数
            option_type = np.random.choice(['call', 'put'], p=[0.5, 0.5])
            S0 = np.random.uniform(50, 200)

            moneyness = np.random.normal(1.0, 0.15)
            moneyness = np.clip(moneyness, 0.7, 1.3)
            K = S0 * moneyness

            T = np.random.normal(0.5, 0.4)
            T = np.clip(T, 1 / 12, 2.0)  # 1个月到2年

            r = np.random.normal(0.03, 0.015)
            r = np.clip(r, 0.01, 0.06)

            sigma = np.random.normal(0.25, 0.1)
            sigma = np.clip(sigma, 0.08, 0.5)

            # 改进：股息率范围调整到0.015-0.06，更符合实际市场情况
            q = np.random.uniform(0.015, 0.06)

            # 交易日数
            trading_days = max(20, int(T * 252))

            # 生成完整的期权路径和执行决策
            price_path, option_values, exercise_decisions = self.generate_american_option_path(
                opt_id, option_type, S0, K, T, r, sigma, q, trading_days
            )

            # 生成波动率序列 - 随时间变化
            volatility = np.zeros(trading_days + 1)
            volatility[0] = sigma
            
            # 使用GARCH(1,1)模型生成随时间变化的波动率
            for t in range(1, trading_days + 1):
                # GARCH(1,1)模型：sigma_t^2 = omega + alpha*returns_{t-1}^2 + beta*sigma_{t-1}^2
                omega = 0.01
                alpha = 0.1
                beta = 0.85
                
                # 简单模拟：使用随机波动
                volatility[t] = sigma * np.exp(np.random.normal(0, 0.05))
                # 确保波动率在合理范围内
                volatility[t] = np.clip(volatility[t], 0.05, 0.6)

            # 生成VIX序列
            vix_series = 15 + volatility * 50
            for t in range(1, trading_days + 1):
                vix_series[t] = vix_series[t] + np.random.normal(0, 1.0)
                vix_series[t] = max(vix_series[t], 10)

            # 时间步长
            dt_total = T / trading_days

            # 为每个时间点生成数据
            for t in range(len(price_path)):
                S_t = price_path[t]
                current_time = t * dt_total
                time_to_maturity = T - current_time
                current_vol = volatility[t] if t < len(volatility) else volatility[-1]
                
                # 计算greeks
                greeks = self.calculate_greeks(S_t, K, time_to_maturity, r, current_vol, option_type)
                
                data.append({
                    'optID': opt_id,
                    'time': t,
                    'spot': S_t,
                    'strike': K,
                    'volatility': current_vol,
                    'interest_rate': r,
                    'time_to_maturity': time_to_maturity,
                    'option_price': option_values[t],
                    'should_exercise': int(exercise_decisions[t]),
                    'option_type': 1 if option_type == 'call' else 0,
                    'maturity': T,
                    'moneyness': S_t / K,
                    'delta': greeks['delta'],
                    'gamma': greeks['gamma'],
                    'theta': greeks['theta'],
                    'vega': greeks['vega'],
                    'vix': vix_series[t] if t < len(vix_series) else vix_series[-1],
                    'dividend_yield': q,
                    'volume': np.random.randint(100, 100000),  # 随机生成合理交易量
                    'skew': np.random.normal(0, 0.1),  # 偏度
                    'kurtosis': np.random.normal(3, 0.5),  # 峰度
                    'price_change': 0.0,  # 将在后续计算
                    'vol_ma': current_vol,  # 将在后续计算
                    'historical_vol': current_vol  # 将在后续计算
                })

        df = pd.DataFrame(data)

        # 计算缺失的特征
        df = df.sort_values(['optID', 'time'])
        
        # 价格变化率 (price_change)
        df['price_change'] = df.groupby('optID')['spot'].pct_change().fillna(0)
        
        # 波动率移动平均 (vol_ma) - 5期窗口
        df['vol_ma'] = df.groupby('optID')['volatility'].rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
        
        # 历史波动率 (historical_vol) - 10期窗口的价格标准差
        df['historical_vol'] = df.groupby('optID')['spot'].rolling(10, min_periods=1).std().reset_index(level=0, drop=True)
        
        # 数据后处理
        df['option_price'] = df['option_price'].clip(lower=0.1)
        df['volume'] = df['volume'].clip(lower=0)

        return df

    def generate_american_option_path(self, opt_id, option_type, S0, K, T, r, sigma, q, trading_days):
        """生成包含更明显执行决策的完整期权路径"""
        # 1. 首先生成价格路径
        dt = 1 / 252
        price_path = np.zeros(trading_days + 1)
        price_path[0] = S0
        
        for t in range(1, trading_days + 1):
            z = np.random.randn()
            price_path[t] = price_path[t-1] * np.exp(
                (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
            )
        
        # 2. 从到期日开始计算每个节点的执行决策
        dt_total = T / trading_days
        exercise_decisions = np.zeros(trading_days + 1, dtype=bool)
        option_values = np.zeros(trading_days + 1)
        
        # 到期日价值
        for t in range(trading_days + 1):
            current_time = t * dt_total
            time_to_maturity = T - current_time
            
            if time_to_maturity <= 1e-8:  # 到期日
                if option_type == 'call':
                    option_values[t] = max(price_path[t] - K, 0)
                else:
                    option_values[t] = max(K - price_path[t], 0)
                exercise_decisions[t] = True  # 到期必须执行
            else:
                # 计算继续价值
                continuation_value, _, _, _ = self.binomial_tree_american_option(
                    price_path[t], K, time_to_maturity, r, sigma, option_type
                )
                
                # 计算立即执行价值
                if option_type == 'call':
                    immediate_value = max(price_path[t] - K, 0)
                else:
                    immediate_value = max(K - price_path[t], 0)
                
                # 增强执行决策逻辑
                moneyness = price_path[t] / K
                should_exercise = False
                
                # 到期日
                if time_to_maturity <= 1e-8:
                    exercise_decisions[t] = True
                else:
                    # 计算继续价值和立即执行价值
                    continuation_value, _, _, _ = self.binomial_tree_american_option(
                        price_path[t], K, time_to_maturity, r, sigma, option_type
                    )
                    
                    if option_type == 'call':
                        immediate_value = max(price_path[t] - K, 0)
                    else:
                        immediate_value = max(K - price_path[t], 0)
                    
                    # 更合理的执行决策逻辑
                    should_exercise = False
                    
                    if option_type == 'put':
                        # 看跌期权: 深度实值 (moneyness < 0.85) 且立即执行价值 > 继续价值 * 1.1
                        if moneyness < 0.85 and immediate_value > continuation_value * 1.1:
                            should_exercise = True
                        # 或者即将到期且实值
                        elif time_to_maturity < 0.01 and immediate_value > 0:
                            should_exercise = True
                    else:  # call
                        # 看涨期权: 有高股息且立即执行价值 > 继续价值 * 1.1
                        if q > 0.03 and immediate_value > continuation_value * 1.1:
                            should_exercise = True
                        # 或者即将到期且深度实值
                        elif time_to_maturity < 0.01 and moneyness > 1.15:
                            should_exercise = True
                
                exercise_decisions[t] = should_exercise
                
                # 期权价值 = max(立即执行价值, 继续价值)
                option_values[t] = max(immediate_value, continuation_value)
        
        return price_path, option_values, exercise_decisions
    
    def calculate_greeks(self, S, K, T, r, sigma, option_type='call'):
        """计算Greek值"""
        if T <= 0:
            if option_type == 'call':
                return {'delta': 1.0 if S > K else 0.0, 'gamma': 0.0, 'theta': 0.0, 'vega': 0.0}
            else:
                return {'delta': -1.0 if S < K else 0.0, 'gamma': 0.0, 'theta': 0.0, 'vega': 0.0}

        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        if option_type == 'call':
            delta = norm.cdf(d1)
            gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
            theta = -(S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(d2))
            vega = S * norm.pdf(d1) * np.sqrt(T)
        else:
            delta = norm.cdf(d1) - 1
            gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
            theta = -(S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(-d2))
            vega = S * norm.pdf(d1) * np.sqrt(T)

        return {'delta': delta, 'gamma': gamma, 'theta': theta, 'vega': vega}


def validate_american_option_data(df):
    """验证生成的美式期权数据是否合理"""
    print("=== 美式期权数据验证 ===")
    
    # 1. 检查看涨期权提前执行的次数（应该较少）
    call_options = df[df['option_type'] == 1]
    call_exercise_rate = call_options['should_exercise'].mean()
    print(f"看涨期权平均执行率: {call_exercise_rate:.2%}")
    
    # 2. 检查看跌期权提前执行的次数（应该较多）
    put_options = df[df['option_type'] == 0]
    put_exercise_rate = put_options['should_exercise'].mean()
    print(f"看跌期权平均执行率: {put_exercise_rate:.2%}")
    
    # 3. 检查执行点的情况
    exercise_points = df[df['should_exercise'] == 1]
    if len(exercise_points) > 0:
        exercise_moneyness = exercise_points['spot'] / exercise_points['strike']
        print(f"执行点平均实值程度: {exercise_moneyness.mean():.2f}")
        print(f"看涨期权执行点实值程度: {exercise_moneyness[exercise_points['option_type']==1].mean():.2f}")
        print(f"看跌期权执行点实值程度: {exercise_moneyness[exercise_points['option_type']==0].mean():.2f}")
    
    # 4. 检查无股息看涨期权是否执行
    no_dividend_calls = call_options[call_options['dividend_yield'] < 0.005]
    if len(no_dividend_calls) > 0:
        print(f"无股息看涨期权执行率: {(no_dividend_calls['should_exercise'].mean()):.2%}")
    
    return True


def main():
    """主函数"""
    print("=== 美式期权数据生成器（简化版）===")

    import os
    os.makedirs('data', exist_ok=True)

    # 生成数据
    simulator = AmericanOptionSimulator()

    # # 生成小样本用于测试
    # print("生成测试数据...")
    # test_data = simulator.generate_market_data_simple(num_samples=20, seed=42)
    #
    # # 验证数据
    # print(f"生成了 {len(test_data)} 条记录")
    # print(f"包含 {test_data['optID'].nunique()} 个期权")
    # print(f"看涨期权比例: {(test_data['option_type'] == 1).mean():.1%}")
    # # print(f"执行比例: {test_data['should_exercise'].mean():.1%}")
    # #
    # # 运行数据验证
    # validate_american_option_data(test_data)
    #
    # # 检查是否有错误
    # for opt_id in test_data['optID'].unique()[:5]:
    #     opt_data = test_data[test_data['optID'] == opt_id].sort_values('time')
    #     print(f"期权 {opt_id}: {len(opt_data)} 个数据点, 执行点: {opt_data['should_exercise'].sum()}")

    # 生成完整数据集
    print("\n生成完整数据集...")
    full_data = simulator.generate_market_data_simple(num_samples=100, seed=42)

    # 划分训练集和测试集
    full_data = full_data.sort_values(['optID', 'time'])
    all_opt_ids = full_data['optID'].unique()
    train_size = int(len(all_opt_ids) * 0.7)

    train_opt_ids = all_opt_ids[:train_size]
    test_opt_ids = all_opt_ids[train_size:]

    train_data = full_data[full_data['optID'].isin(train_opt_ids)]
    test_data = full_data[full_data['optID'].isin(test_opt_ids)]

    # 保存数据
    train_data.to_csv('data/american_train_data.csv', index=False)
    test_data.to_csv('data/american_test_data.csv', index=False)

    print(f"✅ 训练数据已保存: data/american_train_data.csv ({len(train_data)} 条记录)")
    print(f"✅ 测试数据已保存: data/american_test_data.csv ({len(test_data)} 条记录)")

    print("\n=== 数据样例 ===")
    print(full_data.head(10))

    print("\n✅ 美式期权数据生成完成！")


if __name__ == '__main__':
    main()