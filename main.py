import os
import akshare as ak
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import yfinance as yf # 需要在 action 中添加这个包
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# --- 1. Transformer 特征提取器 ---
class TransformerExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        self.window_size = 10  # 观察过去10天的序列
        self.num_features = 8  # OHLCV + 3项技术指标
        
        # Transformer 层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.num_features, nhead=4, dim_feedforward=256, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # 展平后进入全连接层
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.num_features * self.window_size + 3, features_dim), # +3 是账户状态
            nn.ReLU()
        )

    def forward(self, observations):
        # 拆分时间序列特征和账户状态特征
        # observations 形状: [batch, window_size * num_features + 3]
        ts_data = observations[:, :80].view(-1, 10, 8)
        acc_data = observations[:, 80:]
        
        # 过 Transformer
        ts_feat = self.transformer(ts_data)
        
        # 合并特征
        combined = torch.cat([ts_feat.reshape(ts_feat.size(0), -1), acc_data], dim=1)
        return self.fc(combined)

# --- 2. A 股 T+1 交易环境 ---
class CSSCEnv(gym.Env):
    def __init__(self, df, initial_balance=100000):
        super().__init__()
        self.df = df
        self.initial_balance = initial_balance
        self.window_size = 10
        
        # 动作: 0=观望, 1=买入, 2=卖出
        self.action_space = spaces.Discrete(3)
        # 观测: 10天*8特征 + 余额 + 可卖持仓 + 锁定持仓 = 83
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(83,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.balance = self.initial_balance
        self.shares_available = 0
        self.shares_locked = 0
        self.current_step = self.window_size
        return self._get_obs(), {}

    def _get_obs(self):
        window = self.df.iloc[self.current_step-10:self.current_step]
        # 选取 OHLCV + 指标
        features = window[['open', 'high', 'low', 'close', 'volume', 'rsi', 'macd', 'ma5']].values.flatten()
        acc_status = np.array([self.balance/100000, self.shares_available/1000, self.shares_locked/1000])
        return np.concatenate([features, acc_status]).astype(np.float32)

    def step(self, action):
        # T+1 逻辑
        self.shares_available += self.shares_locked
        self.shares_locked = 0
        
        price = self.df.iloc[self.current_step]['close']
        pre_nav = self.balance + (self.shares_available + self.shares_locked) * price
        
        if action == 1 and self.balance > price * 105: # 买入
            num = (self.balance * 0.999) // (price * 100) * 100
            self.balance -= num * price * 1.0003
            self.shares_locked = num
        elif action == 2 and self.shares_available > 0: # 卖出
            self.balance += self.shares_available * price * 0.9987
            self.shares_available = 0

        self.current_step += 1
        done = self.current_step >= len(self.df) - 1
        
        post_nav = self.balance + (self.shares_available + self.shares_locked) * price
        reward = (post_nav - pre_nav) / pre_nav if pre_nav != 0 else 0
        
        return self._get_obs(), reward, done, False, {"nav": post_nav}

# --- 3. 数据预处理 ---
def prepare_data():
    print("正在从 Yahoo Finance 获取数据...")
    # 600150 在雅虎财经的代码是 600150.SS (上证)
    symbol = "600150.SS"
    df = yf.download(symbol, start="2016-01-01")
    
    # 将格式转换为我们脚本需要的格式
    df = df.reset_index()
    df.columns = ['date', 'close', 'high', 'low', 'open', 'volume'] # 简化列名
    
    # 计算涨跌幅
    df['pct_chg'] = df['close'].pct_change() * 100
    
    # 增加技术指标 (和之前逻辑一样)
    df['ma5'] = df['close'].rolling(5).mean()
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['rsi'] = 100 - (100 / (1 + gain/loss))
    df['macd'] = df['close'].ewm(span=12).mean() - df['close'].ewm(span=26).mean()
    
    df = df.fillna(0)
    # 归一化
    cols = ['open', 'high', 'low', 'close', 'volume', 'rsi', 'macd', 'ma5']
    df[cols] = (df[cols] - df[cols].mean()) / df[cols].std()
    
    # 雅虎数据没有 date 字符串，转一下方便后面切片
    df['date'] = df['date'].dt.strftime('%Y-%m-%d')
    
    return df
# --- 4. 执行 ---
if __name__ == "__main__":
    df = prepare_data()
    train_df = df[df['date'] < '2023-01-01'].reset_index(drop=True)
    test_df = df[df['date'] >= '2023-01-01'].reset_index(drop=True)

    env = CSSCEnv(train_df)
    
    # 配置 SB3 使用 Transformer 提取器
    policy_kwargs = dict(
        features_extractor_class=TransformerExtractor,
        features_extractor_kwargs=dict(features_dim=128),
    )

    model = PPO("MlpPolicy", env, policy_kwargs=policy_kwargs, verbose=1)
    print("开始训练 (PPO + Transformer)...")
    model.learn(total_timesteps=100000)

    # 测试
    test_env = CSSCEnv(test_df)
    obs, _ = test_env.reset()
    navs = []
    for _ in range(len(test_df)-12):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = test_env.step(action)
        navs.append(info['nav'])

    plt.figure(figsize=(10, 6))
    plt.plot(navs)
    plt.title("Transformer-PPO Backtest: CSSC (600150)")
    plt.savefig("result.png")