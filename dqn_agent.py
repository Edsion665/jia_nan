import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import copy
from collections import deque

from dqn_model import DQNNetwork, DuelingDQN, NoisyDQN, create_dqn_model
from replay_buffer import ReplayBuffer, PrioritizedReplayBuffer, RainbowBuffer, create_replay_buffer

class DQNAgent:
    """
    DQN智能体
    实现Deep Q-Network算法用于机械臂避障
    """
    
    def __init__(self, state_dim, action_dim, config=None):
        """
        初始化DQN智能体
        
        Args:
            state_dim: 状态空间维度
            action_dim: 动作空间维度  
            config: 配置字典
        """
        # 默认配置
        default_config = {
            'lr': 1e-3,
            'gamma': 0.99,
            'epsilon_start': 1.0,
            'epsilon_end': 0.01,
            'epsilon_decay': 0.995,
            'target_update_freq': 1000,
            'batch_size': 64,
            'buffer_size': 100000,
            'model_type': 'dqn',
            'buffer_type': 'simple',
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'double_dqn': True,
            'gradient_clipping': True,
            'max_grad_norm': 10.0,
            'seed': None
        }
        
        self.config = {**default_config, **(config or {})}
        
        # 设置随机种子
        if self.config['seed'] is not None:
            self._set_seed(self.config['seed'])
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = torch.device(self.config['device'])
        
        # 创建网络
        self.q_network = create_dqn_model(
            self.config['model_type'], 
            state_dim, 
            action_dim
        ).to(self.device)
        
        self.target_network = create_dqn_model(
            self.config['model_type'], 
            state_dim, 
            action_dim
        ).to(self.device)
        
        # 初始化目标网络
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        # 优化器
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.config['lr'])
        
        # 经验回放缓冲区
        buffer_config = {
            'capacity': self.config['buffer_size'],
            'seed': self.config['seed']
        }
        self.replay_buffer = create_replay_buffer(self.config['buffer_type'], **buffer_config)
        
        # 探索参数
        self.epsilon = self.config['epsilon_start']
        self.epsilon_decay = self.config['epsilon_decay']
        self.epsilon_min = self.config['epsilon_end']
        
        # 训练统计
        self.step_count = 0
        self.episode_count = 0
        self.losses = deque(maxlen=1000)
        self.rewards = deque(maxlen=100)
        
        print(f"DQN Agent initialized with {self.config['model_type']} model on {self.device}")
    
    def _set_seed(self, seed):
        """设置随机种子"""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
    
    def select_action(self, state, training=True):
        """
        选择动作
        
        Args:
            state: 当前状态
            training: 是否在训练模式
            
        Returns:
            选择的动作
        """
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        # 对于NoisyDQN，不需要epsilon-greedy
        if isinstance(self.q_network, NoisyDQN):
            with torch.no_grad():
                q_values = self.q_network(state)
                action = q_values.max(1)[1].item()
            return action
        
        # epsilon-greedy策略
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        else:
            with torch.no_grad():
                q_values = self.q_network(state)
                action = q_values.max(1)[1].item()
            return action
    
    def select_continuous_action(self, state, training=True):
        """
        为连续动作空间选择动作
        将离散Q值转换为连续动作
        
        Args:
            state: 当前状态
            training: 是否在训练模式
            
        Returns:
            连续动作向量
        """
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.q_network(state)
        
        # 将Q值转换为动作概率分布
        action_probs = F.softmax(q_values, dim=1)
        
        # 为每个关节生成连续动作
        actions = []
        for i in range(self.action_dim):
            # 使用概率分布采样或选择最大值
            if training and random.random() < self.epsilon:
                action = np.random.uniform(-0.1, 0.1)  # 随机探索
            else:
                # 将概率映射到动作范围 [-0.1, 0.1]
                prob = action_probs[0, i].item()
                action = (prob - 0.5) * 0.2  # 映射到 [-0.1, 0.1]
            actions.append(action)
        
        return np.array(actions)
    
    def store_experience(self, state, action, reward, next_state, done):
        """存储经验"""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def update(self):
        """更新网络"""
        if not self.replay_buffer.is_ready(self.config['batch_size']):
            return None
        
        # 采样经验
        if isinstance(self.replay_buffer, PrioritizedReplayBuffer):
            states, actions, rewards, next_states, dones, indices, weights = \
                self.replay_buffer.sample(self.config['batch_size'])
            weights = torch.FloatTensor(weights).to(self.device)
        elif isinstance(self.replay_buffer, RainbowBuffer):
            states, actions, rewards, next_states, dones, indices, weights = \
                self.replay_buffer.sample(self.config['batch_size'])
            weights = torch.FloatTensor(weights).to(self.device)
        else:
            states, actions, rewards, next_states, dones = \
                self.replay_buffer.sample(self.config['batch_size'])
            weights = None
            indices = None
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # 计算当前Q值
        current_q_values = self.q_network(states)
        
        # 对于连续动作，需要特殊处理
        if len(actions.shape) > 1:  # 连续动作
            # 使用动作值作为索引可能不合适，这里使用平均Q值
            current_q_values = current_q_values.mean(dim=1, keepdim=True)
        else:  # 离散动作
            current_q_values = current_q_values.gather(1, actions.long().unsqueeze(1))
        
        # 计算目标Q值
        with torch.no_grad():
            if self.config['double_dqn']:
                # Double DQN
                next_actions = self.q_network(next_states).max(1)[1].unsqueeze(1)
                next_q_values = self.target_network(next_states).gather(1, next_actions)
            else:
                # 标准DQN
                next_q_values = self.target_network(next_states).max(1)[0].unsqueeze(1)
            
            target_q_values = rewards.unsqueeze(1) + \
                             (self.config['gamma'] * next_q_values * (~dones).unsqueeze(1))
        
        # 计算损失
        if weights is not None:
            # 优先经验回放的加权损失
            td_errors = current_q_values - target_q_values
            loss = (weights.unsqueeze(1) * td_errors.pow(2)).mean()
            
            # 更新优先级
            priorities = td_errors.abs().detach().cpu().numpy().flatten()
            self.replay_buffer.update_priorities(indices, priorities)
        else:
            loss = F.mse_loss(current_q_values, target_q_values)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪
        if self.config['gradient_clipping']:
            torch.nn.utils.clip_grad_norm_(
                self.q_network.parameters(), 
                self.config['max_grad_norm']
            )
        
        self.optimizer.step()
        
        # 更新目标网络
        self.step_count += 1
        if self.step_count % self.config['target_update_freq'] == 0:
            self.update_target_network()
        
        # 更新epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        # 重置噪声（如果使用NoisyDQN）
        if isinstance(self.q_network, NoisyDQN):
            self.q_network.reset_noise()
            self.target_network.reset_noise()
        
        # 记录损失
        self.losses.append(loss.item())
        
        return loss.item()
    
    def update_target_network(self):
        """更新目标网络"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def save_model(self, filepath):
        """保存模型"""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'step_count': self.step_count,
            'episode_count': self.episode_count,
            'epsilon': self.epsilon
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """加载模型"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        self.step_count = checkpoint.get('step_count', 0)
        self.episode_count = checkpoint.get('episode_count', 0)
        self.epsilon = checkpoint.get('epsilon', self.epsilon_min)
        
        print(f"Model loaded from {filepath}")
    
    def get_stats(self):
        """获取训练统计信息"""
        return {
            'step_count': self.step_count,
            'episode_count': self.episode_count,
            'epsilon': self.epsilon,
            'avg_loss': np.mean(self.losses) if self.losses else 0,
            'avg_reward': np.mean(self.rewards) if self.rewards else 0,
            'buffer_size': len(self.replay_buffer)
        }
    
    def set_eval_mode(self):
        """设置为评估模式"""
        self.q_network.eval()
        self.target_network.eval()
    
    def set_train_mode(self):
        """设置为训练模式"""
        self.q_network.train()
        self.target_network.eval()  # 目标网络始终为评估模式

class ContinuousDQNAgent(DQNAgent):
    """
    连续动作空间的DQN智能体
    使用动作离散化或其他方法处理连续动作
    """
    
    def __init__(self, state_dim, action_dim, action_bounds, n_actions_per_dim=11, config=None):
        """
        初始化连续DQN智能体
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度（关节数量）
            action_bounds: 动作边界 [(low, high), ...]
            n_actions_per_dim: 每个维度的离散动作数量
            config: 配置
        """
        self.action_bounds = action_bounds
        self.n_actions_per_dim = n_actions_per_dim
        self.continuous_action_dim = action_dim
        
        # 总的离散动作数量
        total_actions = n_actions_per_dim ** action_dim
        
        super().__init__(state_dim, total_actions, config)
        
        # 创建动作映射
        self._create_action_mapping()
    
    def _create_action_mapping(self):
        """创建离散动作到连续动作的映射"""
        self.action_map = []
        
        # 为每个维度创建离散值
        dim_actions = []
        for low, high in self.action_bounds:
            dim_actions.append(np.linspace(low, high, self.n_actions_per_dim))
        
        # 生成所有组合
        import itertools
        for combination in itertools.product(*dim_actions):
            self.action_map.append(np.array(combination))
    
    def select_action(self, state, training=True):
        """选择连续动作"""
        discrete_action = super().select_action(state, training)
        return self.action_map[discrete_action]
    
    def store_experience(self, state, action, reward, next_state, done):
        """存储经验（将连续动作转换为离散索引）"""
        # 找到最接近的离散动作
        distances = [np.linalg.norm(action - mapped_action) 
                    for mapped_action in self.action_map]
        discrete_action = np.argmin(distances)
        
        super().store_experience(state, discrete_action, reward, next_state, done)