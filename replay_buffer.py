import numpy as np
import random
from collections import deque, namedtuple
import torch

# 定义经验元组
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])

class ReplayBuffer:
    """
    经验回放缓冲区
    存储和采样智能体的经验
    """
    
    def __init__(self, capacity=100000, seed=None):
        """
        初始化回放缓冲区
        
        Args:
            capacity: 缓冲区最大容量
            seed: 随机种子
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.position = 0
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def push(self, state, action, reward, next_state, done):
        """
        添加经验到缓冲区
        
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一个状态
            done: 是否结束
        """
        experience = Experience(state, action, reward, next_state, done)
        self.buffer.append(experience)
    
    def sample(self, batch_size):
        """
        从缓冲区采样一批经验
        
        Args:
            batch_size: 批次大小
            
        Returns:
            采样的经验批次
        """
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        experiences = random.sample(self.buffer, batch_size)
        
        states = torch.FloatTensor([e.state for e in experiences])
        actions = torch.FloatTensor([e.action for e in experiences])
        rewards = torch.FloatTensor([e.reward for e in experiences])
        next_states = torch.FloatTensor([e.next_state for e in experiences])
        dones = torch.BoolTensor([e.done for e in experiences])
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        """返回缓冲区当前大小"""
        return len(self.buffer)
    
    def is_ready(self, batch_size):
        """检查是否有足够的经验进行采样"""
        return len(self.buffer) >= batch_size

class PrioritizedReplayBuffer:
    """
    优先经验回放缓冲区
    基于TD误差的优先级采样
    """
    
    def __init__(self, capacity=100000, alpha=0.6, beta_start=0.4, beta_frames=100000, seed=None):
        """
        初始化优先回放缓冲区
        
        Args:
            capacity: 缓冲区容量
            alpha: 优先级指数
            beta_start: 重要性采样权重初始值
            beta_frames: beta增长的帧数
            seed: 随机种子
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1
        
        self.buffer = []
        self.pos = 0
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def beta_by_frame(self, frame_idx):
        """计算当前的beta值"""
        return min(1.0, self.beta_start + frame_idx * (1.0 - self.beta_start) / self.beta_frames)
    
    def push(self, state, action, reward, next_state, done):
        """添加经验到缓冲区"""
        max_prio = self.priorities.max() if self.buffer else 1.0
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(Experience(state, action, reward, next_state, done))
        else:
            self.buffer[self.pos] = Experience(state, action, reward, next_state, done)
        
        self.priorities[self.pos] = max_prio
        self.pos = (self.pos + 1) % self.capacity
    
    def sample(self, batch_size):
        """优先级采样"""
        if len(self.buffer) == self.capacity:
            prios = self.priorities
        else:
            prios = self.priorities[:self.pos]
        
        probs = prios ** self.alpha
        probs /= probs.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]
        
        beta = self.beta_by_frame(self.frame)
        self.frame += 1
        
        # 计算重要性采样权重
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights = np.array(weights, dtype=np.float32)
        
        states = torch.FloatTensor([s.state for s in samples])
        actions = torch.FloatTensor([s.action for s in samples])
        rewards = torch.FloatTensor([s.reward for s in samples])
        next_states = torch.FloatTensor([s.next_state for s in samples])
        dones = torch.BoolTensor([s.done for s in samples])
        
        return states, actions, rewards, next_states, dones, indices, weights
    
    def update_priorities(self, batch_indices, batch_priorities):
        """更新优先级"""
        for idx, prio in zip(batch_indices, batch_priorities):
            self.priorities[idx] = prio
    
    def __len__(self):
        return len(self.buffer)
    
    def is_ready(self, batch_size):
        return len(self.buffer) >= batch_size

class MultiStepBuffer:
    """
    多步回报缓冲区
    用于计算n步回报
    """
    
    def __init__(self, n_step=3, gamma=0.99):
        """
        初始化多步缓冲区
        
        Args:
            n_step: 步数
            gamma: 折扣因子
        """
        self.n_step = n_step
        self.gamma = gamma
        self.buffer = deque(maxlen=n_step)
    
    def append(self, state, action, reward, next_state, done):
        """添加经验"""
        self.buffer.append(Experience(state, action, reward, next_state, done))
    
    def get_n_step_info(self):
        """获取n步回报信息"""
        if len(self.buffer) < self.n_step:
            return None
        
        # 计算n步回报
        n_step_reward = 0
        for i in range(self.n_step):
            n_step_reward += (self.gamma ** i) * self.buffer[i].reward
        
        # 获取初始状态和动作
        state = self.buffer[0].state
        action = self.buffer[0].action
        
        # 获取n步后的状态
        next_state = self.buffer[-1].next_state
        done = self.buffer[-1].done
        
        return state, action, n_step_reward, next_state, done
    
    def __len__(self):
        return len(self.buffer)

class RainbowBuffer:
    """
    Rainbow DQN的组合缓冲区
    结合优先回放和多步学习
    """
    
    def __init__(self, capacity=100000, n_step=3, gamma=0.99, 
                 alpha=0.6, beta_start=0.4, beta_frames=100000, seed=None):
        """
        初始化Rainbow缓冲区
        """
        self.n_step = n_step
        self.gamma = gamma
        
        # 优先回放缓冲区
        self.priority_buffer = PrioritizedReplayBuffer(
            capacity, alpha, beta_start, beta_frames, seed
        )
        
        # 多步缓冲区
        self.n_step_buffer = MultiStepBuffer(n_step, gamma)
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def push(self, state, action, reward, next_state, done):
        """添加经验"""
        # 添加到多步缓冲区
        self.n_step_buffer.append(state, action, reward, next_state, done)
        
        # 如果多步缓冲区满了，计算n步回报并添加到优先缓冲区
        if len(self.n_step_buffer) == self.n_step:
            n_step_info = self.n_step_buffer.get_n_step_info()
            if n_step_info is not None:
                self.priority_buffer.push(*n_step_info)
        
        # 如果当前episode结束，清空多步缓冲区中剩余的经验
        if done:
            while len(self.n_step_buffer) > 0:
                n_step_info = self.n_step_buffer.get_n_step_info()
                if n_step_info is not None:
                    self.priority_buffer.push(*n_step_info)
                else:
                    break
    
    def sample(self, batch_size):
        """采样经验"""
        return self.priority_buffer.sample(batch_size)
    
    def update_priorities(self, batch_indices, batch_priorities):
        """更新优先级"""
        self.priority_buffer.update_priorities(batch_indices, batch_priorities)
    
    def __len__(self):
        return len(self.priority_buffer)
    
    def is_ready(self, batch_size):
        return self.priority_buffer.is_ready(batch_size)

# 工具函数
def create_replay_buffer(buffer_type, **kwargs):
    """
    创建回放缓冲区的工厂函数
    
    Args:
        buffer_type: 缓冲区类型 ('simple', 'prioritized', 'rainbow')
        **kwargs: 其他参数
    
    Returns:
        回放缓冲区实例
    """
    if buffer_type.lower() == 'simple':
        return ReplayBuffer(**kwargs)
    elif buffer_type.lower() == 'prioritized':
        return PrioritizedReplayBuffer(**kwargs)
    elif buffer_type.lower() == 'rainbow':
        return RainbowBuffer(**kwargs)
    else:
        raise ValueError(f"Unknown buffer type: {buffer_type}")