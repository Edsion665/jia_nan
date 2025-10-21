import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DQNNetwork(nn.Module):
    """
    DQN神经网络模型
    用于机械臂避障的深度Q网络
    """
    
    def __init__(self, state_dim, action_dim, hidden_dims=[256, 256, 128]):
        """
        初始化DQN网络
        
        Args:
            state_dim: 状态空间维度
            action_dim: 动作空间维度
            hidden_dims: 隐藏层维度列表
        """
        super(DQNNetwork, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 构建网络层
        layers = []
        input_dim = state_dim
        
        # 隐藏层
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))  # 添加dropout防止过拟合
            input_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(input_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, state):
        """前向传播"""
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state)
        
        return self.network(state)

class DuelingDQN(nn.Module):
    """
    Dueling DQN网络
    分别估计状态价值和动作优势
    """
    
    def __init__(self, state_dim, action_dim, hidden_dims=[256, 256]):
        super(DuelingDQN, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 共享特征提取层
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 状态价值流
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dims[1], 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # 动作优势流
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dims[1], 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, state):
        """前向传播"""
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state)
        
        # 特征提取
        features = self.feature_layer(state)
        
        # 计算状态价值和动作优势
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        
        # 组合Q值：Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
        q_values = value + advantage - advantage.mean(dim=-1, keepdim=True)
        
        return q_values

class NoisyLinear(nn.Module):
    """
    Noisy Linear Layer for NoisyNet
    用于探索的噪声线性层
    """
    
    def __init__(self, in_features, out_features, std_init=0.5):
        super(NoisyLinear, self).__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init
        
        # 可学习的参数
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        
        # 噪声缓冲区
        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))
        
        self.reset_parameters()
        self.reset_noise()
    
    def reset_parameters(self):
        """重置参数"""
        mu_range = 1 / np.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / np.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / np.sqrt(self.out_features))
    
    def reset_noise(self):
        """重置噪声"""
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)
    
    def _scale_noise(self, size):
        """生成缩放噪声"""
        x = torch.randn(size)
        return x.sign().mul_(x.abs().sqrt_())
    
    def forward(self, input):
        """前向传播"""
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        
        return F.linear(input, weight, bias)

class NoisyDQN(nn.Module):
    """
    Noisy DQN网络
    使用参数噪声进行探索
    """
    
    def __init__(self, state_dim, action_dim, hidden_dims=[256, 256]):
        super(NoisyDQN, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 普通层
        self.fc1 = nn.Linear(state_dim, hidden_dims[0])
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        
        # 噪声层
        self.noisy_fc3 = NoisyLinear(hidden_dims[1], 128)
        self.noisy_fc4 = NoisyLinear(128, action_dim)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, state):
        """前向传播"""
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state)
        
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.noisy_fc3(x))
        x = self.noisy_fc4(x)
        
        return x
    
    def reset_noise(self):
        """重置噪声"""
        self.noisy_fc3.reset_noise()
        self.noisy_fc4.reset_noise()

def create_dqn_model(model_type, state_dim, action_dim, **kwargs):
    """
    创建DQN模型的工厂函数
    
    Args:
        model_type: 模型类型 ('dqn', 'dueling', 'noisy')
        state_dim: 状态维度
        action_dim: 动作维度
        **kwargs: 其他参数
    
    Returns:
        DQN模型实例
    """
    if model_type.lower() == 'dqn':
        return DQNNetwork(state_dim, action_dim, **kwargs)
    elif model_type.lower() == 'dueling':
        return DuelingDQN(state_dim, action_dim, **kwargs)
    elif model_type.lower() == 'noisy':
        return NoisyDQN(state_dim, action_dim, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

# 模型工具函数
def save_model(model, filepath):
    """保存模型"""
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_class': model.__class__.__name__,
        'state_dim': model.state_dim,
        'action_dim': model.action_dim
    }, filepath)

def load_model(filepath, model_class=None):
    """加载模型"""
    checkpoint = torch.load(filepath, map_location='cpu')
    
    if model_class is None:
        model_class_name = checkpoint['model_class']
        if model_class_name == 'DQNNetwork':
            model_class = DQNNetwork
        elif model_class_name == 'DuelingDQN':
            model_class = DuelingDQN
        elif model_class_name == 'NoisyDQN':
            model_class = NoisyDQN
        else:
            raise ValueError(f"Unknown model class: {model_class_name}")
    
    model = model_class(checkpoint['state_dim'], checkpoint['action_dim'])
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return model