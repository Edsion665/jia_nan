import matplotlib.pyplot as plt
import numpy as np
import json
import logging
import os
from datetime import datetime

def create_logger(name, log_file=None, level=logging.INFO):
    """
    创建日志记录器
    
    Args:
        name: 日志记录器名称
        log_file: 日志文件路径
        level: 日志级别
        
    Returns:
        日志记录器
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 清除已有的处理器
    logger.handlers.clear()
    
    # 创建格式化器
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件处理器
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

def plot_training_results(training_data, save_path=None):
    """
    绘制训练结果
    
    Args:
        training_data: 训练数据字典
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('DQN Training Results', fontsize=16)
    
    # 奖励曲线
    axes[0, 0].plot(training_data['episode_rewards'], alpha=0.6, color='blue')
    # 计算移动平均
    window_size = min(100, len(training_data['episode_rewards']) // 10)
    if window_size > 1:
        moving_avg = np.convolve(
            training_data['episode_rewards'], 
            np.ones(window_size)/window_size, 
            mode='valid'
        )
        axes[0, 0].plot(range(window_size-1, len(training_data['episode_rewards'])), 
                       moving_avg, color='red', linewidth=2, label=f'Moving Average ({window_size})')
        axes[0, 0].legend()
    
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 回合长度
    axes[0, 1].plot(training_data['episode_lengths'], alpha=0.6, color='green')
    if window_size > 1:
        moving_avg_length = np.convolve(
            training_data['episode_lengths'], 
            np.ones(window_size)/window_size, 
            mode='valid'
        )
        axes[0, 1].plot(range(window_size-1, len(training_data['episode_lengths'])), 
                       moving_avg_length, color='red', linewidth=2, label=f'Moving Average ({window_size})')
        axes[0, 1].legend()
    
    axes[0, 1].set_title('Episode Lengths')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Steps')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 成功率和碰撞率
    if training_data['success_rate']:
        success_rate = np.array(training_data['success_rate'])
        collision_rate = np.array(training_data['collision_rate'])
        
        # 计算移动平均成功率
        window_size_rate = min(50, len(success_rate) // 5)
        if window_size_rate > 1:
            success_moving_avg = np.convolve(
                success_rate, 
                np.ones(window_size_rate)/window_size_rate, 
                mode='valid'
            )
            collision_moving_avg = np.convolve(
                collision_rate, 
                np.ones(window_size_rate)/window_size_rate, 
                mode='valid'
            )
            
            axes[1, 0].plot(range(window_size_rate-1, len(success_rate)), 
                           success_moving_avg, color='green', linewidth=2, label='Success Rate')
            axes[1, 0].plot(range(window_size_rate-1, len(collision_rate)), 
                           collision_moving_avg, color='red', linewidth=2, label='Collision Rate')
        else:
            axes[1, 0].plot(success_rate, color='green', alpha=0.6, label='Success Rate')
            axes[1, 0].plot(collision_rate, color='red', alpha=0.6, label='Collision Rate')
        
        axes[1, 0].set_title('Success and Collision Rates')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Rate')
        axes[1, 0].set_ylim(0, 1.1)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # 损失曲线
    if training_data['losses']:
        axes[1, 1].plot(training_data['losses'], alpha=0.6, color='orange')
        window_size_loss = min(50, len(training_data['losses']) // 10)
        if window_size_loss > 1:
            loss_moving_avg = np.convolve(
                training_data['losses'], 
                np.ones(window_size_loss)/window_size_loss, 
                mode='valid'
            )
            axes[1, 1].plot(range(window_size_loss-1, len(training_data['losses'])), 
                           loss_moving_avg, color='red', linewidth=2, label=f'Moving Average ({window_size_loss})')
            axes[1, 1].legend()
        
        axes[1, 1].set_title('Training Loss')
        axes[1, 1].set_xlabel('Update Step')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"训练结果图保存到: {save_path}")
    
    plt.show()

def save_training_data(training_data, save_path):
    """
    保存训练数据
    
    Args:
        training_data: 训练数据字典
        save_path: 保存路径
    """
    # 转换numpy数组为列表以便JSON序列化
    serializable_data = {}
    for key, value in training_data.items():
        if isinstance(value, np.ndarray):
            serializable_data[key] = value.tolist()
        elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], np.ndarray):
            serializable_data[key] = [v.tolist() for v in value]
        else:
            serializable_data[key] = value
    
    # 添加时间戳
    serializable_data['timestamp'] = datetime.now().isoformat()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_data, f, indent=2, ensure_ascii=False)
    
    print(f"训练数据保存到: {save_path}")

def load_training_data(load_path):
    """
    加载训练数据
    
    Args:
        load_path: 数据文件路径
        
    Returns:
        训练数据字典
    """
    with open(load_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data

def calculate_moving_average(data, window_size):
    """
    计算移动平均
    
    Args:
        data: 数据列表
        window_size: 窗口大小
        
    Returns:
        移动平均数组
    """
    if len(data) < window_size:
        return np.array(data)
    
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def smooth_curve(data, weight=0.9):
    """
    指数平滑曲线
    
    Args:
        data: 数据列表
        weight: 平滑权重
        
    Returns:
        平滑后的数据
    """
    if not data:
        return []
    
    smoothed = [data[0]]
    for i in range(1, len(data)):
        smoothed.append(weight * smoothed[-1] + (1 - weight) * data[i])
    
    return smoothed

def print_training_summary(training_data):
    """
    打印训练摘要
    
    Args:
        training_data: 训练数据字典
    """
    print("\n" + "="*50)
    print("训练摘要")
    print("="*50)
    
    if training_data['episode_rewards']:
        print(f"总回合数: {len(training_data['episode_rewards'])}")
        print(f"平均奖励: {np.mean(training_data['episode_rewards']):.2f}")
        print(f"最高奖励: {np.max(training_data['episode_rewards']):.2f}")
        print(f"最低奖励: {np.min(training_data['episode_rewards']):.2f}")
        
        # 最后100回合的表现
        last_100 = training_data['episode_rewards'][-100:]
        print(f"最后100回合平均奖励: {np.mean(last_100):.2f}")
    
    if training_data['success_rate']:
        overall_success = np.mean(training_data['success_rate'])
        print(f"整体成功率: {overall_success:.3f}")
        
        # 最后100回合的成功率
        last_100_success = training_data['success_rate'][-100:]
        print(f"最后100回合成功率: {np.mean(last_100_success):.3f}")
    
    if training_data['collision_rate']:
        overall_collision = np.mean(training_data['collision_rate'])
        print(f"整体碰撞率: {overall_collision:.3f}")
        
        # 最后100回合的碰撞率
        last_100_collision = training_data['collision_rate'][-100:]
        print(f"最后100回合碰撞率: {np.mean(last_100_collision):.3f}")
    
    if training_data['episode_lengths']:
        print(f"平均回合长度: {np.mean(training_data['episode_lengths']):.1f}")
    
    print("="*50)

def create_gif_from_frames(frames, save_path, fps=10):
    """
    从帧序列创建GIF动画
    
    Args:
        frames: 帧列表
        save_path: 保存路径
        fps: 帧率
    """
    try:
        import imageio
        imageio.mimsave(save_path, frames, fps=fps)
        print(f"GIF动画保存到: {save_path}")
    except ImportError:
        print("需要安装imageio库来创建GIF: pip install imageio")

def setup_matplotlib():
    """设置matplotlib的中文字体支持"""
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

def ensure_dir(directory):
    """确保目录存在"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"创建目录: {directory}")

def get_device():
    """获取可用的计算设备"""
    import torch
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device('cpu')
        print("使用CPU")
    
    return device

def set_random_seeds(seed):
    """设置所有随机种子"""
    import random
    import torch
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    print(f"设置随机种子: {seed}")

def format_time(seconds):
    """格式化时间"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    else:
        return f"{minutes:02d}:{seconds:02d}"