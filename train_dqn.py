import numpy as np
import matplotlib.pyplot as plt
import torch
import time
import os
from collections import deque
import argparse
import json

from robotic_arm_env import RoboticArmEnv
from dqn_agent import DQNAgent, ContinuousDQNAgent
from utils import plot_training_results, save_training_data, create_logger

def train_dqn(config):
    """
    训练DQN智能体进行机械臂避障
    
    Args:
        config: 训练配置字典
    """
    # 创建日志记录器
    logger = create_logger('DQN_Training')
    logger.info("开始DQN训练...")
    logger.info(f"配置: {json.dumps(config, indent=2, ensure_ascii=False)}")
    
    # 创建环境
    env = RoboticArmEnv(
        arm_lengths=config['arm_lengths'],
        obstacles=config.get('obstacles', None)
    )
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    logger.info(f"环境信息 - 状态维度: {state_dim}, 动作维度: {action_dim}")
    
    # 创建智能体
    if config['continuous_actions']:
        action_bounds = [(-0.1, 0.1)] * action_dim
        agent = ContinuousDQNAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            action_bounds=action_bounds,
            n_actions_per_dim=config['n_actions_per_dim'],
            config=config['agent_config']
        )
    else:
        # 对于离散动作，需要修改动作维度
        discrete_action_dim = config['n_actions_per_dim'] ** action_dim
        agent = DQNAgent(
            state_dim=state_dim,
            action_dim=discrete_action_dim,
            config=config['agent_config']
        )
    
    # 训练统计
    episode_rewards = []
    episode_lengths = []
    success_rate = deque(maxlen=100)
    collision_rate = deque(maxlen=100)
    losses = []
    
    best_reward = -float('inf')
    best_success_rate = 0.0
    
    # 创建保存目录
    save_dir = config['save_dir']
    os.makedirs(save_dir, exist_ok=True)
    
    logger.info(f"开始训练 {config['num_episodes']} 个回合...")
    
    for episode in range(config['num_episodes']):
        state = env.reset()
        episode_reward = 0
        episode_length = 0
        episode_loss = []
        
        done = False
        while not done:
            # 选择动作
            if config['continuous_actions']:
                action = agent.select_action(state, training=True)
            else:
                # 对于离散动作，需要转换
                discrete_action = agent.select_action(state, training=True)
                # 将离散动作转换为连续动作（简化版本）
                action = np.random.uniform(-0.1, 0.1, action_dim)
            
            # 执行动作
            next_state, reward, done, info = env.step(action)
            
            # 存储经验
            agent.store_experience(state, action, reward, next_state, done)
            
            # 更新智能体
            if len(agent.replay_buffer) > config['agent_config']['batch_size']:
                loss = agent.update()
                if loss is not None:
                    episode_loss.append(loss)
            
            state = next_state
            episode_reward += reward
            episode_length += 1
            
            # 渲染（如果需要）
            if config['render'] and episode % config['render_freq'] == 0:
                env.render()
        
        # 记录统计信息
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        success_rate.append(1.0 if info['success'] else 0.0)
        collision_rate.append(1.0 if info['collision'] else 0.0)
        
        if episode_loss:
            losses.append(np.mean(episode_loss))
        
        agent.episode_count += 1
        
        # 打印进度
        if episode % config['log_freq'] == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_success = np.mean(success_rate) if success_rate else 0
            avg_collision = np.mean(collision_rate) if collision_rate else 0
            current_epsilon = agent.epsilon
            
            logger.info(
                f"回合 {episode:4d} | "
                f"奖励: {episode_reward:7.2f} | "
                f"平均奖励: {avg_reward:7.2f} | "
                f"成功率: {avg_success:.3f} | "
                f"碰撞率: {avg_collision:.3f} | "
                f"Epsilon: {current_epsilon:.3f} | "
                f"缓冲区: {len(agent.replay_buffer)}"
            )
        
        # 保存最佳模型
        current_success_rate = np.mean(success_rate) if success_rate else 0
        if episode_reward > best_reward or current_success_rate > best_success_rate:
            if episode_reward > best_reward:
                best_reward = episode_reward
            if current_success_rate > best_success_rate:
                best_success_rate = current_success_rate
            
            model_path = os.path.join(save_dir, 'best_model.pth')
            agent.save_model(model_path)
        
        # 定期保存检查点
        if episode % config['save_freq'] == 0 and episode > 0:
            checkpoint_path = os.path.join(save_dir, f'checkpoint_episode_{episode}.pth')
            agent.save_model(checkpoint_path)
        
        # 早停检查
        if len(success_rate) >= 100 and np.mean(success_rate) > config['success_threshold']:
            logger.info(f"达到成功率阈值 {config['success_threshold']}，提前停止训练")
            break
    
    # 保存最终模型
    final_model_path = os.path.join(save_dir, 'final_model.pth')
    agent.save_model(final_model_path)
    
    # 保存训练数据
    training_data = {
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'success_rate': list(success_rate),
        'collision_rate': list(collision_rate),
        'losses': losses,
        'config': config
    }
    
    data_path = os.path.join(save_dir, 'training_data.json')
    save_training_data(training_data, data_path)
    
    # 绘制训练结果
    plot_path = os.path.join(save_dir, 'training_results.png')
    plot_training_results(training_data, plot_path)
    
    logger.info("训练完成！")
    logger.info(f"最佳奖励: {best_reward:.2f}")
    logger.info(f"最佳成功率: {best_success_rate:.3f}")
    logger.info(f"模型保存在: {save_dir}")
    
    env.close()
    return agent, training_data

def evaluate_agent(agent, env, num_episodes=100, render=False):
    """
    评估训练好的智能体
    
    Args:
        agent: 训练好的智能体
        env: 环境
        num_episodes: 评估回合数
        render: 是否渲染
        
    Returns:
        评估结果字典
    """
    agent.set_eval_mode()
    
    episode_rewards = []
    success_count = 0
    collision_count = 0
    episode_lengths = []
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)
            
            episode_reward += reward
            episode_length += 1
            
            if render:
                env.render()
                time.sleep(0.01)
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        if info['success']:
            success_count += 1
        if info['collision']:
            collision_count += 1
    
    results = {
        'avg_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'success_rate': success_count / num_episodes,
        'collision_rate': collision_count / num_episodes,
        'avg_length': np.mean(episode_lengths),
        'episode_rewards': episode_rewards
    }
    
    return results

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='训练DQN进行机械臂避障')
    parser.add_argument('--config', type=str, default='config.json', help='配置文件路径')
    parser.add_argument('--eval', action='store_true', help='评估模式')
    parser.add_argument('--model_path', type=str, help='模型路径（评估模式）')
    parser.add_argument('--render', action='store_true', help='渲染环境')
    
    args = parser.parse_args()
    
    # 默认配置
    default_config = {
        'num_episodes': 2000,
        'arm_lengths': [1.0, 1.0],
        'obstacles': None,
        'continuous_actions': True,
        'n_actions_per_dim': 11,
        'success_threshold': 0.8,
        'save_dir': 'models',
        'log_freq': 100,
        'save_freq': 500,
        'render': False,
        'render_freq': 100,
        'agent_config': {
            'lr': 1e-3,
            'gamma': 0.99,
            'epsilon_start': 1.0,
            'epsilon_end': 0.01,
            'epsilon_decay': 0.995,
            'target_update_freq': 1000,
            'batch_size': 64,
            'buffer_size': 100000,
            'model_type': 'dueling',
            'buffer_type': 'prioritized',
            'double_dqn': True,
            'seed': 42
        }
    }
    
    # 加载配置文件
    if os.path.exists(args.config):
        with open(args.config, 'r', encoding='utf-8') as f:
            config = json.load(f)
        # 合并默认配置
        config = {**default_config, **config}
    else:
        config = default_config
        # 保存默认配置
        with open(args.config, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"创建默认配置文件: {args.config}")
    
    if args.render:
        config['render'] = True
    
    if args.eval:
        # 评估模式
        if not args.model_path:
            print("评估模式需要指定模型路径 --model_path")
            return
        
        # 创建环境和智能体
        env = RoboticArmEnv(
            arm_lengths=config['arm_lengths'],
            obstacles=config.get('obstacles', None)
        )
        
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        
        if config['continuous_actions']:
            action_bounds = [(-0.1, 0.1)] * action_dim
            agent = ContinuousDQNAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                action_bounds=action_bounds,
                n_actions_per_dim=config['n_actions_per_dim'],
                config=config['agent_config']
            )
        else:
            discrete_action_dim = config['n_actions_per_dim'] ** action_dim
            agent = DQNAgent(
                state_dim=state_dim,
                action_dim=discrete_action_dim,
                config=config['agent_config']
            )
        
        # 加载模型
        agent.load_model(args.model_path)
        
        # 评估
        print("开始评估...")
        results = evaluate_agent(agent, env, num_episodes=100, render=args.render)
        
        print("\n评估结果:")
        print(f"平均奖励: {results['avg_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"成功率: {results['success_rate']:.3f}")
        print(f"碰撞率: {results['collision_rate']:.3f}")
        print(f"平均回合长度: {results['avg_length']:.1f}")
        
        env.close()
    else:
        # 训练模式
        agent, training_data = train_dqn(config)
        
        # 训练后评估
        env = RoboticArmEnv(
            arm_lengths=config['arm_lengths'],
            obstacles=config.get('obstacles', None)
        )
        
        print("\n训练完成，开始最终评估...")
        results = evaluate_agent(agent, env, num_episodes=100, render=False)
        
        print("\n最终评估结果:")
        print(f"平均奖励: {results['avg_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"成功率: {results['success_rate']:.3f}")
        print(f"碰撞率: {results['collision_rate']:.3f}")
        print(f"平均回合长度: {results['avg_length']:.1f}")
        
        env.close()

if __name__ == "__main__":
    main()