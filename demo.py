#!/usr/bin/env python3
"""
DQN机械臂避障演示脚本
快速测试环境和智能体的基本功能
"""

import numpy as np
import matplotlib.pyplot as plt
import time

from robotic_arm_env import RoboticArmEnv
from dqn_agent import DQNAgent, ContinuousDQNAgent

def demo_environment():
    """演示环境基本功能"""
    print("=" * 50)
    print("环境演示")
    print("=" * 50)
    
    # 创建环境
    env = RoboticArmEnv()
    
    print(f"状态空间维度: {env.observation_space.shape[0]}")
    print(f"动作空间维度: {env.action_space.shape[0]}")
    print(f"动作空间范围: {env.action_space.low} 到 {env.action_space.high}")
    
    # 重置环境
    state = env.reset()
    print(f"初始状态: {state}")
    print(f"目标位置: {env.target_pos}")
    print(f"障碍物: {env.obstacles}")
    
    # 随机动作测试
    print("\n执行随机动作...")
    for step in range(10):
        action = env.action_space.sample()
        next_state, reward, done, info = env.step(action)
        
        print(f"步骤 {step+1}: 动作={action}, 奖励={reward:.3f}, 完成={done}")
        print(f"  末端位置: {info['end_position']}")
        print(f"  成功: {info['success']}, 碰撞: {info['collision']}")
        
        if done:
            print("回合结束")
            break
        
        state = next_state
    
    env.close()

def demo_agent():
    """演示智能体基本功能"""
    print("\n" + "=" * 50)
    print("智能体演示")
    print("=" * 50)
    
    # 创建环境
    env = RoboticArmEnv()
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    # 创建智能体配置
    agent_config = {
        'lr': 1e-3,
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.99,
        'target_update_freq': 100,
        'batch_size': 32,
        'buffer_size': 10000,
        'model_type': 'dqn',
        'buffer_type': 'simple',
        'seed': 42
    }
    
    # 创建连续动作智能体
    action_bounds = [(-0.1, 0.1)] * action_dim
    agent = ContinuousDQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        action_bounds=action_bounds,
        n_actions_per_dim=5,  # 简化版本
        config=agent_config
    )
    
    print(f"智能体创建成功")
    print(f"网络结构: {agent.config['model_type']}")
    print(f"缓冲区类型: {agent.config['buffer_type']}")
    
    # 简单训练演示
    print("\n开始简单训练演示...")
    episode_rewards = []
    
    for episode in range(50):
        state = env.reset()
        episode_reward = 0
        steps = 0
        
        done = False
        while not done and steps < 100:
            # 选择动作
            action = agent.select_action(state, training=True)
            
            # 执行动作
            next_state, reward, done, info = env.step(action)
            
            # 存储经验
            agent.store_experience(state, action, reward, next_state, done)
            
            # 更新智能体
            if len(agent.replay_buffer) > agent_config['batch_size']:
                loss = agent.update()
            
            state = next_state
            episode_reward += reward
            steps += 1
        
        episode_rewards.append(episode_reward)
        
        if episode % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            print(f"回合 {episode}: 奖励={episode_reward:.2f}, "
                  f"平均奖励={avg_reward:.2f}, "
                  f"Epsilon={agent.epsilon:.3f}, "
                  f"成功={info['success']}")
    
    # 绘制学习曲线
    plt.figure(figsize=(10, 6))
    plt.subplot(1, 2, 1)
    plt.plot(episode_rewards)
    plt.title('Episode Rewards')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.grid(True)
    
    # 计算移动平均
    window_size = 10
    if len(episode_rewards) >= window_size:
        moving_avg = np.convolve(episode_rewards, np.ones(window_size)/window_size, mode='valid')
        plt.subplot(1, 2, 2)
        plt.plot(range(window_size-1, len(episode_rewards)), moving_avg)
        plt.title(f'Moving Average (window={window_size})')
        plt.xlabel('Episode')
        plt.ylabel('Average Reward')
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('demo_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    env.close()

def demo_visualization():
    """演示可视化功能"""
    print("\n" + "=" * 50)
    print("可视化演示")
    print("=" * 50)
    
    # 创建环境
    env = RoboticArmEnv()
    
    print("显示环境可视化（关闭窗口继续）...")
    
    # 重置环境并渲染
    state = env.reset()
    env.render()
    
    # 执行几步随机动作并可视化
    for step in range(20):
        action = env.action_space.sample() * 0.1  # 小幅动作
        state, reward, done, info = env.step(action)
        
        env.render()
        time.sleep(0.1)  # 暂停以便观察
        
        if done:
            print(f"回合在第 {step+1} 步结束")
            print(f"成功: {info['success']}, 碰撞: {info['collision']}")
            break
    
    # 保持显示一段时间
    time.sleep(2)
    env.close()

def main():
    """主演示函数"""
    print("DQN机械臂避障演示")
    print("这个演示将展示环境、智能体和可视化的基本功能")
    
    try:
        # 演示环境
        demo_environment()
        
        # 演示智能体
        demo_agent()
        
        # 演示可视化
        demo_visualization()
        
        print("\n" + "=" * 50)
        print("演示完成！")
        print("=" * 50)
        print("要开始完整训练，请运行:")
        print("python train_dqn.py")
        print("\n要评估训练好的模型，请运行:")
        print("python train_dqn.py --eval --model_path models/best_model.pth --render")
        
    except KeyboardInterrupt:
        print("\n演示被用户中断")
    except Exception as e:
        print(f"\n演示过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()