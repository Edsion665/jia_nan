import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import gym
from gym import spaces
import math

class RoboticArmEnv:
    """
    机械臂避障环境
    - 2D平面上的2关节机械臂
    - 需要从起始位置到达目标位置
    - 避开环境中的障碍物
    """
    
    def __init__(self, arm_lengths=[1.0, 1.0], obstacles=None):
        """
        初始化环境
        
        Args:
            arm_lengths: 机械臂各关节长度
            obstacles: 障碍物列表，每个障碍物为(x, y, radius)
        """
        self.arm_lengths = arm_lengths
        self.n_joints = len(arm_lengths)
        
        # 默认障碍物
        if obstacles is None:
            self.obstacles = [
                (1.2, 0.8, 0.3),   # (x, y, radius)
                (0.5, -1.0, 0.25),
                (-0.8, 0.6, 0.2)
            ]
        else:
            self.obstacles = obstacles
        
        # 动作空间：每个关节的角度变化 [-0.1, 0.1] 弧度
        self.action_space = spaces.Box(
            low=-0.1, 
            high=0.1, 
            shape=(self.n_joints,), 
            dtype=np.float32
        )
        
        # 状态空间：关节角度 + 末端位置 + 目标位置 + 障碍物距离
        # [joint_angles, end_effector_pos, target_pos, obstacle_distances]
        state_dim = self.n_joints + 2 + 2 + len(self.obstacles)
        self.observation_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(state_dim,), 
            dtype=np.float32
        )
        
        # 环境参数
        self.max_steps = 200
        self.target_threshold = 0.1
        self.collision_threshold = 0.15
        
        self.reset()
    
    def reset(self):
        """重置环境"""
        # 随机初始关节角度
        self.joint_angles = np.random.uniform(-np.pi, np.pi, self.n_joints)
        
        # 随机目标位置（确保在工作空间内且不在障碍物内）
        while True:
            self.target_pos = np.random.uniform(-1.8, 1.8, 2)
            if self._is_valid_target(self.target_pos):
                break
        
        self.step_count = 0
        self.trajectory = [self._forward_kinematics()]
        
        return self._get_observation()
    
    def step(self, action):
        """执行动作"""
        # 限制动作范围
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        # 更新关节角度
        self.joint_angles += action
        self.joint_angles = np.clip(self.joint_angles, -np.pi, np.pi)
        
        # 计算新的末端位置
        end_pos = self._forward_kinematics()
        self.trajectory.append(end_pos)
        
        # 计算奖励
        reward = self._calculate_reward(end_pos)
        
        # 检查终止条件
        done = self._is_done(end_pos)
        
        self.step_count += 1
        
        info = {
            'end_position': end_pos,
            'target_position': self.target_pos,
            'collision': self._check_collision(),
            'success': self._is_success(end_pos)
        }
        
        return self._get_observation(), reward, done, info
    
    def _forward_kinematics(self):
        """正向运动学：计算末端执行器位置"""
        x, y = 0, 0
        angle_sum = 0
        
        for i, (length, angle) in enumerate(zip(self.arm_lengths, self.joint_angles)):
            angle_sum += angle
            x += length * np.cos(angle_sum)
            y += length * np.sin(angle_sum)
        
        return np.array([x, y])
    
    def _get_joint_positions(self):
        """获取所有关节位置"""
        positions = [(0, 0)]  # 基座位置
        x, y = 0, 0
        angle_sum = 0
        
        for length, angle in zip(self.arm_lengths, self.joint_angles):
            angle_sum += angle
            x += length * np.cos(angle_sum)
            y += length * np.sin(angle_sum)
            positions.append((x, y))
        
        return positions
    
    def _get_observation(self):
        """获取状态观测"""
        end_pos = self._forward_kinematics()
        
        # 计算到每个障碍物的最小距离
        obstacle_distances = []
        joint_positions = self._get_joint_positions()
        
        for obs_x, obs_y, obs_r in self.obstacles:
            min_dist = float('inf')
            # 检查每个关节到障碍物的距离
            for joint_pos in joint_positions:
                dist = np.sqrt((joint_pos[0] - obs_x)**2 + (joint_pos[1] - obs_y)**2)
                min_dist = min(min_dist, dist - obs_r)
            obstacle_distances.append(max(0, min_dist))  # 负距离表示碰撞
        
        # 组合状态
        state = np.concatenate([
            self.joint_angles,           # 关节角度
            end_pos,                     # 末端位置
            self.target_pos,             # 目标位置
            obstacle_distances           # 障碍物距离
        ])
        
        return state.astype(np.float32)
    
    def _calculate_reward(self, end_pos):
        """计算奖励函数"""
        # 距离目标的奖励
        distance_to_target = np.linalg.norm(end_pos - self.target_pos)
        distance_reward = -distance_to_target
        
        # 到达目标的奖励
        success_reward = 100.0 if distance_to_target < self.target_threshold else 0.0
        
        # 碰撞惩罚
        collision_penalty = -50.0 if self._check_collision() else 0.0
        
        # 步数惩罚（鼓励快速完成）
        step_penalty = -0.1
        
        # 平滑运动奖励（惩罚大的动作变化）
        smoothness_penalty = 0.0
        if len(self.trajectory) > 1:
            movement = np.linalg.norm(self.trajectory[-1] - self.trajectory[-2])
            smoothness_penalty = -0.1 * movement if movement > 0.2 else 0.0
        
        total_reward = (distance_reward + success_reward + 
                       collision_penalty + step_penalty + smoothness_penalty)
        
        return total_reward
    
    def _check_collision(self):
        """检查是否发生碰撞"""
        joint_positions = self._get_joint_positions()
        
        for joint_pos in joint_positions:
            for obs_x, obs_y, obs_r in self.obstacles:
                distance = np.sqrt((joint_pos[0] - obs_x)**2 + (joint_pos[1] - obs_y)**2)
                if distance < obs_r + self.collision_threshold:
                    return True
        return False
    
    def _is_success(self, end_pos):
        """检查是否成功到达目标"""
        distance = np.linalg.norm(end_pos - self.target_pos)
        return distance < self.target_threshold
    
    def _is_done(self, end_pos):
        """检查是否结束"""
        # 成功到达目标
        if self._is_success(end_pos):
            return True
        
        # 发生碰撞
        if self._check_collision():
            return True
        
        # 超过最大步数
        if self.step_count >= self.max_steps:
            return True
        
        return False
    
    def _is_valid_target(self, target_pos):
        """检查目标位置是否有效"""
        # 检查是否在工作空间内
        max_reach = sum(self.arm_lengths)
        if np.linalg.norm(target_pos) > max_reach * 0.9:
            return False
        
        # 检查是否在障碍物内
        for obs_x, obs_y, obs_r in self.obstacles:
            distance = np.sqrt((target_pos[0] - obs_x)**2 + (target_pos[1] - obs_y)**2)
            if distance < obs_r + self.target_threshold:
                return False
        
        return True
    
    def render(self, mode='human'):
        """渲染环境"""
        if not hasattr(self, 'fig'):
            self.fig, self.ax = plt.subplots(figsize=(10, 10))
            self.ax.set_xlim(-2.5, 2.5)
            self.ax.set_ylim(-2.5, 2.5)
            self.ax.set_aspect('equal')
            self.ax.grid(True)
            self.ax.set_title('Robotic Arm Obstacle Avoidance')
        
        self.ax.clear()
        self.ax.set_xlim(-2.5, 2.5)
        self.ax.set_ylim(-2.5, 2.5)
        self.ax.set_aspect('equal')
        self.ax.grid(True)
        self.ax.set_title('Robotic Arm Obstacle Avoidance')
        
        # 绘制障碍物
        for obs_x, obs_y, obs_r in self.obstacles:
            circle = patches.Circle((obs_x, obs_y), obs_r, color='red', alpha=0.7)
            self.ax.add_patch(circle)
        
        # 绘制目标
        target_circle = patches.Circle(self.target_pos, self.target_threshold, 
                                     color='green', alpha=0.5)
        self.ax.add_patch(target_circle)
        self.ax.plot(self.target_pos[0], self.target_pos[1], 'g*', markersize=15)
        
        # 绘制机械臂
        joint_positions = self._get_joint_positions()
        
        # 绘制连杆
        for i in range(len(joint_positions) - 1):
            x_vals = [joint_positions[i][0], joint_positions[i+1][0]]
            y_vals = [joint_positions[i][1], joint_positions[i+1][1]]
            self.ax.plot(x_vals, y_vals, 'b-', linewidth=4)
        
        # 绘制关节
        for i, pos in enumerate(joint_positions):
            if i == 0:
                self.ax.plot(pos[0], pos[1], 'ko', markersize=8)  # 基座
            else:
                self.ax.plot(pos[0], pos[1], 'bo', markersize=6)  # 关节
        
        # 绘制末端执行器
        end_pos = joint_positions[-1]
        self.ax.plot(end_pos[0], end_pos[1], 'ro', markersize=8)
        
        # 绘制轨迹
        if len(self.trajectory) > 1:
            traj_x = [pos[0] for pos in self.trajectory]
            traj_y = [pos[1] for pos in self.trajectory]
            self.ax.plot(traj_x, traj_y, 'r--', alpha=0.5, linewidth=1)
        
        plt.pause(0.01)
        
        if mode == 'human':
            plt.show()
    
    def close(self):
        """关闭环境"""
        if hasattr(self, 'fig'):
            plt.close(self.fig)