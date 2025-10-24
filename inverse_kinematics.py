import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import math
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

# 机械臂参数（根据您的C代码推断）
A1 = 100.0  # 基座高度
A2 = 150.0  # 第二段长度
A3 = 120.0  # 第三段长度
A4 = 80.0   # 末端工具长度

def inverse_kinematics_custom_j4(X, Y, Z, j4_custom=None):
    """
    计算逆运动学，支持自定义j4角度
    
    参数:
        X, Y, Z: 目标位置坐标
        j4_custom: 自定义的j4角度（度），如果为None则使用原来的自动补偿
    
    返回:
        j1, j2, j3, j4: 四个关节角度（度）
        success: 是否求解成功
    """
    
    # 底座旋转角
    j1 = math.atan2(Y, X) * 180.0 / math.pi
    
    if j4_custom is not None:
        # 如果指定了j4，需要重新计算末端位置
        # 考虑末端工具的方向
        j4_rad = j4_custom * math.pi / 180.0
        
        # 计算腕部位置（考虑末端工具方向）
        wrist_X = X - A4 * math.cos(j4_rad) * math.cos(math.atan2(Y, X))
        wrist_Y = Y - A4 * math.cos(j4_rad) * math.sin(math.atan2(Y, X))
        wrist_Z = Z - A4 * math.sin(j4_rad)
        
        # 平面距离
        r = math.sqrt(wrist_X*wrist_X + wrist_Y*wrist_Y)
        z = wrist_Z - A1
    else:
        # 原来的方法：平面距离（减去末端工具长度A4）
        r = math.sqrt(X*X + Y*Y) - A4
        z = Z - A1
    
    # 计算 D
    D = (r*r + z*z - A2*A2 - A3*A3) / (2 * A2 * A3)
    
    # 检查解的存在性
    if abs(D) > 1.0:
        print(f"警告：目标位置 ({X:.2f}, {Y:.2f}, {Z:.2f}) 超出工作空间范围")
        return None, None, None, None, False
    
    # 两个解，选择 elbow-down
    th3 = math.atan2(-math.sqrt(max(0.0, 1 - D*D)), D)
    th2 = math.atan2(z, r) - math.atan2(A3*math.sin(th3), A2 + A3*math.cos(th3))
    
    # 角度转换
    j2 = -th2 * 180.0 / math.pi + 90.0   # 修正 j2
    j3 = -th3 * 180.0 / math.pi
    
    if j4_custom is not None:
        j4 = j4_custom
    else:
        j4 = -(j2 + j3) + 90.0  # 自动补偿末端平行
    
    print(f"逆运动学结果: j1: {j1:.2f}°, j2: {j2:.2f}°, j3: {j3:.2f}°, j4: {j4:.2f}°")
    
    return j1, j2, j3, j4, True

def forward_kinematics(j1, j2, j3, j4):
    """
    正运动学：根据关节角度计算末端位置
    
    参数:
        j1, j2, j3, j4: 关节角度（度）
    
    返回:
        各关节位置和末端位置的坐标
    """
    # 转换为弧度
    j1_rad = j1 * math.pi / 180.0
    j2_rad = (j2 - 90.0) * math.pi / 180.0  # 修正回原始角度
    j3_rad = j3 * math.pi / 180.0
    j4_rad = j4 * math.pi / 180.0
    
    # 计算各关节位置
    # 基座
    base = np.array([0, 0, 0])
    
    # 第一关节（旋转后的位置）
    joint1 = np.array([0, 0, A1])
    
    # 第二关节
    joint2_x = A2 * math.cos(-j2_rad) * math.cos(j1_rad)
    joint2_y = A2 * math.cos(-j2_rad) * math.sin(j1_rad)
    joint2_z = A1 + A2 * math.sin(-j2_rad)
    joint2 = np.array([joint2_x, joint2_y, joint2_z])
    
    # 第三关节
    th23 = -j2_rad + (-j3_rad)
    joint3_x = (A2 * math.cos(-j2_rad) + A3 * math.cos(th23)) * math.cos(j1_rad)
    joint3_y = (A2 * math.cos(-j2_rad) + A3 * math.cos(th23)) * math.sin(j1_rad)
    joint3_z = A1 + A2 * math.sin(-j2_rad) + A3 * math.sin(th23)
    joint3 = np.array([joint3_x, joint3_y, joint3_z])
    
    # 末端位置（考虑j4角度）
    # 计算末端工具方向
    th234 = th23 + (-j4_rad + math.pi/2)  # 修正j4角度
    end_x = joint3_x + A4 * math.cos(th234) * math.cos(j1_rad)
    end_y = joint3_y + A4 * math.cos(th234) * math.sin(j1_rad)
    end_z = joint3_z + A4 * math.sin(th234)
    end_pos = np.array([end_x, end_y, end_z])
    
    return base, joint1, joint2, joint3, end_pos

def plot_robot_arm(j1, j2, j3, j4, target_pos=None, title="机械臂位置"):
    """
    绘制机械臂的3D图像
    
    参数:
        j1, j2, j3, j4: 关节角度（度）
        target_pos: 目标位置 [X, Y, Z]（可选）
        title: 图像标题
    """
    # 计算各关节位置
    base, joint1, joint2, joint3, end_pos = forward_kinematics(j1, j2, j3, j4)
    
    # 创建3D图像
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制机械臂连杆
    positions = np.array([base, joint1, joint2, joint3, end_pos])
    
    # 绘制连杆
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=3, label='机械臂')
    
    # 绘制关节点
    ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2], 
               c=['red', 'orange', 'yellow', 'green', 'blue'], 
               s=100, label='关节')
    
    # 标注关节
    labels = ['基座', '关节1', '关节2', '关节3', '末端']
    for i, (pos, label) in enumerate(zip(positions, labels)):
        ax.text(pos[0], pos[1], pos[2], f'  {label}', fontsize=8)
    
    # 如果有目标位置，绘制目标点
    if target_pos is not None:
        ax.scatter(target_pos[0], target_pos[1], target_pos[2], 
                   c='red', s=150, marker='*', label='目标位置')
    
    # 设置坐标轴
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_title(title)
    ax.legend()
    
    # 设置相等的坐标轴比例
    max_range = max(A1 + A2 + A3 + A4, 200)
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([0, max_range])
    
    plt.tight_layout()
    return fig, ax

def compare_j4_angles(X, Y, Z, j4_angles):
    """
    比较不同j4角度的效果
    
    参数:
        X, Y, Z: 目标位置
        j4_angles: j4角度列表
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), subplot_kw={'projection': '3d'})
    axes = axes.flatten()
    
    for i, j4 in enumerate(j4_angles):
        if i >= 4:
            break
            
        # 计算逆运动学
        j1, j2, j3, j4_result, success = inverse_kinematics_custom_j4(X, Y, Z, j4)
        
        if success:
            # 计算各关节位置
            base, joint1, joint2, joint3, end_pos = forward_kinematics(j1, j2, j3, j4_result)
            
            # 绘制机械臂
            positions = np.array([base, joint1, joint2, joint3, end_pos])
            axes[i].plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=3)
            axes[i].scatter(positions[:, 0], positions[:, 1], positions[:, 2], 
                           c=['red', 'orange', 'yellow', 'green', 'blue'], s=100)
            
            # 绘制目标位置
            axes[i].scatter(X, Y, Z, c='red', s=150, marker='*')
            
            # 设置标题和坐标轴
            axes[i].set_title(f'j4 = {j4}°\n实际末端: ({end_pos[0]:.1f}, {end_pos[1]:.1f}, {end_pos[2]:.1f})')
            axes[i].set_xlabel('X (mm)')
            axes[i].set_ylabel('Y (mm)')
            axes[i].set_zlabel('Z (mm)')
            
            # 设置坐标轴范围
            max_range = A1 + A2 + A3 + A4
            axes[i].set_xlim([-max_range/2, max_range/2])
            axes[i].set_ylim([-max_range/2, max_range/2])
            axes[i].set_zlim([0, max_range])
        else:
            axes[i].text(0.5, 0.5, 0.5, f'j4 = {j4}°\n无解', 
                        transform=axes[i].transAxes, ha='center', va='center')
    
    plt.suptitle(f'不同j4角度对比 - 目标位置: ({X}, {Y}, {Z})', fontsize=16)
    plt.tight_layout()
    return fig

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

if __name__ == "__main__":
    # 示例使用
    print("=== 逆运动学计算示例 ===")
    
    # 目标位置
    target_X, target_Y, target_Z = 200, 100, 150
    
    print(f"\n目标位置: ({target_X}, {target_Y}, {target_Z})")
    
    # 1. 使用原来的自动补偿方法
    print("\n1. 原来的自动补偿方法 (j4自动计算):")
    j1, j2, j3, j4, success = inverse_kinematics_custom_j4(target_X, target_Y, target_Z)
    
    if success:
        fig1 = plot_robot_arm(j1, j2, j3, j4, [target_X, target_Y, target_Z], 
                             "原始方法 - j4自动补偿")
        plt.savefig('/workspace/robot_arm_original.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 2. 使用自定义j4角度
    print("\n2. 自定义j4角度:")
    custom_j4_angles = [0, 30, 60, 90]
    
    for custom_j4 in custom_j4_angles:
        print(f"\n设定j4 = {custom_j4}°:")
        j1, j2, j3, j4, success = inverse_kinematics_custom_j4(target_X, target_Y, target_Z, custom_j4)
        
        if success:
            # 验证末端位置
            _, _, _, _, end_pos = forward_kinematics(j1, j2, j3, j4)
            print(f"实际末端位置: ({end_pos[0]:.2f}, {end_pos[1]:.2f}, {end_pos[2]:.2f})")
    
    # 3. 比较不同j4角度的效果
    print("\n3. 生成对比图像...")
    fig2 = compare_j4_angles(target_X, target_Y, target_Z, [0, 30, 60, 90])
    plt.savefig('/workspace/robot_arm_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. 生成单个自定义j4角度的示例
    print("\n4. 生成自定义j4=45°的示例...")
    j1, j2, j3, j4, success = inverse_kinematics_custom_j4(target_X, target_Y, target_Z, 45)
    if success:
        fig3 = plot_robot_arm(j1, j2, j3, j4, [target_X, target_Y, target_Z], 
                             "自定义j4=45° - 机械臂位置")
        plt.savefig('/workspace/robot_arm_custom_j4.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print("\n完成！图像已保存到工作目录。")