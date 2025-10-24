#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机械臂逆运动学演示程序
支持自定义j4角度的逆运动学计算和可视化
"""

from inverse_kinematics import inverse_kinematics_custom_j4, plot_robot_arm, compare_j4_angles
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

def demo_custom_j4():
    """演示自定义j4角度的功能"""
    print("=== 机械臂逆运动学演示 ===")
    
    # 目标位置
    target_X, target_Y, target_Z = 200, 100, 150
    print(f"目标位置: ({target_X}, {target_Y}, {target_Z})")
    
    # 测试不同的j4角度
    j4_values = [0, 30, 45, 60, 90]
    
    print("\n各种j4角度的计算结果:")
    print("j4角度 | j1     | j2     | j3     | 末端位置")
    print("-" * 55)
    
    valid_results = []
    
    for j4 in j4_values:
        j1, j2, j3, j4_result, success = inverse_kinematics_custom_j4(
            target_X, target_Y, target_Z, j4
        )
        
        if success:
            # 验证末端位置
            from inverse_kinematics import forward_kinematics
            _, _, _, _, end_pos = forward_kinematics(j1, j2, j3, j4_result)
            
            print(f"{j4:4d}°  | {j1:6.1f} | {j2:6.1f} | {j3:6.1f} | ({end_pos[0]:.1f}, {end_pos[1]:.1f}, {end_pos[2]:.1f})")
            valid_results.append((j4, j1, j2, j3, j4_result, end_pos))
        else:
            print(f"{j4:4d}°  | 无解")
    
    # 生成单个示例图像
    if valid_results:
        j4, j1, j2, j3, j4_result, end_pos = valid_results[2]  # 选择45度的结果
        print(f"\n生成j4={j4}°的机械臂位置图...")
        
        fig = plot_robot_arm(j1, j2, j3, j4_result, [target_X, target_Y, target_Z], 
                            f"Custom j4={j4}° - Robot Arm Position")
        plt.savefig(f'/workspace/demo_j4_{j4}.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"图像已保存为: demo_j4_{j4}.png")
    
    # 生成对比图像
    print("\n生成不同j4角度对比图...")
    fig = compare_j4_angles(target_X, target_Y, target_Z, [0, 30, 60, 90])
    plt.savefig('/workspace/demo_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("对比图已保存为: demo_comparison.png")

def calculate_single_position(X, Y, Z, j4_angle=None):
    """
    计算单个位置的逆运动学
    
    参数:
        X, Y, Z: 目标位置坐标 (mm)
        j4_angle: 指定的j4角度 (度)，None表示自动计算
    
    返回:
        关节角度和末端实际位置
    """
    print(f"\n计算目标位置 ({X}, {Y}, {Z}) 的逆运动学:")
    
    if j4_angle is not None:
        print(f"指定j4角度: {j4_angle}°")
    else:
        print("j4角度: 自动补偿")
    
    j1, j2, j3, j4, success = inverse_kinematics_custom_j4(X, Y, Z, j4_angle)
    
    if success:
        # 验证结果
        from inverse_kinematics import forward_kinematics
        _, _, _, _, end_pos = forward_kinematics(j1, j2, j3, j4)
        
        print(f"关节角度: j1={j1:.2f}°, j2={j2:.2f}°, j3={j3:.2f}°, j4={j4:.2f}°")
        print(f"实际末端位置: ({end_pos[0]:.2f}, {end_pos[1]:.2f}, {end_pos[2]:.2f})")
        
        # 计算位置误差
        error = ((end_pos[0]-X)**2 + (end_pos[1]-Y)**2 + (end_pos[2]-Z)**2)**0.5
        print(f"位置误差: {error:.2f} mm")
        
        return j1, j2, j3, j4, end_pos
    else:
        print("无解！目标位置可能超出工作空间范围。")
        return None

if __name__ == "__main__":
    # 运行演示
    demo_custom_j4()
    
    print("\n" + "="*50)
    print("单独计算示例:")
    
    # 示例1: 自动j4
    calculate_single_position(150, 80, 200)
    
    # 示例2: 指定j4=30度
    calculate_single_position(150, 80, 200, 30)
    
    # 示例3: 指定j4=90度
    calculate_single_position(150, 80, 200, 90)
    
    print("\n演示完成！")