#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import argparse
from dataclasses import dataclass
from typing import Tuple, List

import numpy as np
import matplotlib
matplotlib.use("Agg")  # 非交互环境下保存图片
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  # 仅用于 3D 投影注册


@dataclass
class LinkLengths:
    base_to_shoulder_z: float  # A1: 底座到肩关节的垂直高度
    upper_arm: float           # A2: 肩到肘
    forearm: float             # A3: 肘到腕
    tool: float                # A4: 腕到工具端点长度（末端执行器长度）


def solve_inverse_kinematics(
    x: float,
    y: float,
    z: float,
    tool_pitch_deg: float,
    lengths: LinkLengths,
    elbow_down: bool = True,
) -> Tuple[float, float, float, float]:
    """
    4 轴机械臂（R-R-R-R）逆解：自定义末端相对于地面的俯仰角（tool_pitch_deg）。

    约定：
    - j1 为关于 Z 轴的底座偏航角（deg），范围 (-180, 180]
    - j2/j3 为平面内关节角（deg），与常见舵机装配有偏置映射：
        j2 = -theta2_deg + 90
        j3 = -theta3_deg
      其中 theta2/theta3 为几何解中的数学角（rad），从平面 r 轴（水平向外）正向测量。
    - 输入的 tool_pitch_deg 为末端相对于地面 r-z 平面的俯仰角（deg）。
      tool_pitch=0 表示末端与地面平行并指向水平外侧（原始代码等效情况）。
    - 返回的第 4 关节角为“舵机 j4 角”（deg），其满足：
        j4_deg = (theta2 + theta3)_deg - tool_pitch_deg
      这样末端实际俯仰角 = (theta2 + theta3)_deg - j4_deg = tool_pitch_deg。
    """
    a1 = lengths.base_to_shoulder_z
    a2 = lengths.upper_arm
    a3 = lengths.forearm
    a4 = lengths.tool

    # j1：底座偏航
    j1_deg = math.degrees(math.atan2(y, x))

    # 将末端点减去工具在给定俯仰下的投影，得到腕心（关节3末端）目标点
    tool_pitch_rad = math.radians(tool_pitch_deg)
    radius_target = math.hypot(x, y)

    # 平面 r-z 中的腕心坐标（相对肩关节高度 a1 原点）
    r_wrist = radius_target - a4 * math.cos(tool_pitch_rad)
    z_wrist = (z - a1) - a4 * math.sin(tool_pitch_rad)

    # 2R 平面逆解
    denom = 2.0 * a2 * a3
    D = (r_wrist * r_wrist + z_wrist * z_wrist - a2 * a2 - a3 * a3) / denom

    # 可达性检测
    if D < -1.0 or D > 1.0:
        raise ValueError(
            f"目标不可达：D={D:.5f} 超出 [-1,1]，请调整末端位姿或连杆长度。"
        )

    # 肘解（两组）
    sin_th3 = math.sqrt(max(0.0, 1.0 - D * D))
    if elbow_down:
        sin_th3 = -sin_th3
    th3 = math.atan2(sin_th3, D)

    th2 = math.atan2(z_wrist, r_wrist) - math.atan2(a3 * math.sin(th3), a2 + a3 * math.cos(th3))

    # 舵机角映射
    j2_deg = -math.degrees(th2) + 90.0
    j3_deg = -math.degrees(th3)

    # 由工具俯仰得到舵机 j4 角
    j4_deg = (math.degrees(th2 + th3) - tool_pitch_deg)

    return j1_deg, j2_deg, j3_deg, j4_deg


def forward_kinematics_points(
    j1_deg: float,
    j2_deg: float,
    j3_deg: float,
    tool_pitch_deg: float,
    lengths: LinkLengths,
) -> List[np.ndarray]:
    """给定关节角（j1/j2/j3 为舵机角，末端俯仰为地面参考），返回各关键点坐标。

    返回点序列：[base, shoulder, elbow, wrist, tool_tip]
    """
    a1 = lengths.base_to_shoulder_z
    a2 = lengths.upper_arm
    a3 = lengths.forearm
    a4 = lengths.tool

    # 将舵机角映射回数学角
    # j2 = -theta2_deg + 90 => theta2_deg = 90 - j2
    # j3 = -theta3_deg      => theta3_deg = -j3
    theta2 = math.radians(90.0 - j2_deg)
    theta3 = math.radians(-j3_deg)
    yaw = math.radians(j1_deg)
    tool_pitch = math.radians(tool_pitch_deg)

    # 平面 r-z 中各点（以肩关节处 z=0 作为原点）
    r_elbow = a2 * math.cos(theta2)
    z_elbow = a2 * math.sin(theta2)

    r_wrist = r_elbow + a3 * math.cos(theta2 + theta3)
    z_wrist = z_elbow + a3 * math.sin(theta2 + theta3)

    # 工具末端相对于腕心：按给定的地面俯仰
    r_tip = r_wrist + a4 * math.cos(tool_pitch)
    z_tip = z_wrist + a4 * math.sin(tool_pitch)

    # 将 r-z 平面坐标旋转到 3D（由 j1 决定平面朝向），并加上基座高度 a1
    def rz_to_xyz(r_val: float, z_val: float) -> np.ndarray:
        x_val = r_val * math.cos(yaw)
        y_val = r_val * math.sin(yaw)
        return np.array([x_val, y_val, z_val + a1], dtype=float)

    base = np.array([0.0, 0.0, 0.0], dtype=float)
    shoulder = np.array([0.0, 0.0, a1], dtype=float)
    elbow = rz_to_xyz(r_elbow, z_elbow)
    wrist = rz_to_xyz(r_wrist, z_wrist)
    tool_tip = rz_to_xyz(r_tip, z_tip)

    return [base, shoulder, elbow, wrist, tool_tip]


def plot_arm(points: List[np.ndarray], lengths: LinkLengths, out_path: str = "ik_plot.png") -> None:
    base, shoulder, elbow, wrist, tip = points

    fig = plt.figure(figsize=(7, 6), dpi=120)
    ax = fig.add_subplot(111, projection='3d')

    # 连杆
    xs = [base[0], shoulder[0], elbow[0], wrist[0], tip[0]]
    ys = [base[1], shoulder[1], elbow[1], wrist[1], tip[1]]
    zs = [base[2], shoulder[2], elbow[2], wrist[2], tip[2]]

    ax.plot(xs[:2], ys[:2], zs[:2], '-o', color='#5A9BD5', lw=3, label='A1')
    ax.plot(xs[1:3], ys[1:3], zs[1:3], '-o', color='#ED7D31', lw=3, label='A2')
    ax.plot(xs[2:4], ys[2:4], zs[2:4], '-o', color='#70AD47', lw=3, label='A3')
    ax.plot(xs[3:5], ys[3:5], zs[3:5], '-o', color='#A5A5A5', lw=3, label='A4')

    ax.scatter([0], [0], [0], c='k', s=30)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('4-DOF Arm (Custom j4 / tool pitch)')
    ax.legend(loc='upper left')

    # 设定等比例坐标
    _set_axes_equal(ax)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def _set_axes_equal(ax: plt.Axes) -> None:
    """使 3D 坐标轴比例相同。"""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    x_middle = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0])
    y_middle = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0])
    z_middle = np.mean(z_limits)

    plot_radius = 0.5 * max([x_range, y_range, z_range])

    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])


def demo_and_plot(args) -> None:
    lengths = LinkLengths(
        base_to_shoulder_z=args.A1,
        upper_arm=args.A2,
        forearm=args.A3,
        tool=args.A4,
    )

    j1, j2, j3, j4 = solve_inverse_kinematics(
        x=args.X, y=args.Y, z=args.Z,
        tool_pitch_deg=args.j4,  # 将 j4 视为末端相对于地面的俯仰角
        lengths=lengths,
        elbow_down=not args.elbow_up,
    )

    # 输出关节角
    print(f"j1: {j1:.2f} deg, j2: {j2:.2f} deg, j3: {j3:.2f} deg, j4(servo): {j4:.2f} deg")

    # 前向验证并绘图
    pts = forward_kinematics_points(j1, j2, j3, tool_pitch_deg=args.j4, lengths=lengths)
    plot_arm(pts, lengths, out_path=args.out)
    print(f"图像已保存: {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="4-DOF 机械臂 IK（自定义末端俯仰 j4）并绘图")
    parser.add_argument('--X', type=float, default=180.0, help='目标 X 坐标')
    parser.add_argument('--Y', type=float, default=60.0, help='目标 Y 坐标')
    parser.add_argument('--Z', type=float, default=120.0, help='目标 Z 坐标')
    parser.add_argument('--j4', type=float, default=0.0, help='末端相对于地面的俯仰角 (deg)')

    parser.add_argument('--A1', type=float, default=90.0, help='连杆 A1 (base->shoulder, 垂直)')
    parser.add_argument('--A2', type=float, default=120.0, help='连杆 A2 (upper arm)')
    parser.add_argument('--A3', type=float, default=120.0, help='连杆 A3 (forearm)')
    parser.add_argument('--A4', type=float, default=60.0, help='连杆 A4 (tool)')

    parser.add_argument('--elbow_up', action='store_true', help='使用肘上解（默认肘下）')
    parser.add_argument('--out', type=str, default='ik_plot.png', help='输出图片路径')

    demo_and_plot(parser.parse_args())
