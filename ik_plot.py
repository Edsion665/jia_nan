#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
逆运动学（IK）示例：支持自定义末端姿态 j4（在 r-z 平面内的俯仰角 phi）。
- 约定：
  - 坐标系：Z 竖直向上；X、Y 水平；j1 为底座绕 Z 的偏航角。
  - r = sqrt(X^2 + Y^2)，IK 在 (r, z) 平面内求解 j2、j3（肩/肘俯仰）。
  - A1 为基座到第2关节的竖直高度；A2、A3 为臂长；A4 为末端工具长度。
  - 末端俯仰 phi（单位：度）定义为相对 r 轴（水平向外）逆时针为正：
    phi=0° 表示工具沿 r 轴水平向外；phi>0° 表示抬头（向上）。
  - 角度转换遵循你给出的 C 代码：
    j2 = -th2*180/π + 90，j3 = -th3*180/π，且原先固定末端水平时 j4 = -(j2+j3)+90。
    推广后：j4 = phi - (j2 + j3) + 90。

脚本功能：
- 提供 inverse_kinematics_with_pitch() 计算 j1..j4
- 绘制 3D 机械臂（含基座、高度 A1、各关节与末端）
- 命令行参数可修改 X/Y/Z、phi 以及 A1..A4
- 运行后在工作区保存 ik_demo.png 并打印角度
"""

from __future__ import annotations
import math
import argparse
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")  # 后端设为非交互，便于服务器保存图片
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401; 触发 3D 支持


@dataclass
class Links:
    A1: float  # 基座高度（Z 方向）
    A2: float  # 上臂长度
    A3: float  # 前臂长度
    A4: float  # 末端工具长度


def inverse_kinematics_with_pitch(
    X: float,
    Y: float,
    Z: float,
    phi_deg: float,
    links: Links,
    elbow: str = "down",
) -> Tuple[float, float, float, float, float, float]:
    """计算 4 自由度机械臂的逆运动学（带自定义末端俯仰 phi）。

    返回：(j1_deg, j2_deg, j3_deg, j4_deg, th2_rad, th3_rad)
    其中 th2/th3 为在 (r,z) 平面中、以 r 轴为参考的解算中间角（便于绘图）。
    """
    A1, A2, A3, A4 = links.A1, links.A2, links.A3, links.A4

    # 底座偏航角（绕 Z）
    j1_deg = math.degrees(math.atan2(Y, X))

    # 目标的平面距离 r 与竖直高度（相对地面），以及期望末端俯仰 phi
    r_target = math.hypot(X, Y)
    phi_rad = math.radians(phi_deg)

    # 先求腕心（A3 与 A4 的连接点）：从目标点沿着末端方向回退 A4
    r_wc = r_target - A4 * math.cos(phi_rad)
    z_wc = (Z - A1) - A4 * math.sin(phi_rad)

    # 2R 平面臂求解
    D = (r_wc * r_wc + z_wc * z_wc - A2 * A2 - A3 * A3) / (2.0 * A2 * A3)
    if D < -1.0000001 or D > 1.0000001:
        raise ValueError(
            f"目标超出可达工作空间：D={D:.6f}，请调小 (X,Y,Z) 或调整 phi/A1..A4。"
        )
    # 数值安全：
    D = max(-1.0, min(1.0, D))

    if elbow.lower() == "down":
        th3 = math.atan2(-math.sqrt(max(0.0, 1.0 - D * D)), D)
    else:
        th3 = math.atan2(math.sqrt(max(0.0, 1.0 - D * D)), D)

    th2 = math.atan2(z_wc, r_wc) - math.atan2(A3 * math.sin(th3), A2 + A3 * math.cos(th3))

    # 映射到关节角（遵循你给出的 C 代码转换约定）
    j2_deg = -math.degrees(th2) + 90.0
    j3_deg = -math.degrees(th3)

    # 推广公式：当 phi=0 时退化为原式 j4 = -(j2+j3)+90
    j4_deg = phi_deg - (j2_deg + j3_deg) + 90.0

    return j1_deg, j2_deg, j3_deg, j4_deg, th2, th3


def _axes_set_equal(ax: plt.Axes) -> None:
    """让 3D 坐标轴刻度比例相同。"""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])

    x_middle = np.mean(x_limits)
    y_middle = np.mean(y_limits)
    z_middle = np.mean(z_limits)

    plot_radius = 0.5 * max([x_range, y_range, z_range])

    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])


def plot_arm(
    X: float,
    Y: float,
    Z: float,
    phi_deg: float,
    links: Links,
    elbow: str = "down",
    save_path: str = "ik_demo.png",
) -> Tuple[float, float, float, float]:
    """计算 IK 并绘制 3D 机械臂，返回 (j1, j2, j3, j4)。"""
    j1, j2, j3, j4, th2, th3 = inverse_kinematics_with_pitch(X, Y, Z, phi_deg, links, elbow)

    # 以 r 轴为参考的平面几何，求各关节在 (r,z) 的坐标
    A1, A2, A3, A4 = links.A1, links.A2, links.A3, links.A4
    phi_rad = math.radians(phi_deg)
    j1_rad = math.radians(j1)

    # 关节点（世界坐标）
    p0 = np.array([0.0, 0.0, 0.0])                  # 地面原点（可视化参考）
    p1 = np.array([0.0, 0.0, A1])                   # 肩/第二关节所在高度

    r2 = A2 * math.cos(th2)
    z2 = A1 + A2 * math.sin(th2)
    p2 = np.array([
        r2 * math.cos(j1_rad),
        r2 * math.sin(j1_rad),
        z2,
    ])

    r3 = r2 + A3 * math.cos(th2 + th3)              # 腕心 (A3末端)
    z3 = z2 + A3 * math.sin(th2 + th3)
    p3 = np.array([
        r3 * math.cos(j1_rad),
        r3 * math.sin(j1_rad),
        z3,
    ])

    r4 = r3 + A4 * math.cos(phi_rad)                # 工具末端
    z4 = z3 + A4 * math.sin(phi_rad)
    p4 = np.array([
        r4 * math.cos(j1_rad),
        r4 * math.sin(j1_rad),
        z4,
    ])

    # 绘图
    fig = plt.figure(figsize=(7, 6), dpi=140)
    ax = fig.add_subplot(111, projection="3d")

    # 臂段
    xs = [p1[0], p2[0], p3[0], p4[0]]
    ys = [p1[1], p2[1], p3[1], p4[1]]
    zs = [p1[2], p2[2], p3[2], p4[2]]

    # 基座立柱
    ax.plot([0, 0], [0, 0], [0, A1], "k--", lw=1, alpha=0.6)

    ax.plot(xs, ys, zs, "-o", color="#1f77b4", lw=2, ms=6)

    # 目标点
    ax.scatter([X], [Y], [Z], color="#d62728", s=40, label="Target")

    # 末端方向（小箭头）
    dir_scale = max(links.A2 + links.A3 + links.A4, 1.0) * 0.1
    tip_dir = np.array([
        dir_scale * math.cos(phi_rad) * math.cos(j1_rad),
        dir_scale * math.cos(phi_rad) * math.sin(j1_rad),
        dir_scale * math.sin(phi_rad),
    ])
    ax.quiver(p4[0], p4[1], p4[2], tip_dir[0], tip_dir[1], tip_dir[2],
              color="#ff7f0e", length=1.0, normalize=False)

    reach = links.A2 + links.A3 + links.A4 + max(abs(links.A1), 1.0)
    lim = max(reach, abs(X) + abs(Y) + abs(Z), 1.0)
    lim = max(lim, 1.5 * (links.A2 + links.A3))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(0, max(lim, links.A1 + links.A2 + links.A3 + links.A4))
    _axes_set_equal(ax)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(
        f"IK with custom j4 (phi={phi_deg:.1f}°)\n"
        f"j1={j1:.2f}°, j2={j2:.2f}°, j3={j3:.2f}°, j4={j4:.2f}°"
    )
    ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)

    return j1, j2, j3, j4


def main() -> None:
    parser = argparse.ArgumentParser(description="IK demo with custom end-effector pitch (j4)")
    parser.add_argument("--X", type=float, default=180.0, help="目标 X 坐标")
    parser.add_argument("--Y", type=float, default=60.0, help="目标 Y 坐标")
    parser.add_argument("--Z", type=float, default=100.0, help="目标 Z 坐标")
    parser.add_argument("--phi", type=float, default=30.0, help="末端俯仰（度），0=水平向外")
    parser.add_argument("--A1", type=float, default=80.0, help="基座高度 A1")
    parser.add_argument("--A2", type=float, default=120.0, help="上臂 A2")
    parser.add_argument("--A3", type=float, default=100.0, help="前臂 A3")
    parser.add_argument("--A4", type=float, default=60.0, help="工具长度 A4")
    parser.add_argument("--elbow", type=str, default="down", choices=["down", "up"], help="肘式（down/up）")
    parser.add_argument("--out", type=str, default="/workspace/ik_demo.png", help="输出图片路径")
    args = parser.parse_args()

    links = Links(A1=args.A1, A2=args.A2, A3=args.A3, A4=args.A4)

    try:
        j1, j2, j3, j4 = plot_arm(
            X=args.X, Y=args.Y, Z=args.Z, phi_deg=args.phi,
            links=links, elbow=args.elbow, save_path=args.out,
        )
    except ValueError as e:
        print(str(e))
        return

    print(f"j1: {j1:.2f}°, j2: {j2:.2f}°, j3: {j3:.2f}°, j4: {j4:.2f}°")
    print(f"图片已保存: {args.out}")


if __name__ == "__main__":
    main()
