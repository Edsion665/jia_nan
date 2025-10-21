#!/usr/bin/env python3
"""
DQN机械臂避障项目安装脚本
"""

import os
import sys
import subprocess

def install_requirements():
    """安装依赖包"""
    print("安装依赖包...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ 依赖包安装成功")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ 依赖包安装失败: {e}")
        return False

def create_directories():
    """创建必要的目录"""
    directories = ["models", "logs", "results"]
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✅ 创建目录: {directory}")
        else:
            print(f"📁 目录已存在: {directory}")

def check_python_version():
    """检查Python版本"""
    if sys.version_info < (3, 7):
        print("❌ 需要Python 3.7或更高版本")
        return False
    else:
        print(f"✅ Python版本: {sys.version}")
        return True

def test_imports():
    """测试关键模块导入"""
    test_modules = [
        "numpy", "matplotlib", "torch", "gym"
    ]
    
    failed_modules = []
    
    for module in test_modules:
        try:
            __import__(module)
            print(f"✅ {module} 导入成功")
        except ImportError:
            print(f"❌ {module} 导入失败")
            failed_modules.append(module)
    
    return len(failed_modules) == 0

def main():
    """主安装函数"""
    print("=" * 50)
    print("DQN机械臂避障项目安装")
    print("=" * 50)
    
    # 检查Python版本
    if not check_python_version():
        return False
    
    # 创建目录
    create_directories()
    
    # 安装依赖
    if not install_requirements():
        return False
    
    # 测试导入
    print("\n测试关键模块导入...")
    if not test_imports():
        print("⚠️  某些模块导入失败，可能需要手动安装")
    
    print("\n" + "=" * 50)
    print("安装完成！")
    print("=" * 50)
    print("快速开始:")
    print("1. 运行演示: python3 demo.py")
    print("2. 开始训练: python3 train_dqn.py")
    print("3. 查看帮助: python3 train_dqn.py --help")
    print("=" * 50)
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)