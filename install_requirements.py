#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数学建模竞赛 - 生产过程决策问题
Python环境配置脚本
Author: 数学建模团队
Date: 2024
"""

import subprocess
import sys

def install_packages():
    """安装所有必需的Python包"""
    
    # 基础数据处理库
    basic_packages = [
        "numpy>=1.21.0",
        "pandas>=1.3.0", 
        "scipy>=1.7.0",
        "scikit-learn>=1.0.0"
    ]
    
    # 可视化库
    visualization_packages = [
        "matplotlib>=3.4.0",
        "seaborn>=0.11.0",
        "plotly>=5.0.0",
        "graphviz>=0.20.0"
    ]
    
    # 优化算法库
    optimization_packages = [
        "cvxpy>=1.2.0",           # 凸优化
        "pulp>=2.5.0",            # 线性规划
        "deap>=1.3.0",            # 遗传算法
        "pyomo>=6.4.0",           # 数学规划
        "optuna>=3.0.0"           # 超参数优化
    ]
    
    # 机器学习/深度学习库
    ml_packages = [
        "torch>=1.12.0",          # PyTorch
        "torch-geometric>=2.0.0", # 图神经网络
        "transformers>=4.20.0",   # 注意力机制
        "gymnasium>=0.26.0",      # 强化学习环境
        "stable-baselines3>=1.6.0" # 强化学习算法
    ]
    
    # 贝叶斯推理库
    bayesian_packages = [
        "pymc>=4.0.0",           # 贝叶斯建模
        "arviz>=0.12.0",         # 贝叶斯可视化
        "bambi>=0.8.0"           # 贝叶斯回归
    ]
    
    # 图算法库
    graph_packages = [
        "networkx>=2.8.0",       # 图论算法
        "igraph>=0.9.0",         # 高效图计算
        "node2vec>=0.4.0"        # 图嵌入
    ]
    
    # 数据增强库
    data_packages = [
        "imbalanced-learn>=0.9.0", # 数据平衡
        "missingno>=0.5.0",         # 缺失值可视化
        "fancyimpute>=0.7.0",       # 高级插值
        "faker>=15.0.0"             # 数据生成
    ]
    
    # 合并所有包
    all_packages = (basic_packages + visualization_packages + 
                   optimization_packages + ml_packages + 
                   bayesian_packages + graph_packages + data_packages)
    
    print("🚀 开始安装数学建模竞赛所需的Python库...")
    print(f"📦 总计需要安装 {len(all_packages)} 个包")
    
    for i, package in enumerate(all_packages, 1):
        try:
            print(f"\n[{i}/{len(all_packages)}] 正在安装: {package}")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✅ {package} 安装成功")
        except subprocess.CalledProcessError as e:
            print(f"❌ {package} 安装失败: {e}")
            continue
    
    print("\n🎉 Python环境配置完成！")
    print("\n📋 已安装的核心库总结：")
    print("   • 数据处理: numpy, pandas, scipy")
    print("   • 机器学习: scikit-learn, torch, torch-geometric") 
    print("   • 优化算法: cvxpy, pulp, deap, pyomo")
    print("   • 贝叶斯推理: pymc, arviz")
    print("   • 图算法: networkx, igraph")
    print("   • 可视化: matplotlib, seaborn, plotly")

if __name__ == "__main__":
    install_packages()