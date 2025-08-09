#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数学建模竞赛 - 数据预处理模块
包含缺失值处理、异常值检测、数据转换、数据补充等功能
Author: 数学建模团队
Date: 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.neighbors import LocalOutlierFactor
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class DataPreprocessor:
    """数据预处理类"""
    
    def __init__(self):
        self.scaler_standard = StandardScaler()
        self.scaler_minmax = MinMaxScaler()
        self.knn_imputer = KNNImputer(n_neighbors=3)
        
    def load_raw_data(self):
        """加载原始数据（根据题目表格）"""
        
        # 表1: 企业生产各车间质量情况 (问题2)
        table1_data = {
            '零配件': [1, 2, 3, 4, 5, 6, 7, 8],
            '次品率1': [0.10, 0.10, 0.10, 0.10, 0.10, 0.05, 0.05, 0.05],
            '检测成本1': [2, 1, 2, 1, 8, 1, 1, 2],
            '次品率2': [0.10, 0.10, 0.10, 0.10, 0.10, 0.05, 0.05, 0.05], 
            '检测成本2': [18, 18, 18, 18, 18, 18, 18, 18],
            '次品率3': [3, 3, 3, 1, 3, 3, 3, 3],
            '检测成本3': [0.20, 0.20, 0.20, 0.20, 0.20, 0.05, 0.05, 0.05],
            '检测成本4': [6, 6, 6, 2, 6, 6, 6, 6],
            '次品率4': [3, 3, 3, 2, 3, 3, 3, 3],
            '检测成本5': [56, 56, 56, 56, 56, 56, 56, 56],
            '次品率5': [6, 6, 6, 30, 6, 18, 10, 10],
            '次品率6': [5, 5, 5, 5, 5, 5, 5, 5]
        }
        
        # 表2: 企业在各车间质量情况 (问题3)
        table2_data = {
            '零配件': [1, 2, 3, 4, 5, 6],
            '次品率': [0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
            '检测成本': [2, 4, 12, 2, 8, 12],
            '次品率_半成品': [1, 1, 2, 2, 1, 1],
            '半成品': [1, 2, 3, np.nan, np.nan, np.nan],  # 人工引入缺失值示例
            '次品率_成品': [0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
            '检测成本_成品': [8, 8, 8, 8, 8, 8],
            '装配成本': [4, 4, 4, 4, 6, 6]
        }
        
        self.df1 = pd.DataFrame(table1_data)
        self.df2 = pd.DataFrame(table2_data)
        
        # 工艺流程图信息 (图1)
        self.process_flow = {
            '零配件_半成品1': [1, 2],      # 零配件1,2 → 半成品1
            '零配件_半成品2': [3, 4, 5, 6], # 零配件3,4,5,6 → 半成品2  
            '零配件_半成品3': [7, 8],      # 零配件7,8 → 半成品3
            '半成品_成品': [1, 2, 3]       # 半成品1,2,3 → 成品
        }
        
        return self.df1, self.df2, self.process_flow
    
    def detect_missing_values(self, df, name="数据表"):
        """检测缺失值"""
        print(f"\n📊 {name} 缺失值检测结果:")
        print("-" * 50)
        
        missing_info = df.isnull().sum()
        missing_percent = (df.isnull().sum() / len(df)) * 100
        
        missing_df = pd.DataFrame({
            '缺失数量': missing_info,
            '缺失比例(%)': missing_percent.round(2)
        })
        
        print(missing_df[missing_df['缺失数量'] > 0])
        
        # 缺失值可视化
        if missing_info.sum() > 0:
            plt.figure(figsize=(10, 6))
            missing_df[missing_df['缺失数量'] > 0]['缺失比例(%)'].plot(kind='bar')
            plt.title(f'{name} - 缺失值比例')
            plt.ylabel('缺失比例 (%)')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
        
        return missing_df
    
    def handle_missing_values(self, df, method='knn'):
        """处理缺失值"""
        print(f"\n🔧 使用 {method.upper()} 方法处理缺失值...")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if method == 'knn':
            # KNN填充 - 适合生产数据的相关性特征
            df_filled = df.copy()
            if len(numeric_cols) > 0:
                df_filled[numeric_cols] = self.knn_imputer.fit_transform(df[numeric_cols])
            
        elif method == 'interpolate':
            # 线性插值 - 适合时间序列数据
            df_filled = df.interpolate(method='linear')
            
        elif method == 'mean':
            # 均值填充 - 适合数据分布较均匀的情况
            df_filled = df.fillna(df.mean())
            
        print("✅ 缺失值处理完成")
        return df_filled
    
    def detect_outliers(self, df, columns=None, method='iqr'):
        """异常值检测"""
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns
            
        outliers_info = {}
        
        print(f"\n🔍 使用 {method.upper()} 方法检测异常值...")
        print("-" * 50)
        
        for col in columns:
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
                outliers_info[col] = {
                    'count': len(outliers),
                    'indices': outliers.index.tolist(),
                    'values': outliers[col].tolist(),
                    'bounds': (lower_bound, upper_bound)
                }
                
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers = df[z_scores > 3]
                outliers_info[col] = {
                    'count': len(outliers),
                    'indices': outliers.index.tolist(),
                    'values': outliers[col].tolist()
                }
        
        # 打印异常值信息
        for col, info in outliers_info.items():
            if info['count'] > 0:
                print(f"{col}: 发现 {info['count']} 个异常值")
                print(f"  异常值: {info['values']}")
            else:
                print(f"{col}: 未发现异常值")
        
        return outliers_info
    
    def visualize_outliers(self, df, columns=None):
        """异常值可视化"""
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns
            
        n_cols = len(columns)
        fig, axes = plt.subplots(2, (n_cols + 1) // 2, figsize=(15, 8))
        axes = axes.flatten() if n_cols > 1 else [axes]
        
        for i, col in enumerate(columns):
            # 箱线图
            sns.boxplot(data=df, y=col, ax=axes[i])
            axes[i].set_title(f'{col} - 箱线图')
            axes[i].grid(True, alpha=0.3)
        
        # 隐藏多余的子图
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
            
        plt.tight_layout()
        plt.show()
    
    def handle_outliers(self, df, outliers_info, method='cap'):
        """处理异常值"""
        print(f"\n🔧 使用 {method} 方法处理异常值...")
        
        df_processed = df.copy()
        
        for col, info in outliers_info.items():
            if info['count'] > 0:
                if method == 'cap':
                    # 截断法：将异常值替换为边界值
                    if 'bounds' in info:
                        lower_bound, upper_bound = info['bounds']
                        df_processed[col] = df_processed[col].clip(lower_bound, upper_bound)
                        
                elif method == 'remove':
                    # 删除法：删除异常值行（慎用，会减少样本量）
                    df_processed = df_processed.drop(info['indices'])
                    
                elif method == 'transform':
                    # 变换法：对数据进行变换
                    df_processed[col] = np.log1p(df_processed[col])
        
        print("✅ 异常值处理完成")
        return df_processed
    
    def data_transformation(self, df, columns=None, method='standard'):
        """数据标准化/归一化"""
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns
            
        print(f"\n🔄 使用 {method} 方法进行数据变换...")
        
        df_transformed = df.copy()
        
        if method == 'standard':
            # Z-score标准化: (x - μ) / σ
            df_transformed[columns] = self.scaler_standard.fit_transform(df[columns])
            print("📝 标准化公式: X_std = (X - μ) / σ")
            
        elif method == 'minmax':
            # Min-Max归一化: (x - min) / (max - min)
            df_transformed[columns] = self.scaler_minmax.fit_transform(df[columns])
            print("📝 归一化公式: X_norm = (X - X_min) / (X_max - X_min)")
            
        elif method == 'robust':
            # 鲁棒缩放: (x - median) / IQR
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler()
            df_transformed[columns] = scaler.fit_transform(df[columns])
            print("📝 鲁棒缩放公式: X_robust = (X - median) / IQR")
        
        print("✅ 数据变换完成")
        return df_transformed
    
    def generate_supplementary_data(self):
        """生成补充数据"""
        print("\n📈 生成补充数据...")
        
        # 检测准确率数据（基于设备类型假设）
        detection_accuracy = pd.DataFrame({
            '零配件': range(1, 9),
            '检测准确率': [0.95, 0.92, 0.93, 0.96, 0.91, 0.94, 0.95, 0.93],
            '误检率': [0.03, 0.05, 0.04, 0.02, 0.06, 0.04, 0.03, 0.04],
            '漏检率': [0.02, 0.03, 0.03, 0.02, 0.03, 0.02, 0.02, 0.03]
        })
        
        # 质量损失成本（基于零件重要性假设）
        quality_loss = pd.DataFrame({
            '零配件': range(1, 9),
            '单件价值': [50, 45, 60, 55, 80, 70, 40, 35],
            '不合格损失率': [0.3, 0.2, 0.25, 0.3, 0.35, 0.25, 0.15, 0.1],
            '返工成本': [15, 12, 18, 16, 25, 20, 8, 6]
        })
        
        # 生产节拍数据（基于工艺复杂度假设）
        production_rate = pd.DataFrame({
            '零配件': range(1, 9),
            '生产节拍_秒': [120, 90, 150, 110, 200, 180, 80, 70],
            '检测时间_秒': [30, 25, 40, 35, 60, 50, 20, 18],
            '批次大小': [100, 100, 50, 80, 30, 40, 120, 150]
        })
        
        print("✅ 补充数据生成完成")
        print("📋 补充数据包括:")
        print("   • 检测准确率、误检率、漏检率")
        print("   • 单件价值、不合格损失率、返工成本") 
        print("   • 生产节拍、检测时间、批次大小")
        
        return detection_accuracy, quality_loss, production_rate
    
    def comprehensive_preprocessing(self):
        """综合预处理流程"""
        print("🚀 开始数据预处理流程...")
        print("=" * 60)
        
        # 1. 加载原始数据
        df1, df2, process_flow = self.load_raw_data()
        
        # 2. 缺失值检测与处理
        self.detect_missing_values(df1, "表1")
        self.detect_missing_values(df2, "表2")
        
        df1_filled = self.handle_missing_values(df1, method='knn')
        df2_filled = self.handle_missing_values(df2, method='knn')
        
        # 3. 异常值检测与处理
        outliers1 = self.detect_outliers(df1_filled)
        outliers2 = self.detect_outliers(df2_filled)
        
        self.visualize_outliers(df1_filled)
        self.visualize_outliers(df2_filled)
        
        df1_clean = self.handle_outliers(df1_filled, outliers1, method='cap')
        df2_clean = self.handle_outliers(df2_filled, outliers2, method='cap')
        
        # 4. 数据标准化
        # 成本数据用归一化，次品率数据用标准化
        cost_columns1 = [col for col in df1_clean.columns if '检测成本' in col]
        rate_columns1 = [col for col in df1_clean.columns if '次品率' in col]
        
        df1_final = df1_clean.copy()
        if cost_columns1:
            df1_final[cost_columns1] = self.scaler_minmax.fit_transform(df1_clean[cost_columns1])
        if rate_columns1:
            df1_final[rate_columns1] = self.scaler_standard.fit_transform(df1_clean[rate_columns1])
            
        # 对表2进行类似处理
        cost_columns2 = [col for col in df2_clean.columns if '成本' in col]
        rate_columns2 = [col for col in df2_clean.columns if '次品率' in col]
        
        df2_final = df2_clean.copy()
        if cost_columns2:
            df2_final[cost_columns2] = MinMaxScaler().fit_transform(df2_clean[cost_columns2])
        if rate_columns2:
            df2_final[rate_columns2] = StandardScaler().fit_transform(df2_clean[rate_columns2])
        
        # 5. 生成补充数据
        detection_acc, quality_loss, production_rate = self.generate_supplementary_data()
        
        print("\n🎉 数据预处理完成！")
        print("=" * 60)
        
        return {
            'table1_processed': df1_final,
            'table2_processed': df2_final,
            'process_flow': process_flow,
            'detection_accuracy': detection_acc,
            'quality_loss': quality_loss, 
            'production_rate': production_rate,
            'scalers': {
                'standard': self.scaler_standard,
                'minmax': self.scaler_minmax
            }
        }

# 使用示例
if __name__ == "__main__":
    # 创建预处理器实例
    preprocessor = DataPreprocessor()
    
    # 执行完整预处理流程
    processed_data = preprocessor.comprehensive_preprocessing()
    
    # 查看处理后的数据
    print("\n📊 处理后的数据概览:")
    print("表1形状:", processed_data['table1_processed'].shape)
    print("表2形状:", processed_data['table2_processed'].shape)
    print("补充数据集数量:", len([k for k in processed_data.keys() if 'accuracy' in k or 'loss' in k or 'rate' in k]))