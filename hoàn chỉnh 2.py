#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chương trình dự đoán và phân tích tiêu thụ năng lượng sử dụng Spark MLlib
Author: Energy Analytics Team
Date: 2025
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (col, concat_ws, to_timestamp, log, skewness, hour, dayofweek, 
                                  month, weekofyear, year, dayofmonth, lit, regexp_extract, when,
                                  avg, stddev, count, sum)
# Import min and max with aliases to avoid conflicts
from pyspark.sql.functions import min as spark_min, max as spark_max
from pyspark.sql.types import *
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import random

def create_spark_session():
    """Tạo Spark Session"""
    print("Khởi tạo Spark Session...")
    spark = SparkSession.builder \
        .appName("EnergyConsumptionPredictionAnalysis") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "false") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")
    print("Spark Session đã được tạo thành công!")
    return spark

def load_and_preprocess_data(spark, file_path):
    """Tải và tiền xử lý dữ liệu"""
    print("\nĐang tải và tiền xử lý dữ liệu...")
    
    # Đọc dữ liệu
    df = spark.read.csv(file_path, header=True, sep=";", inferSchema=False)
    print(f"Dữ liệu gốc có {df.count()} dòng và {len(df.columns)} cột")
    
    # Kiểm tra dữ liệu thiếu
    print("\nKiểm tra dữ liệu thiếu...")
    for c in df.columns:
        n_missing = df.filter((col(c).isNull()) | (col(c) == "") | (col(c) == "?")).count()
        if n_missing > 0:
            print(f"Cột {c}: {n_missing} giá trị thiếu")
    
    # Các cột cần làm sạch
    cols_to_clean = [
        "Global_active_power", "Global_reactive_power", "Voltage",
        "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"
    ]
    
    # Loại bỏ dữ liệu thiếu và không hợp lệ
    print("\nLàm sạch dữ liệu...")
    for c in cols_to_clean:
        df = df.filter((col(c).isNotNull()) & (col(c) != "?"))
    
    # Chuyển đổi kiểu dữ liệu
    for c in cols_to_clean:
        df = df.withColumn(c, col(c).cast("float"))
    
    # Tạo cột datetime với xử lý lỗi
    print("Tạo cột thời gian...")
    try:
        # Thử format tiêu chuẩn trước
        df = df.withColumn("datetime", to_timestamp(
            concat_ws(' ', df.Date, df.Time), "dd/MM/yyyy HH:mm:ss"))
        
        # Kiểm tra có null values không
        null_count = df.filter(col("datetime").isNull()).count()
        if null_count > 0:
            print(f"Có {null_count} dòng không parse được datetime, đang thử format khác...")
            # Thử format khác
            df = df.withColumn("datetime", to_timestamp(
                concat_ws(' ', df.Date, df.Time), "d/M/yyyy H:mm:ss"))
            
            null_count_2 = df.filter(col("datetime").isNull()).count()
            if null_count_2 > 0:
                print(f"Vẫn có {null_count_2} dòng lỗi, sẽ loại bỏ...")
                df = df.filter(col("datetime").isNotNull())
        
    except Exception as e:
        print(f"Lỗi parse datetime: {e}")
        print("Đang sử dụng phương pháp thay thế...")
        
        # Phương pháp thay thế: tạo datetime từ các components
        df = df.withColumn("day", regexp_extract(col("Date"), r"(\d+)/\d+/\d+", 1).cast("int")) \
               .withColumn("month", regexp_extract(col("Date"), r"\d+/(\d+)/\d+", 1).cast("int")) \
               .withColumn("year", regexp_extract(col("Date"), r"\d+/\d+/(\d+)", 1).cast("int")) \
               .withColumn("hour_time", regexp_extract(col("Time"), r"(\d+):\d+:\d+", 1).cast("int")) \
               .withColumn("minute", regexp_extract(col("Time"), r"\d+:(\d+):\d+", 1).cast("int")) \
               .withColumn("second", regexp_extract(col("Time"), r"\d+:\d+:(\d+)", 1).cast("int"))
        
        # Tạo datetime string chuẩn
        df = df.withColumn("datetime_str", 
                          concat_ws("-", 
                                   col("year"), 
                                   when(col("month") < 10, concat_ws("", lit("0"), col("month")))
                                   .otherwise(col("month")),
                                   when(col("day") < 10, concat_ws("", lit("0"), col("day")))
                                   .otherwise(col("day"))) + " " +
                          concat_ws(":", 
                                   when(col("hour_time") < 10, concat_ws("", lit("0"), col("hour_time")))
                                   .otherwise(col("hour_time")),
                                   when(col("minute") < 10, concat_ws("", lit("0"), col("minute")))
                                   .otherwise(col("minute")),
                                   when(col("second") < 10, concat_ws("", lit("0"), col("second")))
                                   .otherwise(col("second"))))
        
        df = df.withColumn("datetime", to_timestamp(col("datetime_str"), "yyyy-MM-dd HH:mm:ss"))
        
        # Dọn dẹp các cột tạm
        df = df.drop("day", "month", "year", "hour_time", "minute", "second", "datetime_str")
    
    # Tạo các feature thời gian
    df = df.withColumn("year", year(col("datetime"))) \
           .withColumn("month", month(col("datetime"))) \
           .withColumn("day", dayofmonth(col("datetime"))) \
           .withColumn("hour", hour(col("datetime"))) \
           .withColumn("dayofweek", dayofweek(col("datetime"))) \
           .withColumn("weekofyear", weekofyear(col("datetime")))
    
    print(f"Dữ liệu sau xử lý: {df.count()} dòng")
    return df

def handle_outliers(df, target_col="Global_active_power"):
    """Xử lý outliers"""
    print(f"\nXử lý outliers cho cột {target_col}...")
    
    # Tính toán quartiles và IQR
    Q1, Q3 = df.approxQuantile(target_col, [0.25, 0.75], 0.01)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    
    # Đếm outliers
    outlier_count = df.filter((df[target_col] < lower) | (df[target_col] > upper)).count()
    print(f"Số lượng outliers: {outlier_count}")
    
    # Loại bỏ outliers
    df_clean = df.filter((df[target_col] >= lower) & (df[target_col] <= upper))
    print(f"Dữ liệu sau khi loại outliers: {df_clean.count()} dòng")
    
    return df_clean

def analyze_and_visualize_data(df_no_outlier):
    """Phân tích và trực quan hóa dữ liệu tiêu thụ năng lượng"""
    print("\n" + "="*60)
    print("PHẦN 3: PHÂN TÍCH VÀ TRỰC QUAN HÓA DỮ LIỆU TIÊU THỤ NĂNG LƯỢNG")
    print("="*60)
    
    # Cài đặt style cho biểu đồ
    plt.style.use('default')  # Changed from seaborn-v0_8 to default
    sns.set_palette("husl")
    
    # Sử dụng dữ liệu đã có các cột thời gian từ tiền xử lý
    df_analysis = df_no_outlier
    
    # 3.3.2 Phân tích mức tiêu thụ theo từng giờ
    print("\nPhân tích tiêu thụ theo giờ...")
    hourly_consumption = df_analysis.groupBy("hour") \
        .agg(avg("Global_active_power").alias("avg_power"),
             stddev("Global_active_power").alias("std_power"),
             spark_min("Global_active_power").alias("min_power"),
             spark_max("Global_active_power").alias("max_power"),
             count("Global_active_power").alias("count_records")) \
        .orderBy("hour")

    print("=== TIÊU THỤ ĐIỆN THEO GIỜ TRONG NGÀY ===")
    hourly_consumption.show(24)

    # Chuyển sang Pandas để vẽ biểu đồ
    hourly_pd = hourly_consumption.toPandas()

    # Vẽ biểu đồ phân tích theo giờ
    plt.figure(figsize=(15, 10))

    # Biểu đồ 1: Đường xu hướng tiêu thụ trung bình
    plt.subplot(2, 2, 1)
    plt.plot(hourly_pd['hour'], hourly_pd['avg_power'], marker='o', linewidth=2, markersize=6)
    plt.fill_between(hourly_pd['hour'], 
                     hourly_pd['avg_power'] - hourly_pd['std_power'],
                     hourly_pd['avg_power'] + hourly_pd['std_power'], 
                     alpha=0.3)
    plt.title('Mức tiêu thụ điện trung bình theo giờ trong ngày', fontsize=14, fontweight='bold')
    plt.xlabel('Giờ trong ngày')
    plt.ylabel('Công suất (kW)')
    plt.grid(True, alpha=0.3)
    plt.xticks(range(0, 24))

    # Biểu đồ 2: So sánh min-max theo giờ - ĐÃ SỬA LỖI
    plt.subplot(2, 2, 2)
    x = hourly_pd['hour']
    width = 0.35
    
    # Sử dụng biểu đồ đường thay vì cột để tránh tỷ lệ không cân xứng
    plt.plot(x, hourly_pd['min_power'], marker='v', label='Minimum', linewidth=2, markersize=6, color='blue')
    plt.plot(x, hourly_pd['max_power'], marker='^', label='Maximum', linewidth=2, markersize=6, color='red')
    plt.fill_between(x, hourly_pd['min_power'], hourly_pd['max_power'], alpha=0.2, color='gray')
    
    plt.title('Mức tiêu thụ Min-Max theo giờ', fontsize=14, fontweight='bold')
    plt.xlabel('Giờ trong ngày')
    plt.ylabel('Công suất (kW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(range(0, 24))

    # 3.3.3 Phân tích theo ngày trong tuần
    daily_consumption = df_analysis.groupBy("dayofweek") \
        .agg(avg("Global_active_power").alias("avg_power"),
             stddev("Global_active_power").alias("std_power"),
             count("Global_active_power").alias("count_records")) \
        .orderBy("dayofweek")

    daily_pd = daily_consumption.toPandas()
    days_name = ['Chủ nhật', 'Thứ 2', 'Thứ 3', 'Thứ 4', 'Thứ 5', 'Thứ 6', 'Thứ 7']
    daily_pd['day_name'] = days_name

    # Biểu đồ 3: Tiêu thụ theo ngày trong tuần
    plt.subplot(2, 2, 3)
    bars = plt.bar(daily_pd['day_name'], daily_pd['avg_power'], 
                   color=['red' if day in ['Chủ nhật', 'Thứ 7'] else 'steelblue' for day in daily_pd['day_name']],
                   alpha=0.8)
    plt.title('Mức tiêu thụ điện trung bình theo ngày trong tuần', fontsize=14, fontweight='bold')
    plt.xlabel('Ngày trong tuần')
    plt.ylabel('Công suất trung bình (kW)')
    plt.xticks(rotation=45)

    # Hiển thị giá trị trên đầu cột
    for bar, value in zip(bars, daily_pd['avg_power']):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

    # 3.3.4 Phân tích theo tháng
    monthly_consumption = df_analysis.groupBy("month") \
        .agg(avg("Global_active_power").alias("avg_power"),
             sum("Global_active_power").alias("total_power"),
             stddev("Global_active_power").alias("std_power")) \
        .orderBy("month")

    monthly_pd = monthly_consumption.toPandas()
    months_name = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    monthly_pd['month_name'] = [months_name[i-1] for i in monthly_pd['month']]

    # Biểu đồ 4: Xu hướng theo tháng
    plt.subplot(2, 2, 4)
    plt.plot(monthly_pd['month_name'], monthly_pd['avg_power'], 
             marker='s', linewidth=3, markersize=8, color='green')
    plt.title('Xu hướng tiêu thụ điện theo tháng', fontsize=14, fontweight='bold')
    plt.xlabel('Tháng')
    plt.ylabel('Công suất trung bình (kW)')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('energy_consumption_hourly_analysis.png', dpi=300, bbox_inches='tight')
    try:
        plt.show()
    except Exception as e:
        print(f"Không thể hiển thị biểu đồ: {e}. Biểu đồ đã được lưu thành file.")

    # 3.4 PHÂN TÍCH PHÂN PHỐI VÀ THỐNG KÊ
    print("\n=== THỐNG KÊ MÔ TẢ CHI TIẾT ===")

    # Thống kê tổng quan toàn bộ dữ liệu
    stats_summary = df_analysis.select("Global_active_power") \
        .summary("count", "mean", "stddev", "min", "25%", "50%", "75%", "max")
    stats_summary.show()

    # 3.4.1 Vẽ biểu đồ phân phối
    plt.figure(figsize=(15, 5))

    # Histogram - phân phối tần suất
    plt.subplot(1, 3, 1)
    power_data = df_analysis.select("Global_active_power").rdd.flatMap(lambda x: x).collect()
    # Sample data to avoid memory issues
    sample_size = min(10000, len(power_data))
    power_sample = random.sample(power_data, sample_size)
    plt.hist(power_sample, bins=50, density=True, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('Phân phối mức tiêu thụ điện', fontsize=14, fontweight='bold')
    plt.xlabel('Công suất (kW)')
    plt.ylabel('Mật độ')
    plt.grid(True, alpha=0.3)

    # Box plot - phát hiện outlier
    plt.subplot(1, 3, 2)
    plt.boxplot(power_sample, patch_artist=True, 
                boxprops=dict(facecolor='lightgreen', alpha=0.7),
                medianprops=dict(color='red', linewidth=2))
    plt.title('Box Plot - Phân phối tiêu thụ điện', fontsize=14, fontweight='bold')
    plt.ylabel('Công suất (kW)')
    plt.grid(True, alpha=0.3)

    # Violin plot cho giờ cao điểm
    plt.subplot(1, 3, 3)
    peak_hours_data = df_analysis.filter(col("hour").isin([7, 8, 19, 20, 21])) \
                               .select("hour", "Global_active_power") \
                               .sample(0.1)
    peak_hours_pd = peak_hours_data.toPandas()
    if not peak_hours_pd.empty:
        sns.violinplot(data=peak_hours_pd, x='hour', y='Global_active_power')
        plt.title('Phân phối tiêu thụ trong giờ cao điểm', fontsize=14, fontweight='bold')
        plt.xlabel('Giờ')
        plt.ylabel('Công suất (kW)')

    plt.tight_layout()
    plt.savefig('energy_distribution_analysis.png', dpi=300, bbox_inches='tight')
    try:
        plt.show()
    except Exception as e:
        print(f"Không thể hiển thị biểu đồ: {e}. Biểu đồ đã được lưu thành file.")

    # 3.5 PHÂN TÍCH CÁC THIẾT BỊ CON (SUB-METERING)
    print("\n=== PHÂN TÍCH CÁC THIẾT BỊ TIÊU THỤ PHỤ ===")
    
    submeter_contrib = df_analysis.agg(
        avg("Sub_metering_1").alias("avg_sub1"),
        avg("Sub_metering_2").alias("avg_sub2"), 
        avg("Sub_metering_3").alias("avg_sub3"),
        avg("Global_active_power").alias("avg_total")
    ).collect()[0]

    print(f"Sub-metering 1 (Bếp): {submeter_contrib['avg_sub1']:.3f} kW ({min(100, submeter_contrib['avg_sub1']/submeter_contrib['avg_total']*100):.1f}%)")
    print(f"Sub-metering 2 (Giặt ủi): {submeter_contrib['avg_sub2']:.3f} kW ({min(100, submeter_contrib['avg_sub2']/submeter_contrib['avg_total']*100):.1f}%)")
    print(f"Sub-metering 3 (Điều hòa/Nước nóng): {submeter_contrib['avg_sub3']:.3f} kW ({min(100, submeter_contrib['avg_sub3']/submeter_contrib['avg_total']*100):.1f}%)")

    # Vẽ biểu đồ phân tích thiết bị
    plt.figure(figsize=(15, 5))

    # Biểu đồ tròn - tỷ lệ đóng góp (sửa lỗi giá trị âm)
    plt.subplot(1, 3, 1)
    
    # Tính toán tỷ lệ an toàn
    sub1 = submeter_contrib['avg_sub1']
    sub2 = submeter_contrib['avg_sub2'] 
    sub3 = submeter_contrib['avg_sub3']
    total = submeter_contrib['avg_total']
    
    # Nếu tổng sub-meters > total, chuẩn hóa lại
    sub_total = sub1 + sub2 + sub3
    if sub_total > total:
        # Chuẩn hóa theo tỷ lệ
        factor = total / sub_total * 0.9  # Giữ lại 10% cho "Khác"
        sub1 = sub1 * factor
        sub2 = sub2 * factor  
        sub3 = sub3 * factor
        other = total - sub1 - sub2 - sub3
    else:
        other = total - sub_total
    
    # Đảm bảo không có giá trị âm
    other = max(0, other)
    
    labels = ['Bếp', 'Giặt ủi', 'Điều hòa/Nước nóng', 'Khác']
    sizes = [sub1, sub2, sub3, other]
    colors = ['gold', 'lightcoral', 'lightskyblue', 'lightgray']
    explode = (0.05, 0.05, 0.05, 0)

    # Chỉ hiển thị các phần có giá trị > 0
    valid_indices = [i for i, size in enumerate(sizes) if size > 0]
    valid_labels = [labels[i] for i in valid_indices]
    valid_sizes = [sizes[i] for i in valid_indices]
    valid_colors = [colors[i] for i in valid_indices]
    valid_explode = [explode[i] for i in valid_indices]

    plt.pie(valid_sizes, explode=valid_explode, labels=valid_labels, colors=valid_colors, 
            autopct='%1.1f%%', shadow=True, startangle=90)
    plt.title('Tỷ lệ đóng góp tiêu thụ điện theo thiết bị', fontsize=14, fontweight='bold')

    # 3.5.2 Xu hướng từng thiết bị theo giờ
    submeter_hourly = df_analysis.groupBy("hour") \
        .agg(avg("Sub_metering_1").alias("avg_sub1"),
             avg("Sub_metering_2").alias("avg_sub2"),
             avg("Sub_metering_3").alias("avg_sub3")) \
        .orderBy("hour")

    submeter_hourly_pd = submeter_hourly.toPandas()

    plt.subplot(1, 3, 2)
    plt.plot(submeter_hourly_pd['hour'], submeter_hourly_pd['avg_sub1'], 
             marker='o', label='Bếp', linewidth=2)
    plt.plot(submeter_hourly_pd['hour'], submeter_hourly_pd['avg_sub2'], 
             marker='s', label='Giặt ủi', linewidth=2)
    plt.plot(submeter_hourly_pd['hour'], submeter_hourly_pd['avg_sub3'], 
             marker='^', label='Điều hòa/Nước nóng', linewidth=2)
    plt.title('Xu hướng tiêu thụ theo giờ - Từng thiết bị', fontsize=14, fontweight='bold')
    plt.xlabel('Giờ trong ngày')
    plt.ylabel('Công suất (kW)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(range(0, 24))

    # 3.5.3 Heatmap tiêu thụ theo giờ và ngày
    plt.subplot(1, 3, 3)
    heatmap_data = df_analysis.groupBy("hour", "dayofweek") \
        .agg(avg("Global_active_power").alias("avg_power")) \
        .toPandas()

    if not heatmap_data.empty:
        heatmap_pivot = heatmap_data.pivot(index='hour', columns='dayofweek', values='avg_power')
        heatmap_pivot.columns = ['CN', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7']
        
        sns.heatmap(heatmap_pivot, annot=True, fmt='.3f', cmap='YlOrRd', 
                    cbar_kws={'label': 'Công suất (kW)'})
        plt.title('Heatmap tiêu thụ điện theo giờ và ngày', fontsize=14, fontweight='bold')
        plt.xlabel('Ngày trong tuần')
        plt.ylabel('Giờ trong ngày')

    plt.tight_layout()
    plt.savefig('energy_device_analysis.png', dpi=300, bbox_inches='tight')
    try:
        plt.show()
    except Exception as e:
        print(f"Không thể hiển thị biểu đồ: {e}. Biểu đồ đã được lưu thành file.")

    # Trả về dữ liệu cần thiết cho báo cáo
    return {
        'hourly_pd': hourly_pd,
        'daily_pd': daily_pd,
        'monthly_pd': monthly_pd,
        'submeter_contrib': submeter_contrib,
        'hourly_consumption': hourly_consumption,
        'daily_consumption': daily_consumption,
        'monthly_consumption': monthly_consumption
    }

def create_features(df):
    """Tạo feature vector"""
    print("\nTạo feature vector...")
    
    # Định nghĩa các features
    feature_cols = [
        "Global_reactive_power", "Voltage", "Global_intensity",
        "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
        "hour", "dayofweek", "month"
    ]
    
    # Tạo vector assembler
    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="features_raw"
    )
    
    # Chuẩn hóa features
    scaler = StandardScaler(
        inputCol="features_raw",
        outputCol="features",
        withStd=True,
        withMean=True
    )
    
    # Tạo pipeline cho feature engineering
    feature_pipeline = Pipeline(stages=[assembler, scaler])
    feature_model = feature_pipeline.fit(df)
    df_features = feature_model.transform(df)
    
    print("Feature vector đã được tạo và chuẩn hóa!")
    return df_features.select("features", "Global_active_power", "datetime", "hour", "dayofweek", "month")

def train_models(train_data):
    """Huấn luyện nhiều mô hình ML"""
    print("\nHuấn luyện các mô hình Machine Learning...")
    
    models = {}
    
    # 1. Linear Regression
    print("Huấn luyện Linear Regression...")
    lr = LinearRegression(
        featuresCol="features",
        labelCol="Global_active_power",
        regParam=0.01
    )
    models['Linear Regression'] = lr.fit(train_data)
    
    # 2. Random Forest
    print("Huấn luyện Random Forest...")
    rf = RandomForestRegressor(
        featuresCol="features",
        labelCol="Global_active_power",
        numTrees=50,
        maxDepth=10,
        seed=42
    )
    models['Random Forest'] = rf.fit(train_data)
    
    # 3. Gradient Boosted Trees
    print("Huấn luyện Gradient Boosted Trees...")
    gbt = GBTRegressor(
        featuresCol="features",
        labelCol="Global_active_power",
        maxIter=50,
        maxDepth=8,
        seed=42
    )
    models['GBT'] = gbt.fit(train_data)
    
    print("Tất cả mô hình đã được huấn luyện!")
    return models

def evaluate_models(models, test_data):
    """Đánh giá các mô hình"""
    print("\nĐánh giá hiệu suất các mô hình...")
    
    evaluator_rmse = RegressionEvaluator(
        labelCol="Global_active_power",
        predictionCol="prediction",
        metricName="rmse"
    )
    
    evaluator_r2 = RegressionEvaluator(
        labelCol="Global_active_power",
        predictionCol="prediction",
        metricName="r2"
    )
    
    results = {}
    
    for name, model in models.items():
        predictions = model.transform(test_data)
        rmse = evaluator_rmse.evaluate(predictions)
        r2 = evaluator_r2.evaluate(predictions)
        
        results[name] = {
            'RMSE': rmse,
            'R²': r2,
            'predictions': predictions
        }
        
        print(f"   {name}:")
        print(f"   RMSE: {rmse:.4f}")
        print(f"   R²: {r2:.4f}")
    
    # Tìm mô hình tốt nhất
    best_model_name = min(results.keys(), key=lambda x: results[x]['RMSE'])
    print(f"\nMô hình tốt nhất: {best_model_name}")
    
    return results, best_model_name

def make_future_predictions(best_model, sample_data, spark):
    """Tạo dự đoán cho tương lai"""
    print("\nTạo dự đoán cho tương lai...")
    
    # Lấy mẫu dữ liệu gần đây để dự đoán
    future_data = sample_data.limit(24)  # 24 giờ tới
    
    predictions = best_model.transform(future_data)
    
    # Hiển thị kết quả dự đoán
    print("\nDự đoán tiêu thụ năng lượng cho 24 giờ tới:")
    print("=" * 70)
    
    # Chuyển đổi sang Pandas để hiển thị đẹp hơn
    pred_pandas = predictions.select("hour", "dayofweek", "Global_active_power", "prediction").toPandas()
    
    for i, row in pred_pandas.iterrows():
        actual = row['Global_active_power']
        predicted = row['prediction']
        hour = int(row['hour'])
        day = int(row['dayofweek'])
        
        day_names = ['', 'Chủ nhật', 'Thứ 2', 'Thứ 3', 'Thứ 4', 'Thứ 5', 'Thứ 6', 'Thứ 7']
        
        print(f"Giờ {hour:02d}:00 ({day_names[day]})")
        print(f"    Thực tế: {actual:.3f} kW")
        print(f"    Dự đoán: {predicted:.3f} kW")
        print(f"    Chênh lệch: {abs(actual-predicted):.3f} kW")
        print("-" * 50)
    
    return predictions

def visualize_predictions(results, best_model_name):
    """Trực quan hóa kết quả dự đoán"""
    print("\nTrực quan hóa kết quả dự đoán...")
    
    best_predictions = results[best_model_name]['predictions']
    pred_sample = best_predictions.select("Global_active_power", "prediction").sample(0.01).toPandas()
    
    if not pred_sample.empty:
        plt.figure(figsize=(12, 8))
        
        # Biểu đồ so sánh thực tế vs dự đoán
        plt.subplot(2, 2, 1)
        plt.scatter(pred_sample['Global_active_power'], pred_sample['prediction'], alpha=0.5)
        plt.plot([pred_sample['Global_active_power'].min(), pred_sample['Global_active_power'].max()], 
                 [pred_sample['Global_active_power'].min(), pred_sample['Global_active_power'].max()], 
                 'r--', lw=2)
        plt.xlabel('Thực tế (kW)')
        plt.ylabel('Dự đoán (kW)')
        plt.title(f'So sánh Thực tế vs Dự đoán - {best_model_name}')
        plt.grid(True, alpha=0.3)
        
        # Biểu đồ sai số
        plt.subplot(2, 2, 2)
        errors = pred_sample['prediction'] - pred_sample['Global_active_power']
        plt.hist(errors, bins=30, alpha=0.7, color='orange')
        plt.xlabel('Sai số (kW)')
        plt.ylabel('Tần suất')
        plt.title('Phân phối sai số dự đoán')
        plt.grid(True, alpha=0.3)
        
        # So sánh hiệu suất các mô hình 
        plt.subplot(2, 2, 3)
        model_names = list(results.keys())
        rmse_values = [results[name]['RMSE'] for name in model_names]
        
        # Định nghĩa bảng màu thống nhất cho tất cả biểu đồ
        model_colors = {
            'Linear Regression': 'blue',
            'Random Forest': 'green', 
            'GBT': 'orange'
        }
        colors_rmse = [model_colors.get(name, 'gray') for name in model_names]
        
        bars = plt.bar(model_names, rmse_values, alpha=0.8, color=colors_rmse)
        plt.xlabel('Mô hình')
        plt.ylabel('RMSE')
        plt.title('So sánh RMSE các mô hình')
        plt.xticks(rotation=45)
        
        # Hiển thị giá trị RMSE trên đầu cột 
        max_rmse = max(rmse_values)
        for bar, value in zip(bars, rmse_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max_rmse*0.02,
                     f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
        
        # Điều chỉnh giới hạn y để tránh tràn viền
        plt.ylim(0, max_rmse * 1.15)
        
        # R² Score
        plt.subplot(2, 2, 4)
        r2_values = [results[name]['R²'] for name in model_names]
        
        # Sử dụng cùng bảng màu như biểu đồ RMSE
        colors_r2 = [model_colors.get(name, 'gray') for name in model_names]
        bars = plt.bar(model_names, r2_values, color=colors_r2, alpha=0.8)
        plt.xlabel('Mô hình')
        plt.ylabel('R² Score')
        plt.title('So sánh R² Score các mô hình')
        plt.xticks(rotation=45)
        
        # Điều chỉnh giới hạn y để có không gian hiển thị text và tránh tràn viền
        plt.ylim(0, 1.4)  
        
        # Hiển thị giá trị R² trên đầu cột
        for bar, value in zip(bars, r2_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('model_performance_comparison.png', dpi=300, bbox_inches='tight')
        try:
            plt.show()
        except Exception as e:
            print(f"Không thể hiển thị biểu đồ: {e}. Biểu đồ đã được lưu thành file.")

def generate_insights(predictions_df, analysis_results):
    """Tạo insights từ dự đoán và phân tích"""
    print("\n" + "="*80)
    print("BÁO CÁO TỔNG KẾT PHÂN TÍCH VÀ DỰ ĐOÁN TIÊU THỤ NĂNG LƯỢNG")
    print("="*80)
    
    # Lấy dữ liệu từ phân tích
    hourly_pd = analysis_results['hourly_pd']
    daily_pd = analysis_results['daily_pd']
    monthly_pd = analysis_results['monthly_pd']
    submeter_contrib = analysis_results['submeter_contrib']
    
    # Tìm giờ cao điểm và thấp điểm
    peak_hour = hourly_pd.loc[hourly_pd['avg_power'].idxmax()]
    low_hour = hourly_pd.loc[hourly_pd['avg_power'].idxmin()]

    print(f"\n🕐 GIỜ CAO ĐIỂM: {int(peak_hour['hour'])}:00 - Tiêu thụ: {peak_hour['avg_power']:.3f} kW")
    print(f"🕐 GIỜ THẤP ĐIỂM: {int(low_hour['hour'])}:00 - Tiêu thụ: {low_hour['avg_power']:.3f} kW")
    print(f"📊 CHÊNH LỆCH: {peak_hour['avg_power'] - low_hour['avg_power']:.3f} kW ({(peak_hour['avg_power'] - low_hour['avg_power'])/low_hour['avg_power']*100:.1f}%)")

    # Ngày tiêu thụ cao nhất/thấp nhất
    peak_day = daily_pd.loc[daily_pd['avg_power'].idxmax()]
    low_day = daily_pd.loc[daily_pd['avg_power'].idxmin()]

    print(f"\n📅 NGÀY TIÊU THỤ CAO NHẤT: {peak_day['day_name']} - {peak_day['avg_power']:.3f} kW")
    print(f"📅 NGÀY TIÊU THỤ THẤP NHẤT: {low_day['day_name']} - {low_day['avg_power']:.3f} kW")

    # Tháng tiêu thụ cao nhất/thấp nhất
    peak_month = monthly_pd.loc[monthly_pd['avg_power'].idxmax()]
    low_month = monthly_pd.loc[monthly_pd['avg_power'].idxmin()]

    print(f"\n🗓️ THÁNG TIÊU THỤ CAO NHẤT: {peak_month['month_name']} - {peak_month['avg_power']:.3f} kW")
    print(f"🗓️ THÁNG TIÊU THỤ THẤP NHẤT: {low_month['month_name']} - {low_month['avg_power']:.3f} kW")

    print(f"\n🏠 THIẾT BỊ TIÊU THỤ NHIỀU NHẤT:")
    devices = [
        ("Bếp", submeter_contrib['avg_sub1']),
        ("Điều hòa/Nước nóng", submeter_contrib['avg_sub3']),
        ("Giặt ủi", submeter_contrib['avg_sub2'])
    ]
    devices.sort(key=lambda x: x[1], reverse=True)
    
    for i, (device, consumption) in enumerate(devices, 1):
        percentage = consumption/submeter_contrib['avg_total']*100
        print(f"   {i}. {device}: {consumption:.3f} kW ({percentage:.1f}%)")

    # Phân tích từ dự đoán
    df_pandas = predictions_df.select("hour", "prediction").toPandas()
    
    if not df_pandas.empty:
        peak_pred_hour = df_pandas.loc[df_pandas['prediction'].idxmax(), 'hour']
        low_pred_hour = df_pandas.loc[df_pandas['prediction'].idxmin(), 'hour']
        avg_pred_consumption = df_pandas['prediction'].mean()
        
        print(f"\n🔮 DỰ ĐOÁN 24 GIỜ TỚI:")
        print(f"   Giờ cao điểm dự đoán: {peak_pred_hour:02d}:00")
        print(f"   Giờ thấp điểm dự đoán: {low_pred_hour:02d}:00")
        print(f"   Mức tiêu thụ trung bình dự đoán: {avg_pred_consumption:.3f} kW")

    print(f"\n💡 ĐỀ XUẤT TIẾT KIỆM NĂNG LƯỢNG:")
    print("1. 🏠 Sử dụng thiết bị điện vào giờ thấp điểm (giảm 15-20% chi phí)")
    print("2. ❄️ Điều chỉnh nhiệt độ điều hòa +2°C vào giờ cao điểm")
    print("3. 💡 Thay thế đèn truyền thống bằng đèn LED")
    print("4. 🔌 Tắt các thiết bị standby vào ban đêm")
    print("5. ☀️ Cân nhắc lắp đặt hệ thống năng lượng mặt trời")
    print("6. 🏠 Sử dụng thiết bị có nhãn năng lượng cao")
    print("7. 📱 Lắp đặt hệ thống quản lý năng lượng thông minh")

    print(f"\n📈 TIỀM NĂNG TIẾT KIỆM:")
    potential_savings = peak_hour['avg_power'] * 0.15  # Giả định tiết kiệm 15%
    print(f"   Tiết kiệm ước tính: {potential_savings:.3f} kW/giờ cao điểm")
    print(f"   Tương đương: {potential_savings * 24 * 30:.0f} kWh/tháng")

def save_analysis_results(analysis_results, spark):
    """Lưu kết quả phân tích vào HDFS"""
    print(f"\n💾 ĐANG LƯU KẾT QUẢ PHÂN TÍCH...")
    
    try:
        # Lưu các kết quả phân tích
        hourly_consumption = analysis_results['hourly_consumption']
        daily_consumption = analysis_results['daily_consumption']
        monthly_consumption = analysis_results['monthly_consumption']
        
        hourly_consumption.coalesce(1).write.mode("overwrite").csv("hdfs:///energy_analysis/hourly_consumption", header=True)
        daily_consumption.coalesce(1).write.mode("overwrite").csv("hdfs:///energy_analysis/daily_consumption", header=True)
        monthly_consumption.coalesce(1).write.mode("overwrite").csv("hdfs:///energy_analysis/monthly_consumption", header=True)
        
        print("✅ Đã lưu kết quả phân tích vào HDFS thành công!")
        
    except Exception as e:
        print(f"⚠️ Lỗi khi lưu vào HDFS: {e}")
        print("💡 Tip: Kiểm tra cấu hình Hadoop và quyền ghi")

def main():
    """Hàm chính"""
    print("🚀 CHƯƠNG TRÌNH DỰ ĐOÁN VÀ PHÂN TÍCH TIÊU THỤ NĂNG LƯỢNG")
    print("="*60)
    
    # Cấu hình matplotlib cho môi trường không có GUI
    import matplotlib
    matplotlib.use('Agg')  # Sử dụng backend không cần GUI
    
    # Khởi tạo Spark
    spark = create_spark_session()
    
    try:
        # Đường dẫn file dữ liệu (thay đổi theo môi trường của bạn)
        file_path = "hdfs:///energy_data/household_power_consumption.txt"
        # Để test local, có thể dùng: file_path = "household_power_consumption.txt"
        
        # PHẦN 1: Tải và tiền xử lý dữ liệu
        print("\n" + "="*50)
        print("PHẦN 1: TIỀN XỬ LÝ DỮ LIỆU")
        print("="*50)
        df = load_and_preprocess_data(spark, file_path)
        
        # PHẦN 2: Xử lý outliers
        print("\n" + "="*50)
        print("PHẦN 2: XỬ LÝ OUTLIERS")
        print("="*50)
        df_clean = handle_outliers(df)
        
        # PHẦN 3: Phân tích và trực quan hóa dữ liệu
        analysis_results = analyze_and_visualize_data(df_clean)
        
        # PHẦN 4: Tạo features cho machine learning
        print("\n" + "="*50)
        print("PHẦN 4: CHUẨN BỊ DỮ LIỆU CHO MACHINE LEARNING")
        print("="*50)
        df_features = create_features(df_clean)
        
        # PHẦN 5: Chia dữ liệu train/test
        print("\n📊 Chia dữ liệu train/test (80/20)...")
        train_data, test_data = df_features.randomSplit([0.8, 0.2], seed=42)
        print(f"📈 Train: {train_data.count()} dòng, Test: {test_data.count()} dòng")
        
        # PHẦN 6: Huấn luyện mô hình
        print("\n" + "="*50)
        print("PHẦN 5: HUẤN LUYỆN CÁC MÔ HÌNH MACHINE LEARNING")
        print("="*50)
        models = train_models(train_data)
        
        # PHẦN 7: Đánh giá mô hình
        print("\n" + "="*50)
        print("PHẦN 6: ĐÁNH GIÁ HIỆU SUẤT MÔ HÌNH")
        print("="*50)
        results, best_model_name = evaluate_models(models, test_data)
        best_model = models[best_model_name]
        
        # PHẦN 8: Trực quan hóa kết quả mô hình
        visualize_predictions(results, best_model_name)
        
        # PHẦN 9: Dự đoán tương lai
        print("\n" + "="*50)
        print("PHẦN 7: DỰ ĐOÁN TIÊU THỤ NĂNG LƯỢNG")
        print("="*50)
        predictions = make_future_predictions(best_model, test_data, spark)
        
        # PHẦN 10: Tạo insights và báo cáo tổng kết
        generate_insights(predictions, analysis_results)
        
        # PHẦN 11: Lưu kết quả
        save_analysis_results(analysis_results, spark)
        
        print("\n" + "="*60)
        print("🎉 HOÀN THÀNH! Chương trình đã chạy thành công!")
        print("📊 Các file biểu đồ đã được lưu:")
        print("   • energy_consumption_hourly_analysis.png")
        print("   • energy_distribution_analysis.png") 
        print("   • energy_device_analysis.png")
        print("   • model_performance_comparison.png")
        print("="*60)
        
    except Exception as e:
        print(f"❌ Lỗi: {str(e)}")
        print("💡 Kiểm tra lại:")
        print("   • Đường dẫn file dữ liệu")
        print("   • Cấu hình Hadoop/Spark")
        print("   • Kết nối HDFS")
        import traceback
        traceback.print_exc()
    
    finally:
        # Dọn dẹp
        spark.stop()
        print("🔌 Spark Session đã được đóng.")

if __name__ == "__main__":
    main()