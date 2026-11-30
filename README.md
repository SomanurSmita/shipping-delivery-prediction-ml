# Shipping Delivery Prediction Using Machine Learning

**Course:** CSE422 - Machine Learning 
**Institution:** BRAC University, Department of Computer Science and Engineering  

## Overview
This project predicts whether e-commerce shipments will arrive on time or be delayed using supervised and unsupervised machine learning techniques. By identifying high-risk shipments early, logistics teams can take proactive action to minimize delays and improve customer satisfaction.

## Dataset
- **Source:** Kaggle – E-Commerce Shipping Dataset (`shipping_data.csv`)
- **Size:** ~10,999 records across 12 features
- **Target Variable:** `Reached.on.Time_Y.N` (`1` = On Time, `0` = Not On Time)
- **Class Distribution:** ~60% Delayed (Class 0), ~40% On Time (Class 1)

## Methodology
1. **Exploratory Data Analysis (EDA):** Correlation heatmap, class distribution checks, and feature analysis revealed that `Discount_offered` (>60%), `Weight_in_gms` (>4,000g), and `Customer_care_calls` are the strongest indicators of delayed shipments.
2. **Preprocessing:** Label encoding for categorical features (`Warehouse_block`, `Mode_of_Shipment`, `Product_importance`, `Gender`) and feature scaling using `StandardScaler`.
3. **Train-Test Split:** 80% training (~8,799 samples) / 20% testing (~2,200 samples) using stratified splitting (`random_state=42`).
4. **Clustering:** K-Means clustering ($k=3$) identified natural product groupings based on cost and weight.

## Model Performance Comparison

| Model | Configuration | Test Accuracy | Estimated AUC |
| :--- | :--- | :---: | :---: |
| **Decision Tree** | `max_depth=5`, `random_state=42` | **67.95%** | ~0.68 |
| **Neural Network (MLP)** | Dense `16 → 8 → 1` (ReLU, Sigmoid), Adam, 20 epochs | **67.09%** | ~0.67 |
| **K-Nearest Neighbors** | `n_neighbors=5` | **64.77%** | ~0.65 |

## Key Takeaways
- **Decision Tree** achieved the highest accuracy (67.95%) and provided clear rule-based interpretability.
- `Discount_offered` and `Weight_in_gms` are the most influential predictors of delivery delays, whereas `Gender` and `Customer_rating` have minimal impact.
