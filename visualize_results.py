#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
California Housing Pipeline Results Visualization

This script visualizes the results of the California Housing MLOps pipeline,
including feature importance, model performance, and data distributions.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow

# Configure plot style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('viridis')


def check_files_exist():
    """Check if required files exist."""
    required_files = [
        'feature_importance.csv',
        'data_cleansing_summary.csv',
        'feature_engineering_summary.csv',
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print("Error: The following required files are missing:")
        for file in missing_files:
            print(f"- {file}")
        print("\nPlease run the pipeline first to generate these files.")
        print("Run './run_pipeline.sh' to execute the pipeline.")
        sys.exit(1)


def visualize_feature_importance():
    """Visualize feature importance from the trained model."""
    print("Visualizing feature importance...")
    
    # Load feature importance data
    try:
        fi_df = pd.read_csv('feature_importance.csv')
        fi_df = fi_df.sort_values('Importance', ascending=True)
    except Exception as e:
        print(f"Error loading feature importance data: {e}")
        return
    
    # Create bar plot
    plt.figure(figsize=(10, 8))
    bars = plt.barh(fi_df['Feature'], fi_df['Importance'], color=sns.color_palette('viridis', len(fi_df)))
    plt.xlabel('Importance')
    plt.title('Feature Importance')
    plt.tight_layout()
    
    # Add values to bars
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.01, bar.get_y() + bar.get_height()/2, f'{width:.4f}', 
                 ha='left', va='center', fontweight='bold')
    
    # Save and show plot
    plt.savefig('feature_importance_visualization.png', dpi=300, bbox_inches='tight')
    print("Feature importance visualization saved to 'feature_importance_visualization.png'")
    plt.show()


def visualize_model_performance():
    """Visualize model performance metrics from MLflow."""
    print("\nVisualizing model performance...")
    
    # Get experiment ID
    experiment_name = 'California-Housing-MLOps-Pipeline'
    try:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            print(f"Error: Experiment '{experiment_name}' not found.")
            return
        
        experiment_id = experiment.experiment_id
    except Exception as e:
        print(f"Error accessing MLflow experiment: {e}")
        print("Make sure MLflow server is running and the experiment exists.")
        return
    
    # Get runs and metrics
    try:
        runs = mlflow.search_runs(experiment_ids=[experiment_id])
        if runs.empty:
            print(f"No runs found for experiment '{experiment_name}'")
            return
    except Exception as e:
        print(f"Error retrieving MLflow runs: {e}")
        return
    
    # Extract metrics
    metrics = ['MAE', 'RMSE', 'R2']
    metric_values = {}
    for metric in metrics:
        if f'metrics.{metric}' in runs.columns:
            metric_values[metric] = runs[f'metrics.{metric}'].values[0]
    
    if not metric_values:
        print("No metrics found in MLflow runs")
        return
    
    # Create metrics visualization
    plt.figure(figsize=(10, 6))
    
    # Bar chart for MAE and RMSE
    error_metrics = {k: v for k, v in metric_values.items() if k in ['MAE', 'RMSE']}
    if error_metrics:
        plt.subplot(1, 2, 1)
        bars = plt.bar(error_metrics.keys(), error_metrics.values(), color=['#3498db', '#e74c3c'])
        plt.title('Error Metrics (lower is better)')
        plt.ylabel('Value')
        
        # Add values to bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Bar chart for R2
    if 'R2' in metric_values:
        plt.subplot(1, 2, 2)
        r2 = metric_values['R2']
        bar = plt.bar(['R²'], [r2], color='#2ecc71')
        plt.title('R² Score (higher is better)')
        plt.ylabel('Value')
        plt.ylim(0, 1.0)
        
        # Add value to bar
        plt.text(bar[0].get_x() + bar[0].get_width()/2., r2 + 0.01,
                f'{r2:.4f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('model_performance_visualization.png', dpi=300, bbox_inches='tight')
    print("Model performance visualization saved to 'model_performance_visualization.png'")
    plt.show()


def visualize_feature_engineering():
    """Visualize the impact of feature engineering."""
    print("\nVisualizing feature engineering impact...")
    
    # Load feature engineering summary
    try:
        fe_df = pd.read_csv('feature_engineering_summary.csv')
    except Exception as e:
        print(f"Error loading feature engineering summary: {e}")
        return
    
    # Separate original and engineered features
    original_features = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 
                        'Population', 'AveOccup', 'Latitude', 'Longitude']
    engineered_features = [f for f in fe_df['feature'] if f not in original_features]
    
    # Create visualization
    plt.figure(figsize=(12, 8))
    
    # Plot feature count comparison
    plt.subplot(1, 2, 1)
    counts = [len(original_features), len(engineered_features)]
    bars = plt.bar(['Original Features', 'Engineered Features'], counts, color=['#3498db', '#2ecc71'])
    plt.title('Feature Count Comparison')
    plt.ylabel('Number of Features')
    
    # Add counts to bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{height}', ha='center', va='bottom', fontweight='bold')
    
    # Plot feature statistics
    plt.subplot(1, 2, 2)
    
    # Filter dataframes
    orig_df = fe_df[fe_df['feature'].isin(original_features)]
    eng_df = fe_df[fe_df['feature'].isin(engineered_features)]
    
    # Calculate coefficient of variation (std/mean) for comparison
    orig_df['cv'] = orig_df['std'] / orig_df['mean'].abs()
    eng_df['cv'] = eng_df['std'] / eng_df['mean'].abs()
    
    # Replace infinities with NaN and then with 0
    orig_df['cv'] = orig_df['cv'].replace([np.inf, -np.inf], np.nan).fillna(0)
    eng_df['cv'] = eng_df['cv'].replace([np.inf, -np.inf], np.nan).fillna(0)
    
    # Calculate average CV
    orig_cv = orig_df['cv'].mean()
    eng_cv = eng_df['cv'].mean()
    
    plt.bar(['Original Features', 'Engineered Features'], [orig_cv, eng_cv], color=['#3498db', '#2ecc71'])
    plt.title('Feature Variability (Coefficient of Variation)')
    plt.ylabel('Average CV (std/mean)')
    
    plt.tight_layout()
    plt.savefig('feature_engineering_visualization.png', dpi=300, bbox_inches='tight')
    print("Feature engineering visualization saved to 'feature_engineering_visualization.png'")
    plt.show()


def main():
    """Main function to run visualizations."""
    print("\n=== California Housing Pipeline Results Visualization ===\n")
    
    # Check if required files exist
    check_files_exist()
    
    # Run visualizations
    visualize_feature_importance()
    visualize_model_performance()
    visualize_feature_engineering()
    
    print("\nAll visualizations completed!")
    print("\nTo view the MLflow experiment results, run:")
    print("mlflow ui --port 5000")
    print("Then open http://localhost:5000 in your browser")


if __name__ == "__main__":
    main()