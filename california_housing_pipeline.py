#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
California Housing MLOps Pipeline

This script implements a complete MLOps pipeline for the California Housing dataset,
covering data cleansing, feature engineering, model training, and mock deployment.

Author: Jonatas Emidio de Souza
Date: July 2024
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from mlflow.models import infer_signature

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Set MLflow experiment name
EXPERIMENT_NAME = 'California-Housing-MLOps-Pipeline'
mlflow.set_experiment(EXPERIMENT_NAME)


def load_data():
    """Load the California Housing dataset."""
    logger.info("Loading California Housing dataset")
    raw = fetch_california_housing(as_frame=True)
    df = raw.data.copy()
    df['target'] = raw.target
    
    # Display dataset information
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Features: {raw.feature_names}")
    
    return df, raw.feature_names


def data_cleansing(df, feature_names):
    """Perform data cleansing operations.
    
    This function handles missing values, outliers, and data quality issues.
    """
    logger.info("Starting data cleansing process")
    
    # Create a copy to avoid modifying the original
    cleaned_df = df.copy()
    
    # 1. Check for missing values
    missing_values = cleaned_df.isnull().sum()
    logger.info(f"Missing values per column:\n{missing_values}")
    
    # 2. Detect and handle outliers using IQR method
    for feature in feature_names:
        Q1 = cleaned_df[feature].quantile(0.25)
        Q3 = cleaned_df[feature].quantile(0.75)
        IQR = Q3 - Q1
        
        # Define outlier bounds
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Count outliers
        outliers = ((cleaned_df[feature] < lower_bound) | 
                   (cleaned_df[feature] > upper_bound)).sum()
        
        if outliers > 0:
            logger.info(f"Found {outliers} outliers in {feature}")
            
            # Cap outliers instead of removing them
            cleaned_df[feature] = cleaned_df[feature].clip(lower_bound, upper_bound)
    
    # 3. Check for duplicates
    duplicates = cleaned_df.duplicated().sum()
    if duplicates > 0:
        logger.info(f"Found {duplicates} duplicate rows, removing them")
        cleaned_df = cleaned_df.drop_duplicates()
    else:
        logger.info("No duplicate rows found")
    
    # 4. Save cleansing summary
    cleansing_summary = pd.DataFrame({
        'feature': feature_names,
        'missing_before': missing_values[feature_names],
        'missing_after': cleaned_df[feature_names].isnull().sum(),
    })
    cleansing_summary.to_csv('data_cleansing_summary.csv', index=False)
    logger.info("Data cleansing completed")
    
    return cleaned_df


def feature_engineering(df, feature_names):
    """Perform feature engineering.
    
    This function creates new features, transforms existing ones, and selects
    the most relevant features for the model.
    """
    logger.info("Starting feature engineering process")
    
    # Create a copy to avoid modifying the original
    engineered_df = df.copy()
    
    # 1. Create new features
    # Rooms per household
    engineered_df['RoomsPerHousehold'] = engineered_df['AveRooms'] / engineered_df['AveOccup']
    
    # Bedrooms ratio
    engineered_df['BedroomRatio'] = engineered_df['AveBedrms'] / engineered_df['AveRooms']
    
    # Population density
    engineered_df['PopulationDensity'] = engineered_df['Population'] / engineered_df['AveOccup']
    
    # Location-based feature (distance from a reference point in California)
    # San Francisco coordinates: 37.7749, -122.4194
    engineered_df['DistanceToSF'] = np.sqrt(
        (engineered_df['Latitude'] - 37.7749)**2 + 
        (engineered_df['Longitude'] - (-122.4194))**2
    )
    
    # 2. Log transform skewed features
    skewed_features = ['MedInc', 'AveOccup', 'Population']
    for feature in skewed_features:
        # Add small constant to avoid log(0)
        engineered_df[f'{feature}_Log'] = np.log1p(engineered_df[feature])
    
    # 3. Feature importance analysis (will be done during model training)
    
    # 4. Save engineered features summary
    new_features = ['RoomsPerHousehold', 'BedroomRatio', 'PopulationDensity', 
                   'DistanceToSF', 'MedInc_Log', 'AveOccup_Log', 'Population_Log']
    
    feature_summary = pd.DataFrame({
        'feature': feature_names + new_features,
        'mean': engineered_df[feature_names + new_features].mean(),
        'std': engineered_df[feature_names + new_features].std(),
        'min': engineered_df[feature_names + new_features].min(),
        'max': engineered_df[feature_names + new_features].max(),
    })
    feature_summary.to_csv('feature_engineering_summary.csv', index=False)
    
    logger.info(f"Feature engineering completed. Added {len(new_features)} new features")
    
    return engineered_df, new_features


def train_model(df, original_features, engineered_features):
    """Train and evaluate the model.
    
    This function splits the data, creates a pipeline with preprocessing steps,
    trains the model, and evaluates its performance.
    """
    logger.info("Starting model training process")
    
    # Prepare data for training
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    
    logger.info(f"Training set size: {X_train.shape}, Test set size: {X_test.shape}")
    
    # Define feature groups
    numerical_features = original_features + engineered_features
    
    # Create preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), numerical_features)
        ]
    )
    
    # Create full pipeline with preprocessing and model
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('rf', RandomForestRegressor(random_state=42))
    ])
    
    # Define hyperparameter grid
    param_grid = {
        'rf__n_estimators': [100, 200],
        'rf__max_depth': [None, 15, 30],
        'rf__min_samples_split': [2, 5],
        'rf__min_samples_leaf': [1, 2]
    }
    
    # Start MLflow run
    with mlflow.start_run(run_name='california_housing_pipeline'):
        # Log the pipeline steps
        mlflow.log_param('preprocessing_steps', str(preprocessor.get_params()))
        
        # Train model with hyperparameter tuning
        logger.info("Training model with GridSearchCV")
        gscv = GridSearchCV(
            pipe,
            param_grid=param_grid,
            cv=3,
            scoring='neg_mean_absolute_error',
            n_jobs=-1,
            verbose=1,
        )
        gscv.fit(X_train, y_train)
        
        # Get best model
        best_model = gscv.best_estimator_
        
        # Log best parameters
        logger.info(f"Best parameters: {gscv.best_params_}")
        mlflow.log_params(gscv.best_params_)
        
        # Evaluate model
        y_pred = best_model.predict(X_test)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Log metrics
        metrics = {
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
        }
        mlflow.log_metrics(metrics)
        logger.info(f"Model metrics: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}")
        
        # Feature importance analysis
        if hasattr(best_model.named_steps['rf'], 'feature_importances_'):
            # Get feature names after preprocessing
            feature_names_after_preprocessing = numerical_features
            
            # Get feature importances
            importances = best_model.named_steps['rf'].feature_importances_
            
            # Create DataFrame for feature importances
            feature_importance_df = pd.DataFrame({
                'Feature': feature_names_after_preprocessing,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
            
            # Save feature importances
            feature_importance_df.to_csv('feature_importance.csv', index=False)
            mlflow.log_artifact('feature_importance.csv', artifact_path='feature_importance')
            
            # Plot feature importances
            plt.figure(figsize=(10, 6))
            sns.barplot(x='Importance', y='Feature', data=feature_importance_df.head(10))
            plt.title('Top 10 Feature Importances')
            plt.tight_layout()
            plt.savefig('feature_importance.png')
            mlflow.log_artifact('feature_importance.png', artifact_path='visualizations')
        
        # Log data cleansing and feature engineering summaries
        mlflow.log_artifact('data_cleansing_summary.csv', artifact_path='data_processing')
        mlflow.log_artifact('feature_engineering_summary.csv', artifact_path='data_processing')
        
        # Model signature for deployment
        signature = infer_signature(X_test, y_pred)
        
        # Register model
        mlflow.sklearn.log_model(
            best_model,
            artifact_path='model',
            registered_model_name='CaliforniaHousingPipeline',
            signature=signature,
            input_example=X_test.iloc[:5]
        )
        
        logger.info("Model training and registration completed")
        
        return best_model, gscv.best_params_, metrics


def mock_deployment(model_name, model_version):
    """Create a mock deployment strategy.
    
    This function documents how the model would be deployed in a production environment.
    """
    logger.info("Creating mock deployment strategy")
    
    # Create deployment documentation
    deployment_doc = f"""# Model Deployment Strategy

## Model Information
- **Model Name**: {model_name}
- **Model Version**: {model_version}
- **Deployment Date**: {pd.Timestamp.now().strftime('%Y-%m-%d')}

## Deployment Architecture

### Option 1: REST API with MLflow Serving

```
# Deploy model as a REST API
mlflow models serve -m "models:/{model_name}/{model_version}" -p 9000 --no-conda
```

This creates an endpoint at `http://localhost:9000/invocations` that accepts POST requests with JSON data.

### Option 2: WIP: Batch Prediction Pipeline

For batch predictions, we can create a scheduled job that:
1. Loads new data from a database or file storage
2. Preprocesses the data using the same pipeline
3. Makes predictions using the loaded model
4. Writes results back to storage

```
import mlflow.pyfunc

# Load model
model = mlflow.pyfunc.load_model(f"models:/{model_name}/{model_version}")

# Load new data
new_data = pd.read_csv('new_data.csv')

# Make predictions
predictions = model.predict(new_data)

# Save results
results.to_csv('predictions.csv', index=False)
```

### Option 3: Docker Container

```
# Build a Docker image with the model
mlflow models build-docker -m "models:/{model_name}/{model_version}" -n "{model_name.lower()}"

# Run the Docker container
docker run -p 9000:8080 {model_name.lower()}
```
    

## Monitoring Strategy

1. **Performance Monitoring**: Track prediction latency and throughput
2. **Data Drift Detection**: Compare production data statistics with training data
3. **Model Drift Detection**: Periodically evaluate model on new labeled data
4. **Alerting**: Set up alerts for performance degradation or drift detection

## Rollback Strategy

In case of issues with the deployed model:

1. Immediately roll back to the previous stable version
2. Investigate the issue in a staging environment
3. Fix and redeploy after thorough testing

## CI/CD Pipeline

1. **Continuous Integration**: Automated tests for data processing and model training
2. **Continuous Delivery**: Automated model evaluation and registration
3. **Continuous Deployment**: Automated deployment to staging, manual approval for production

## Security Considerations

1. **Authentication**: API keys or OAuth for service authentication
2. **Authorization**: Role-based access control for model management
3. **Data Encryption**: Encrypt sensitive data in transit and at rest
4. **Input Validation**: Validate all inputs to prevent injection attacks
"""
    
    # Save deployment documentation
    with open('deployment_strategy.md', 'w') as f:
        f.write(deployment_doc)
    
    # Log deployment documentation to MLflow
    with mlflow.start_run(run_name='deployment_documentation'):
        mlflow.log_artifact('deployment_strategy.md', artifact_path='deployment')
    
    logger.info("Mock deployment strategy created and documented")
    
    return 'deployment_strategy.md'


def main():
    """Main function to run the complete MLOps pipeline."""
    logger.info("Starting California Housing MLOps Pipeline")
    
    # 1. Load data
    df, feature_names = load_data()
    
    # 2. Data cleansing
    cleaned_df = data_cleansing(df, feature_names)
    
    # 3. Feature engineering
    engineered_df, new_features = feature_engineering(cleaned_df, feature_names)
    
    # 4. Model training
    model, best_params, metrics = train_model(engineered_df, feature_names, new_features)
    
    # 5. Mock deployment
    deployment_doc = mock_deployment('CaliforniaHousingPipeline', '1')
    
    logger.info("California Housing MLOps Pipeline completed successfully")
    logger.info(f"Model performance: MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}, R2={metrics['R2']:.4f}")
    logger.info(f"Deployment strategy documented in: {deployment_doc}")
    
    # Print instructions for viewing results
    print("\nPipeline execution completed!")
    print("\nTo view the MLflow experiment results, run:")
    print("mlflow ui --port 5000")
    print("Then open http://localhost:5000 in your browser")
    
    print("\nTo serve the model locally, run:")
    print("mlflow models serve -m \"models:/CaliforniaHousingPipeline/1\" -p 9000 --no-conda")
    print("Then send requests to http://localhost:9000/invocations")


if __name__ == "__main__":
    main()