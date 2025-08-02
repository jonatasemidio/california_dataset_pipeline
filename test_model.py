#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
California Housing Model Test Script

This script demonstrates how to load the trained model and make predictions.
"""

import sys
import pandas as pd
import numpy as np
import mlflow.pyfunc

# Check if MLflow is installed
try:
    import mlflow
except ImportError:
    print("Error: MLflow is not installed. Please install it with 'pip install mlflow'")
    sys.exit(1)


def main():
    """Main function to test the model."""
    print("\n=== California Housing Model Test ===\n")
    
    # Check if model exists
    try:
        # Try to load the model
        model_name = "CaliforniaHousingPipeline"
        model_version = "1"
        model_uri = f"models:/{model_name}/{model_version}"
        
        print(f"Loading model {model_uri}...")
        model = mlflow.pyfunc.load_model(model_uri)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("\nPlease make sure you have run the pipeline first and the model is registered.")
        print("Run './run_pipeline.sh' to execute the pipeline.")
        sys.exit(1)
    
    # Create sample data for prediction
    print("\nCreating sample data for prediction...")
    
    # Original features
    sample_data = {
        "MedInc": [3.2, 8.5, 5.1],
        "HouseAge": [15.0, 40.0, 25.0],
        "AveRooms": [6.6, 8.2, 5.7],
        "AveBedrms": [1.0, 1.2, 1.1],
        "Population": [784.0, 1200.0, 900.0],
        "AveOccup": [2.6, 3.1, 2.8],
        "Latitude": [37.88, 37.75, 38.1],
        "Longitude": [-122.23, -122.4, -122.1],
    }
    
    # Create DataFrame
    df = pd.DataFrame(sample_data)
    
    # Add engineered features
    df["RoomsPerHousehold"] = df["AveRooms"] / df["AveOccup"]
    df["BedroomRatio"] = df["AveBedrms"] / df["AveRooms"]
    df["PopulationDensity"] = df["Population"] / df["AveOccup"]
    
    # Distance to San Francisco
    df["DistanceToSF"] = np.sqrt(
        (df["Latitude"] - 37.7749)**2 + 
        (df["Longitude"] - (-122.4194))**2
    )
    
    # Log transforms
    df["MedInc_Log"] = np.log1p(df["MedInc"])
    df["AveOccup_Log"] = np.log1p(df["AveOccup"])
    df["Population_Log"] = np.log1p(df["Population"])
    
    # Display sample data
    print("\nSample data:")
    print(df.head())
    
    # Make predictions
    print("\nMaking predictions...")
    predictions = model.predict(df)
    
    # Display predictions
    results = pd.DataFrame({
        "MedInc": df["MedInc"],
        "HouseAge": df["HouseAge"],
        "AveRooms": df["AveRooms"],
        "Predicted_Price": predictions
    })
    
    print("\nPrediction results:")
    print(results)
    
    print("\nTest completed successfully!")
    print("\nNote: These predictions represent median house values in $100,000s")
    print("For example, a prediction of 2.5 means $250,000")


if __name__ == "__main__":
    main()