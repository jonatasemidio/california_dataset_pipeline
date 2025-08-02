# California Housing MLOps Pipeline

This project implements a complete MLOps pipeline for the California Housing dataset, covering data cleansing, feature engineering, model training, and mock deployment.

## Project Structure

- `california_housing_pipeline.py`: Main pipeline script
- `deployment_strategy.md`: Generated mock deployment documentation
- `data_cleansing_summary.csv`: Summary of data cleansing operations
- `feature_engineering_summary.csv`: Summary of feature engineering operations
- `feature_importance.csv`: Feature importance analysis
- `feature_importance.png`: Visualization of top features
- `pipeline.log`: Execution logs

## Pipeline Components

### 1. Data Cleansing

The data cleansing component handles:
- Missing value detection and imputation
- Outlier detection and capping using IQR method
- Duplicate record identification and removal
- Data quality reporting

### 2. Feature Engineering

The feature engineering component includes:
- Creation of meaningful derived features:
  - Rooms per household ratio
  - Bedroom ratio
  - Population density
  - Distance to San Francisco
- Log transformation of skewed features
- Feature importance analysis

### 3. Model Training

The model training component implements:
- Data preprocessing pipeline with imputation and scaling
- Random Forest Regressor with hyperparameter tuning
- Cross-validation for robust evaluation
- Comprehensive metrics tracking (MAE, RMSE, R²)
- MLflow experiment tracking and model registration

### 4. Mock Deployment

The mock deployment component provides:
- Documentation of deployment options (REST API, batch processing, Docker)
- Monitoring strategy
- Rollback procedures
- CI/CD pipeline recommendations
- Security considerations

## Requirements

```
scikit-learn==1.4.2
mlflow
pandas
numpy
matplotlib
seaborn
```

## Running the Pipeline

1. Install the required dependencies:

```bash
pip install -r requirements.txt
```

2. Run the pipeline script:

```bash
python california_housing_pipeline.py
```

3. View the MLflow experiment results:

```bash
mlflow ui --port 5000
```

Then open http://localhost:5000 in your browser.

4. (Optional) Serve the model locally:

```bash
mlflow models serve -m "models:/CaliforniaHousingPipeline/1" -p 9000 --no-conda
```

Then send requests to http://localhost:9000/invocations

## Example Inference Request

```bash
curl -X POST http://127.0.0.1:9000/invocations \
     -H 'Content-Type: application/json' \
     -d '{ \
           "dataframe_split": { \
             "columns": ["MedInc", "HouseAge", "AveRooms", "AveBedrms", \
                         "Population", "AveOccup", "Latitude", "Longitude", \
                         "RoomsPerHousehold", "BedroomRatio", "PopulationDensity", \
                         "DistanceToSF", "MedInc_Log", "AveOccup_Log", "Population_Log"], \
             "data": [[3.2, 15, 6.6, 1.0, 784, 2.6, 37.88, -122.23, \
                       2.54, 0.15, 301.54, 0.05, 1.16, 0.96, 6.66]] \
           } \
         }'
```

## Code Quality

The code follows best practices:
- Comprehensive logging
- Clear documentation with docstrings
- Modular design with separate functions for each pipeline component
- Error handling
- Consistent code style

## Assignment Criteria Fulfillment

1. **Data Cleansing (1 point)**
   - Implemented proper handling of missing values, outliers, and data quality issues
   - Generated data cleansing summary report

2. **Feature Engineering (1 point)**
   - Created meaningful derived features
   - Transformed skewed features
   - Analyzed feature importance

3. **Model Training (1 point)**
   - Implemented appropriate model selection with Random Forest
   - Used hyperparameter tuning with cross-validation
   - Tracked experiments with MLflow

4. **Mock Deployment (1 point)**
   - Documented realistic deployment options
   - Included monitoring and rollback strategies
   - Addressed security considerations

5. **Code Quality (1 point)**
   - Well-structured, modular code
   - Comprehensive documentation
   - Consistent logging
   - Error handling