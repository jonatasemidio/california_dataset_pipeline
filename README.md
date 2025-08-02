# California Housing MLOps Pipeline - Course Assignment (Lesson 2)

This repository contains a complete MLOps pipeline implementation for the California Housing dataset, created as part of the Lesson 2 assignment. The pipeline demonstrates end-to-end machine learning operations including data cleansing, feature engineering, model training with MLflow integration, and mock deployment strategies.

## Assignment Overview

This project fulfills all the requirements for the Lesson 2 assignment by implementing:

1. **Data Cleansing (1 point)**
   - Handling of missing values, outliers, and data quality issues
   - Generation of data cleansing summary reports

2. **Feature Engineering (1 point)**
   - Creation of meaningful derived features
   - Transformation of skewed features
   - Feature importance analysis

3. **Model Training (1 point)**
   - Random Forest Regressor with hyperparameter tuning
   - Cross-validation for robust evaluation
   - MLflow experiment tracking

4. **Mock Deployment (1 point)**
   - Documentation of deployment options (REST API, batch processing, Docker)
   - Monitoring and rollback strategies
   - Security considerations

5. **Code Quality (1 point)**
   - Well-structured, modular code
   - Comprehensive documentation
   - Consistent logging and error handling

## Project Structure

- `california_housing_pipeline.py`: Main pipeline script
- `test_model.py`: Script to test the trained model
- `run_pipeline.sh`: Shell script to run the pipeline and view results
- `visualize_results.py`: Script to visualize pipeline results
- `PIPELINE_README.md`: Quick start guide
- `DOCUMENTATION.md`: Comprehensive documentation
- `pipeline_architecture.svg`: Visual representation of the pipeline architecture

## Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Pipeline

```bash
./run_pipeline.sh
```

Or run the main script directly:

```bash
python3 california_housing_pipeline.py
```

### 3. View Results

After running the pipeline, you can:

- View MLflow experiment results:
  ```bash
  mlflow ui --port 5000
  ```
  Then open http://localhost:5000 in your browser.

- Test the model with sample data:
  ```bash
  python3 test_model.py
  ```

- Visualize pipeline results:
  ```bash
  python3 visualize_results.py
  ```

## Deployment Options

The pipeline supports multiple deployment methods:

1. **REST API with MLflow Serving**:
   ```bash
   mlflow models serve -m "models:/CaliforniaHousingPipeline/1" -p 9000 --no-conda
   ```

2. **Docker Container**:
   ```bash
   mlflow models build-docker -m "models:/CaliforniaHousingPipeline/1" -n "california-housing-pipeline"
   docker run -p 9000:8080 california-housing-pipeline
   ```

## Documentation

For more detailed information about the pipeline components, implementation details, and best practices, please refer to:

- `DOCUMENTATION.md`: Comprehensive technical documentation
- `PIPELINE_README.md`: Quick start guide and overview
- `deployment_strategy.md`: Generated mock deployment documentation

## Improvements Over Original Notebook

This MLOps pipeline significantly enhances the original Jupyter notebook by adding:

- Robust data cleansing and quality reporting
- Advanced feature engineering
- Comprehensive model evaluation
- Deployment strategy documentation
- Improved code structure and reproducibility