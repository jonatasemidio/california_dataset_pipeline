#!/bin/bash

# California Housing MLOps Pipeline Runner
# This script runs the pipeline and helps with viewing results

echo "=== California Housing MLOps Pipeline Runner ==="
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed or not in PATH"
    echo "Please install Python 3 and try again"
    exit 1
fi

# Check if required packages are installed
echo "Checking dependencies..."
python3 -c "import sys; packages = ['sklearn', 'mlflow', 'pandas', 'numpy', 'matplotlib', 'seaborn']; missing = [p for p in packages if p not in sys.modules and not __import__(p, fromlist=[''])]; exit(1 if missing else 0)" 2>/dev/null

if [ $? -ne 0 ]; then
    echo "Some dependencies are missing. Installing required packages..."
    pip3 install -r requirements.txt
    if [ $? -ne 0 ]; then
        echo "Error installing dependencies. Please check your Python environment."
        exit 1
    fi
fi

echo "Dependencies satisfied."
echo ""

# Function to check if a port is in use
port_in_use() {
    lsof -i:"$1" >/dev/null 2>&1
    return $?
}

# Run the pipeline
echo "Running the MLOps pipeline..."
echo "This may take a few minutes depending on your system."
echo ""

python3 california_housing_pipeline.py

if [ $? -ne 0 ]; then
    echo "Error: Pipeline execution failed."
    exit 1
fi

echo ""
echo "Pipeline completed successfully!"
echo ""

# Ask user what to do next
while true; do
    echo "What would you like to do next?"
    echo "1. View MLflow UI (experiment tracking)"
    echo "2. Serve the model lo (WIP)"
    echo "3. View pipeline logs"
    echo "4. View deployment strategy"
    echo "5. Exit"
    echo ""
    read -p "Enter your choice (1-5): " choice
    
    case $choice in
        1)
            echo "Starting MLflow UI on port 5000..."
            if port_in_use 5000; then
                echo "Port 5000 is already in use. Please free up this port and try again."
            else
                echo "Opening MLflow UI. Press Ctrl+C to stop."
                echo "Access the UI at http://localhost:5000"
                mlflow ui --port 5000
            fi
            ;;
        2)
            echo "Serving model on port 9000..."
            if port_in_use 9000; then
                echo "Port 9000 is already in use. Please free up this port and try again."
            else
                echo "Starting model serving. Press Ctrl+C to stop."
                echo "Send requests to http://localhost:9000/invocations"
                mlflow models serve -m "models:/CaliforniaHousingPipeline/1" -p 9000 --no-conda
            fi
            ;;
        3)
            echo "Viewing pipeline logs:"
            echo "======================="
            cat pipeline.log
            echo "======================="
            ;;
        4)
            echo "Viewing deployment strategy:"
            echo "======================="
            cat deployment_strategy.md
            echo "======================="
            ;;
        5)
            echo "Exiting. Thank you for using the California Housing MLOps Pipeline!"
            exit 0
            ;;
        *)
            echo "Invalid choice. Please enter a number between 1 and 5."
            ;;
    esac
    
    echo ""
done