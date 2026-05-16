# Student Performance Prediction App with Monitoring

## Overview
This project builds an end-to-end machine learning system to predict student final scores based on study hours, previous scores, and sleep hours. It includes model training, a Gradio web app for predictions, logging, monitoring with Prometheus and Grafana, and full Docker containerization for production deployment.

## Architecture
- **Model Training**: `train.py` loads data, trains a LinearRegression model, and saves it.
- **Web App**: `app.py` serves a Gradio UI with prediction and monitoring tabs, logs requests, and exposes Prometheus metrics.
- **Monitoring**: Prometheus scrapes metrics from `/metrics` (port 8000), visualized in Grafana.
- **Containerization**: Dockerfile builds a lightweight image for easy deployment.

## Setup Instructions
1. Clone or create the project structure as shown.
2. Ensure Python 3.10+ is installed (or use Docker).
3. Install dependencies: `pip install -r app/requirements.txt`.

## How to Run

### Training the Model
1. Navigate to the `app/` directory.
2. Run: `python train.py`
   - This loads `../data/student_scores.csv`, trains the model, and saves to `../model/model.pkl`.

### Running the App Locally
1. Ensure the model is trained.
2. From `app/`: `python app.py`
   - Opens Gradio UI at http://localhost:7860.
   - Metrics available at http://localhost:8000/metrics.

### Running with Docker
1. Build the image: ` docker build --no-cache -f app/Dockerfile -t student-app .`
2. Run: `docker run -p 7860:7860 -p 8000:8000 -v $(pwd)/data:/app/data -v $(pwd)/model:/app/model student-app`
   - Access UI at http://localhost:7860, metrics at http://localhost:8000/metrics.

### Monitoring Setup
1. **Prometheus**:
   - Download and install Prometheus.
   - Use the provided `prometheus.yml` config.
   - Run: `prometheus --config.file=/opt/homebrew/etc/prometheus.yml`
   - Verify target at http://localhost:9090/targets (should show localhost:8000).

2. **Grafana**:
   - Download and install Grafana.
   - Start Grafana (default: http://localhost:3000, admin/admin).
   - Add Prometheus as datasource (URL: http://localhost:9090).
   - Create a dashboard with panels for:
     - Request count (query: `request_count`)
     - Avg prediction (query: `average_prediction`)
     - Latency (query: `prediction_latency_seconds`)
     - System metrics (e.g., CPU from node_exporter if added).

## Observability
- **Logging**: All predictions logged to `logs.txt` with timestamps.
- **Metrics**: Exposed via Prometheus for request count, latency, and avg prediction.
- **Dashboard**: In-app monitoring tab shows stats and alerts; Grafana for advanced viz.
