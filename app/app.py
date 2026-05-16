import gradio as gr
import joblib
import logging
import os
from datetime import datetime
import time
from prometheus_client import start_http_server, Counter, Histogram, Gauge, generate_latest
import threading

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Prometheus metrics
REQUEST_COUNT = Counter('request_count', 'Total number of prediction requests')
PREDICTION_LATENCY = Histogram('prediction_latency_seconds', 'Latency of predictions')
AVERAGE_PREDICTION = Gauge('average_prediction', 'Average predicted score')

# Global variables for monitoring
predictions = []
model = None


def get_model_path():
    """Get model path that works both locally and in Docker"""
    # Try local development path first
    local_path = os.path.join('..', 'model', 'model.pkl')
    if os.path.exists(local_path):
        return local_path

    # Try Docker path
    docker_path = '/app/model/model.pkl'
    if os.path.exists(docker_path):
        return docker_path

    # Try current app directory
    app_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'model.pkl')
    if os.path.exists(app_path):
        return app_path

    return local_path  # Return default path (will fail with proper error)


def load_model():
    global model
    try:
        model_path = get_model_path()
        if not os.path.exists(model_path):
            logging.error(f"Model file not found at {model_path}")
            return False
        model = joblib.load(model_path)
        logging.info(f"Model loaded successfully from {model_path}")
        return True
    except Exception as e:
        logging.error(f"Error loading model: {str(e)}")
        return False


def predict_score(study_hours, previous_score, sleep_hours):
    global predictions
    start_time = time.time()
    try:
        if model is None:
            return "Error: Model not loaded."

        # Validate inputs
        if not (1 <= study_hours <= 9):
            return "Error: StudyHours must be between 1 and 9."
        if not (30 <= previous_score <= 95):
            return "Error: PreviousScore must be between 30 and 95."
        if not (5 <= sleep_hours <= 8):
            return "Error: SleepHours must be between 5 and 8."

        # Predict
        prediction = model.predict([[study_hours, previous_score, sleep_hours]])[0]
        prediction = round(prediction, 2)

        # Log to file
        log_entry = f"{datetime.now().isoformat()} | Inputs: {study_hours}, {previous_score}, {sleep_hours} | Prediction: {prediction}\n"
        with open('logs.txt', 'a') as f:
            f.write(log_entry)

        # Update metrics and global list
        REQUEST_COUNT.inc()
        PREDICTION_LATENCY.observe(time.time() - start_time)
        predictions.append(prediction)
        AVERAGE_PREDICTION.set(sum(predictions) / len(predictions))

        return f"Predicted Final Score: {prediction}"
    except Exception as e:
        logging.error(f"Error during prediction: {str(e)}")
        return f"Error: {str(e)}"


def get_monitoring_data():
    """Returns tuple: (total_predictions, avg_score, last_10_logs, alerts)"""
    total_predictions = len(predictions)
    avg_score = sum(predictions) / len(predictions) if predictions else 0
    last_10_logs = []
    try:
        with open('logs.txt', 'r') as f:
            lines = f.readlines()[-10:]
            last_10_logs = [line.strip() for line in lines]
    except FileNotFoundError:
        last_10_logs = ["No logs yet."]

    alerts = []
    if predictions and max(predictions) > 95:
        alerts.append("Alert: Very high prediction (>95)")
    if any(p < 2 for p in predictions):
        alerts.append("Alert: Very low prediction detected")
    if model is None:
        alerts.append("Alert: Model not loaded")

    return total_predictions, round(avg_score, 2), "\n".join(last_10_logs), "\n".join(alerts)


def update_monitoring():
    """Wrapper function to return monitoring data for Gradio"""
    total, avg, logs, alerts = get_monitoring_data()
    return str(total), str(avg), logs, alerts


# Load model on startup
model_loaded = load_model()


# Start Prometheus metrics server on port 8000
def start_metrics_server():
    try:
        start_http_server(8000)
        logging.info("Metrics server started on port 8000")
    except Exception as e:
        logging.error(f"Could not start metrics server: {e}")


threading.Thread(target=start_metrics_server, daemon=True).start()

# Gradio UI
with gr.Blocks(title="Student Performance Prediction") as demo:
    gr.Markdown("# Student Performance Prediction App")
    gr.Markdown("Predict student final scores and monitor system performance.")

    with gr.Tab("Predict Score"):
        gr.Markdown("Enter student details to predict final score.")

        with gr.Row():
            study_hours = gr.Number(label="Study Hours (1-9)", value=5, minimum=1, maximum=9)
            previous_score = gr.Number(label="Previous Score (30-95)", value=75, minimum=30, maximum=95)
            sleep_hours = gr.Number(label="Sleep Hours (5-8)", value=7, minimum=5, maximum=8)

        predict_btn = gr.Button("Predict", variant="primary")
        output = gr.Textbox(label="Prediction Result", interactive=False)

        predict_btn.click(
            fn=predict_score,
            inputs=[study_hours, previous_score, sleep_hours],
            outputs=output
        )

    with gr.Tab("Monitoring Dashboard"):
        gr.Markdown("System monitoring and logs.")

        with gr.Row():
            total_pred = gr.Textbox(label="Total Predictions", interactive=False)
            avg_pred = gr.Textbox(label="Average Predicted Score", interactive=False)

        logs_display = gr.Textbox(label="Last 10 Log Entries", lines=12, interactive=False)
        alerts_display = gr.Textbox(label="Alerts", lines=5, interactive=False)

        refresh_btn = gr.Button("Refresh Dashboard", variant="primary")

        # Refresh button click handler
        refresh_btn.click(
            fn=update_monitoring,
            outputs=[total_pred, avg_pred, logs_display, alerts_display]
        )

    # Load initial monitoring data on page load (INSIDE the with block)
    demo.load(
        fn=update_monitoring,
        outputs=[total_pred, avg_pred, logs_display, alerts_display]
    )

if __name__ == "__main__":
    import os

    os.environ["GRADIO_SERVER_NAME"] = "0.0.0.0"
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,  # 🔥 REQUIRED in Docker (don’t fight this)
        debug=True
    )
