FROM python:3.10-slim

WORKDIR /app

# Copy app code (all files from app/ directory)
COPY app/ .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Create data and model directories (will be mounted as volumes at runtime)
RUN mkdir -p /app/data /app/model

EXPOSE 7860 8000

CMD ["python", "app.py"]
