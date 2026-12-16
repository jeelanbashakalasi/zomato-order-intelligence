# Lightweight Python base image
FROM python:3.12-slim

# Python runtime settings
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Container working directory
WORKDIR /app

# Install pinned dependencies before copying code
COPY requirements.txt .

RUN python -m pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# API port
EXPOSE 8000

# Start the FastAPI application
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]