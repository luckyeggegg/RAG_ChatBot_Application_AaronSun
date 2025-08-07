# Dockerfile for Streamlit RAG Application
FROM python:3.10-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY data/ ./data/
COPY rag_system.py .
COPY streamlit_app_enhanced.py .
COPY docker-entrypoint.sh .
COPY .env .

# Make entrypoint script executable
RUN chmod +x docker-entrypoint.sh

# Create directory for Qdrant data
RUN mkdir -p /app/qdrant_data

# Expose Streamlit port
EXPOSE 8501

# Health check for the Streamlit app
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Use entrypoint script
ENTRYPOINT ["./docker-entrypoint.sh"]
