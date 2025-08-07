#!/bin/bash
# docker-entrypoint.sh

set -e

echo "🐳 Starting Streamlit RAG Application..."

# Wait for Qdrant to be ready
echo "⏳ Waiting for Qdrant to be ready..."
until curl -f http://qdrant:6333/ > /dev/null 2>&1; do
    echo "Qdrant is not ready yet. Waiting..."
    sleep 2
done
echo "✅ Qdrant is ready!"

# Set default Qdrant connection if not provided
export QDRANT_HOST=${QDRANT_HOST:-qdrant}
export QDRANT_PORT=${QDRANT_PORT:-6333}

echo "🚀 Starting Streamlit application..."

# Start Streamlit
exec streamlit run streamlit_app_enhanced.py \
    --server.port=8501 \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false \
    --browser.gatherUsageStats=false
