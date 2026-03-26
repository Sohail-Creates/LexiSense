# Use official Python runtime as base image
FROM python:3.11-slim

# Set working directory in container
WORKDIR /app

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Download required NLTK data
RUN python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

# Copy project files
COPY app.py .
COPY ngram_model.py .
COPY smoothing.py .
COPY evaluator.py .
COPY corpora/ ./corpora/

# Create configuration file for Streamlit
RUN mkdir -p ~/.streamlit && \
    echo "[theme]\n\
darkMode = false\n\
primaryColor = \"#3730a3\"\n\
backgroundColor = \"#ffffff\"\n\
secondaryBackgroundColor = \"#f8f9fa\"\n\
textColor = \"#1a1a2e\"\n\
font = \"sans serif\"\n\
\n\
[client]\n\
showErrorDetails = false\n\
\n\
[server]\n\
headless = true" > ~/.streamlit/config.toml

# Expose the Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Run Streamlit app
CMD ["streamlit", "run", "app.py"]
