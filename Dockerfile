# Use the same Python release as the tested local environment.
FROM python:3.12.16-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PROJECT_ROOT=/app
WORKDIR /app

# LightGBM needs the Linux equivalent of the OpenMP library used on the Mac.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install the package with the versions already verified in requirements.txt.
# Constraints pin its dependencies without installing the notebook tools.
COPY pyproject.toml requirements.txt ./
COPY src/ ./src/
RUN python -m pip install --no-cache-dir -c requirements.txt .

# Include the shared settings and trained model, but no datasets or local .env.
COPY config/config.yaml ./config/config.yaml
COPY models/model.joblib ./models/model.joblib

# Run the prediction service as an ordinary user rather than root.
RUN useradd --uid 10001 --create-home appuser
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["python", "-m", "uvicorn", "late_delivery.api:app", "--host", "0.0.0.0", "--port", "8000"]
