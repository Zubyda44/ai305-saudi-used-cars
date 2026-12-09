# Docker image for the AI305 used-car API (Task 4)
# Build: docker build -t ai305-car-api .
# Run:   docker run -d --name car-api -p 5000:5000 ai305-car-api

# Same Python version as training (3.13), small "slim" variant
FROM python:3.13-slim

# Print Python output immediately (so logs appear in `docker logs` right away)
ENV PYTHONUNBUFFERED=1

WORKDIR /srv

# 1. Install the packages first. Docker caches this layer, so changing the
#    app code later does not reinstall everything.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Copy the app and only the files the app needs from models/
COPY app/app.py app/app.py
COPY models/best_regressor.joblib \
     models/best_classifier_options.joblib \
     models/regressor_info.json \
     models/classifier_info.json \
     models/

# 3. Do not run as root inside the container (good security practice)
RUN useradd --create-home appuser
USER appuser

EXPOSE 5000

# gunicorn is a production web server for Flask apps (the built-in Flask
# server is only meant for development). 2 worker processes, each loads the
# models once at startup; --access-logfile - prints every request to the logs.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--access-logfile", "-", "--chdir", "app", "app:app"]
