# Start from an official slim Linux image with Python 3.12
FROM python:3.12-slim

# Work inside /app in the container
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# Install pinned dependencies first (cached unless the lock file changes)
COPY requirements-lock.txt .
RUN pip install -r requirements-lock.txt

# Copy the project code and install the adhd_ml package
COPY pyproject.toml .
COPY src/ src/
COPY tests/ tests/
COPY configs/ configs/
RUN pip install --no-deps .

# Default action: run the test suite
CMD ["pytest", "-v"]