FROM python:3.11-slim

WORKDIR /app

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy as a package so `backend.main` resolves correctly
COPY backend/ ./backend/

ENV FALCON_SERVER_URL=http://localhost:7680

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
