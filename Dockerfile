# ---- build the React console ----
FROM node:20-alpine AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- API + agents ----
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY stormbreaker ./stormbreaker
COPY --from=ui /ui/dist ./frontend/dist
RUN useradd --uid 10001 --create-home stormbreaker
USER 10001
EXPOSE 8000
CMD ["uvicorn", "stormbreaker.api:app", "--host", "0.0.0.0", "--port", "8000"]
