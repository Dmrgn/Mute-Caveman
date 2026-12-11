# Headless server variant (no screen, so no screen context; the intended setup runs the server on the laptop, see backend/src/server.py). Build context is the repo root.
#   docker build -t mute-caveman .
#   docker run -p 8000:8000 -v /path/to/dir-with-best.pt:/models -e CEREBRAS_API_KEY=... -e ACCESS_TOKEN=... mute-caveman
# The trained checkpoint is not in git: mount it at /models/best.pt (a Coolify persistent volume) or set MODEL_CKPT.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r backend/requirements.txt
ADD https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task data/models/face_landmarker.task
COPY training/pipeline/lexicon.py training/pipeline/roi.py training/pipeline/mean_face.npy training/pipeline/
COPY training/model/model.py training/model/
COPY training/llm/prompt.py training/llm/
COPY backend/src backend/src
COPY webapp/src webapp/src
ENV MODEL_CKPT=/models/best.pt
EXPOSE 8000
CMD ["uvicorn", "--app-dir", "backend/src", "server:app", "--host", "0.0.0.0", "--port", "8000"]
