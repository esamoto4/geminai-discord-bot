FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libopus0 curl unzip && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-wake.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-wake.txt
RUN curl -L -o /tmp/vosk.zip https://alphacephei.com/vosk/models/vosk-model-small-ar-0.3.zip && unzip -q /tmp/vosk.zip -d /app && rm /tmp/vosk.zip
COPY *.py ./
ENV VOSK_MODEL_PATH=/app/vosk-model-small-ar-0.3 VOICE_BACKEND=gemini PYTHONUNBUFFERED=1
CMD ["python", "bot.py"]
