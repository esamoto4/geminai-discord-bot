FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libopus0 curl bzip2 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-wake.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-wake.txt
# Tiny sherpa-onnx English GigaSpeech KWS model (~5 MB int8 encoder/joiner);
# the old Vosk Arabic model (~318 MB) OOM-killed the bot on Render Free 512 MB.
# Only the files the spotter loads are kept.
RUN curl -L -o /tmp/kws.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2 \
 && tar xjf /tmp/kws.tar.bz2 -C /app \
 && rm /tmp/kws.tar.bz2 \
 && cd /app/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01 \
 && rm -rf test_wavs README.md keywords.txt keywords_raw.txt bpe.model \
   encoder-epoch-12-avg-2-chunk-16-left-64.onnx \
   decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx \
   joiner-epoch-12-avg-2-chunk-16-left-64.onnx
COPY *.py ./
COPY wake_ack.pcm ./
ENV SHERPA_KWS_MODEL_PATH=/app/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01 VOICE_BACKEND=gemini PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=2
CMD ["python", "bot.py"]
