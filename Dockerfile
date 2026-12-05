FROM python:3.11-slim
# Tesseract is only needed for reading photos in the "Check a document" tab
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" HOME=/home/user
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .
ENV PORT=7860
EXPOSE 7860
# one worker: the search index is held in memory, threads handle concurrent students
CMD gunicorn -w 1 --threads 4 --timeout 120 -b 0.0.0.0:${PORT} app:app