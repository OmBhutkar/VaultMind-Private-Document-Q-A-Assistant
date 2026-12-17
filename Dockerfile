FROM python:3.11-slim

# OpenCV + PaddlePaddle runtime deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        ccache \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir gunicorn

COPY . .

RUN mkdir -p uploads outputs

ENV OCR_LANG=en \
    PYTHONUNBUFFERED=1

EXPOSE 5000

# One worker: each process loads its own copy of the OCR models.
CMD ["gunicorn", "-w", "1", "--threads", "4", "--timeout", "120", \
     "-b", "0.0.0.0:5000", "app:app"]
