FROM python:3.11-slim

ENV PORT 11536
EXPOSE 11536

RUN mkdir -p usr/src/app
WORKDIR /usr/src/app

COPY . .

RUN pip install --no-cache-dir -r requirements.txt

CMD ["python", "uvicorn", "main:src.embedding_service.main", "--host", "0.0.0.0", "--port", "11536"]