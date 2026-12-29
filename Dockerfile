FROM python:3.11-slim
RUN useradd -m -u 1000 app
WORKDIR /srv
# The last two keep memory under the free host's 512 MB.
ENV PYTHONUNBUFFERED=1 MODEL_CACHE_DIR=/srv/models MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/__init__.py app/config.py app/
COPY app/rag/__init__.py app/rag/models.py app/rag/
# Bake the models in, so a cold start downloads nothing.
RUN python -c "from app.rag import models; models.warm_up(); models.rerank('a', ['a'])"
COPY . .
# Bake the vector index in too: free hosts wipe local files on every restart.
RUN python -m app.rag.ingest
RUN chown -R app /srv
USER app
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers"]
