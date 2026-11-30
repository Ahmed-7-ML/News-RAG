FROM python:3.11-slim

# Hugging Face Spaces runs containers as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface \
    PORT=7860
WORKDIR $HOME/app

COPY --chown=user requirements.txt requirements-local.txt ./
RUN pip install --no-cache-dir -r requirements-local.txt

COPY --chown=user . .

# Bake the embedding model + document embeddings into the image (fast cold starts)
RUN python scripts/build_embeddings.py

EXPOSE 7860 8000
CMD ["./start.sh"]
