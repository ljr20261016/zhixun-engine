FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY sdk /opt/contest-harness
RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.13.1 /opt/contest-harness
COPY app /app
USER 65534:65534
ENTRYPOINT ["python3", "/app/harness.py"]
