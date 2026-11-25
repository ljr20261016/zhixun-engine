FROM zhixun-harness:v5 AS installed_dependencies
FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY --from=installed_dependencies /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=installed_dependencies /opt/contest-harness /opt/contest-harness
COPY app /app
USER 65534:65534
ENTRYPOINT ["python3", "/app/harness.py"]
