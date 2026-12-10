# Build the CPU smoke test with --target cpu. The default target is Linux x86-64 CUDA.
FROM scratch AS source
COPY . /app/

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS cpu
WORKDIR /app
ENV PYTHONPATH=/app RAY_TRAIN_V2_ENABLED=1 RAY_USAGE_STATS_ENABLED=0 PYTHONUNBUFFERED=1
COPY training/runtime.lock /tmp/runtime.lock
RUN python -m pip install --no-cache-dir --only-binary=:all: -r /tmp/runtime.lock && \
    python -m pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 && \
    python -m pip check && python -c 'import torch, ray, h5py'
COPY --from=source /app/ /app/
CMD ["python", "-m", "training.smoke"]

FROM pytorch/pytorch@sha256:b85566342b86d13a67712e9315d40cdc2dad7f8d86df1aff3831f80835edbcca AS gpu
WORKDIR /app
ENV PYTHONPATH=/app:/opt/scan:/opt/deps RAY_TRAIN_V2_ENABLED=1 RAY_USAGE_STATS_ENABLED=0 PYTHONUNBUFFERED=1
COPY training/runtime.lock /tmp/runtime.lock
RUN python -m pip install --target /opt/deps --no-cache-dir --only-binary=:all: -r /tmp/runtime.lock
# The frozen model imports only the compiled selective scan operator.
ADD --checksum=sha256:7a67070c1e7e99c95abd1319623f044e8a1b3fb46f774bfdea949f0a4fc79638 https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1%2Bcu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl /tmp/scan.zip
RUN python -c 'import zipfile; z = zipfile.ZipFile("/tmp/scan.zip"); name, = [n for n in z.namelist() if n.startswith("selective_scan_cuda.") and n.endswith(".so")]; z.extract(name, "/opt/scan")' && \
    python -c 'import torch, ray, h5py, selective_scan_cuda; assert torch.__version__.split("+")[0] == "2.10.0" and torch.version.cuda == "12.8"'
COPY --from=source /app/ /app/
CMD ["python", "-m", "training.reproduce", "--dry-run"]
