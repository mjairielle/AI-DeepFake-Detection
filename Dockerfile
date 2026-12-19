FROM node:22-slim AS frontend-builder

WORKDIR /build/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM rust:slim-bookworm AS rust-builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build/rust
COPY rust/ ./
RUN cargo build --release --manifest-path gan-math-rs/Cargo.toml \
    && cargo build --release --manifest-path security-core-rs/Cargo.toml \
    && cargo build --release --manifest-path pattern-math-rs/Cargo.toml \
    && cargo build --release --manifest-path metadata-core-rs/Cargo.toml

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOST=0.0.0.0 \
    PORT=5000 \
    DEBUG=false

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get -o Acquire::Check-Valid-Until=false -o Acquire::Check-Date=false update \
    && apt-get -o Acquire::Check-Valid-Until=false -o Acquire::Check-Date=false install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        libglib2.0-0 \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY analyzers ./analyzers
COPY learning_engine ./learning_engine
COPY static ./static
COPY --from=frontend-builder /build/static/dist ./static/dist
COPY api.py detector.py gan_math.py main.py media_utils.py metadata_core.py models.py pattern_math.py security.py security_core.py ./
COPY rust/gan-math-rs/python/gan_math_rs/__init__.py ./rust/gan-math-rs/python/gan_math_rs/__init__.py
COPY --from=rust-builder /build/rust/gan-math-rs/target/release/libgan_math_rs.so ./rust/gan-math-rs/python/gan_math_rs/_native.abi3.so
COPY rust/security-core-rs/python/security_core_rs/__init__.py ./rust/security-core-rs/python/security_core_rs/__init__.py
COPY --from=rust-builder /build/rust/security-core-rs/target/release/libsecurity_core_rs.so ./rust/security-core-rs/python/security_core_rs/_native.abi3.so
COPY rust/pattern-math-rs/python/pattern_math_rs/__init__.py ./rust/pattern-math-rs/python/pattern_math_rs/__init__.py
COPY --from=rust-builder /build/rust/pattern-math-rs/target/release/libpattern_math_rs.so ./rust/pattern-math-rs/python/pattern_math_rs/_native.abi3.so
COPY rust/metadata-core-rs/python/metadata_core_rs/__init__.py ./rust/metadata-core-rs/python/metadata_core_rs/__init__.py
COPY --from=rust-builder /build/rust/metadata-core-rs/target/release/libmetadata_core_rs.so ./rust/metadata-core-rs/python/metadata_core_rs/_native.abi3.so
COPY learning_data/.gitkeep ./learning_data/.gitkeep
COPY uploads/.gitkeep ./uploads/.gitkeep

RUN mkdir -p /app/learning_data /app/uploads \
    && useradd --create-home --uid 1000 --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/api/health" || exit 1

# One worker: SQLite learning store and in-process rate limits are not multi-process safe.
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 4 --timeout 180 api:app"]
