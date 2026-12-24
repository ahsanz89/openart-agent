# CPU image by default (API plus preview renderer).
# With AI models: docker build --build-arg EXTRAS=models -t openart-agent:gpu .
FROM python:3.12-slim

ARG EXTRAS=""
WORKDIR /app
RUN useradd --create-home --uid 10001 agent && mkdir -p /data /models && chown agent /data /models
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".${EXTRAS:+[$EXTRAS]}"

ENV OPENART_DATA_DIR=/data HF_HOME=/models
USER agent
VOLUME ["/data", "/models"]
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["openart-agent", "serve", "--host", "0.0.0.0", "--port", "8000"]
