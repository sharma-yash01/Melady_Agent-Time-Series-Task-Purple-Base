FROM python:3.11-slim

# Environment defaults for A2A-compliant TimeSeries Purple Agent
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AGENT_HOST=0.0.0.0 \
    AGENT_PORT=9019 \
    PURPLE_AGENT_MODEL=openai/gpt-4o \
    PURPLE_AGENT_TEMPERATURE=0.0 \
    PURPLE_AGENT_MAX_TOKENS=4000

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Copy agent code
COPY purple_agent.py prompt_engine.py prompt_processor.py agent_card.toml ./

# Copy and make entrypoint executable
COPY docker-entrypoint.sh ./
RUN chmod +x docker-entrypoint.sh

LABEL org.opencontainers.image.source="https://github.com/sharma-yash01/Melady_Agent-TS-Base-Purple" \
      org.opencontainers.image.description="Baseline Time Series Purple Agent (A2A-compliant) - no tools, extensible" \
      org.opencontainers.image.licenses="MIT"

# Entrypoint runs purple_agent.py with --host/--port/--card-url
ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["--host", "0.0.0.0", "--port", "9019"]

