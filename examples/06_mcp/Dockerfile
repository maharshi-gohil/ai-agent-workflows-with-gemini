FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir "mcp==2.3.0"

COPY 06_http_server.py .

ENV MCP_HOST=0.0.0.0
ENV PYTHONUNBUFFERED=1

EXPOSE 8000 

CMD ["python", "06_http_server.py"]