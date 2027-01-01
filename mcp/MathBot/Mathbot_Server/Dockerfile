
FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY mathbot_server_mcp_1.3.py .

EXPOSE 18000

CMD ["python", "-u", "mathbot_server.py"]
