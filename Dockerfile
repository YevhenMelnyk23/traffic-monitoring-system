FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 MPLBACKEND=Agg STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app
COPY . .
RUN pip install --no-compile --no-cache-dir -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "ui/app.py", "--server.address=0.0.0.0"]
