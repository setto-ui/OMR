FROM python:3.11-slim

# Cài thư viện hệ thống cho OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements trước để tận dụng Docker cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy toàn bộ code
COPY app4.py chamdiem.py gradeall2.py index.html ./

# best_model.pth nặng 26MB — copy riêng
COPY best_model.pth .

EXPOSE 8000

CMD ["python", "app4.py"]
