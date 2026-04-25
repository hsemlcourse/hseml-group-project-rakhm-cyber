FROM python:3.10-slim

WORKDIR /app

# Устанавливаем зависимости отдельным слоем для кэширования
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем исходный код
COPY . .

# По умолчанию — подготовка датасета
CMD ["python", "-m", "src.prepare_dataset"]
