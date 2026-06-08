FROM python:3.12-slim

RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/work

COPY . /app/work

RUN pip install --upgrade pip
RUN pip install .

CMD ["bash"]