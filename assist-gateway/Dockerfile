ARG PYTHON_REF=3.14-slim
FROM python:${PYTHON_REF} AS base
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY gateway.py car.py ./

FROM base AS test
RUN pip install --no-cache-dir pytest pytest-asyncio
COPY test_gateway.py .
RUN pytest -q -p no:cacheprovider -o asyncio_mode=auto && touch /tested

FROM base
# Copying from the test stage makes the build fail when a test fails.
COPY --from=test /tested /tested
USER nobody
EXPOSE 8020
CMD ["python", "gateway.py"]
