ARG PYTHON_IMAGE=python:3.11.2-slim-bullseye
FROM ${PYTHON_IMAGE}
WORKDIR /app
COPY cuelattice/ cuelattice/
COPY example.py ./
RUN python -c 'import sys; assert sys.version_info[:3] == (3, 11, 2)' \
    && python -m compileall -q cuelattice example.py
CMD ["python", "-B", "-m", "cuelattice", "all"]
