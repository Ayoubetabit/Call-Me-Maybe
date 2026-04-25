run:
	uv run python3 test.py

install:
	pip install uv

sync:
	UV_CACHE_DIR=$(UV_CACHE_DIR) \
	UV_PROJECT_ENVIRONMENT=$(UV_PROJECT_ENVIRONMENT) \
	uv sync
