PACKAGE_DIR=src


install:
	uv sync

run:
	uv run python3 -m $(PACKAGE_DIR)

clean:
	rm -rf __pycache__ */__pycache___

lint:
	uv run flake8 $(PACKAGE_DIR)
	uv run mypy --warn-return-any --warn-unused-ignores\
	       	--ignore-missing-imports --disallow-untyped-defs\
	       	--check-untyped-defs $(PACKAGE_DIR)

lint-strict:
	uv run flake8 $(PACKAGE_DIR)
	uv run mypy -p $(PACKAGE_DIR) --strict
