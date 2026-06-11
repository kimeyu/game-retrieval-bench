.PHONY: install test lint fetch

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .

fetch:
	python -m game_retrieval_bench.fetch_corpus
