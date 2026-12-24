.PHONY: run demo ingest test bench docker

run:            ## Serve the bundled demo corpus
	uvicorn app.main:app --port 8000

ingest:         ## Ingest sample_docs/ (override: make ingest DOCS=my_folder)
	python -m app.ingest $(or $(DOCS),sample_docs/)

demo: ingest    ## Ingest samples and serve them
	CORPUS_PATH=data/corpus/custom_corpus.json uvicorn app.main:app --port 8000

test:
	pytest -q

bench:
	python bench/latency.py

docker:
	docker compose up --build
