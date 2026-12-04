.PHONY: test run docker-build docker-run

PYTHON ?= python

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

run:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v
	PYTHONPATH=src $(PYTHON) -m voice_guard audit --calls 100000 --seed 42 --ledger-out /tmp/yubi_audit_ledger.jsonl

docker-build:
	docker build -t yubi-voice-guard:latest .

docker-run: docker-build
	docker run --rm yubi-voice-guard:latest
