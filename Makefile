.PHONY: install data lint test validate train gate ci register serve

install:
	python3 -m pip install -r requirements.txt
	python3 -m pip install --no-deps -e ".[dev]"

data:
	rul-fetch

lint:
	ruff check src scripts tests

test:
	pytest -q

# The data contract and the frozen holdout's SHA-256 (D-03, D-11)
validate:
	rul-validate

train:
	rul-train

# The quality gate and the reproduction check (ADR 0003, ADR 0002)
gate:
	rul-gate

# Session 05: lint, tests, data validation, then the gate, in that order. CI runs this on every push.
ci: lint test validate train gate

# Train, then register that run: refused unless it passed the gate, from committed code, on linux/amd64 (D-15)
register: train
	rul-registry register

serve:
	uvicorn engine_rul.service:app --port 8000
