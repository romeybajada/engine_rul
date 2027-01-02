.PHONY: install data lint test validate train gate ci register serve kg-build kg-count kg-check kg-validate kg-release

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
# Session 08: the knowledge layer is checked after the data and before the (slow) training.
# Entry 3, task 14: the data and the knowledge before the tests, so that a run that fails on bad data or bad knowledge
# stops at the check that names it, not at a test that repeats it.
ci: lint validate kg-check kg-validate test train gate

# Train, then register that run: refused unless it passed the gate, from committed code, on linux/amd64 (D-15)
register: train
	rul-registry register

serve:
	uvicorn engine_rul.service:app --port 8000

# Sessions 07-08 (ADR 0004): the knowledge layer as a release, in the store kg/build/cmapss.nt.
kg-build:
	rul-kg build

kg-count:
	rul-kg count

# Build from nothing, build again, require the same SHA-256, answer the competency questions from the store.
kg-check:
	rul-kg check

# The store against the shapes in kg/shapes.ttl.
kg-validate:
	rul-kg validate

# A release is an annotated tag on a commit whose checks pass, recording the store's fingerprint. Never reused.
KG_VERSION := $(shell sed -n 's/^version: "\(.*\)"$$/\1/p' kg/schema.yaml)
kg-release: kg-check kg-validate
	@git diff --quiet HEAD || { echo "Commit your changes before releasing the knowledge."; exit 1; }
	git tag -a kg-v$(KG_VERSION) -m "Engine knowledge $(KG_VERSION); store sha256 $$(shasum -a 256 kg/build/cmapss.nt | cut -c1-16)"
	@echo "Push the tag with: git push origin kg-v$(KG_VERSION)"
