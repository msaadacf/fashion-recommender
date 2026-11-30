# Local workflow on the synthetic sample for macOS/Linux. Run `make help`. On Windows use .\fr instead.
PY ?= python
export PYTHONPATH := src

help:
	@echo "make install   install everything for training + serving + tests"
	@echo "make sample    generate the synthetic H&M-format sample"
	@echo "make train     train + evaluate + export artifacts on the sample"
	@echo "make serve     run the API + web app at http://localhost:8080"
	@echo "make test      run tests"
	@echo "make docker    build the API image"

install:
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pip install -e . --no-deps

sample:
	$(PY) -m fashionrec.data.synth --out data/sample

train:
	$(PY) -m fashionrec.pipeline.train_all --config configs/sample.yaml

serve:
	ARTIFACTS_URI=artifacts/sample THUMBS_DIR=data/work_sample/thumbs \
	$(PY) -m uvicorn fashionrec.serving.app:app --port 8080 --reload

test:
	$(PY) -m pytest -q

docker:
	docker build -t fashionrec-api .

.PHONY: help install sample train serve test docker
