PY ?= .venv/bin/python
PIP ?= .venv/bin/pip
.PHONY: setup data train eval report all clean

PYTHON := .venv/bin/python
PIP := .venv/bin/pip

CONFIG ?= configs/smoke.yaml

setup:
	@# venv bootstrap: host may lack ensurepip and system pip may be PEP668-managed
	@if [ -d .venv ] && [ ! -x .venv/bin/python ]; then rm -rf .venv; fi
	@if [ ! -d .venv ]; then python3 -m venv --without-pip .venv; fi
	@if [ ! -x .venv/bin/pip ]; then python3 -c "import pathlib,urllib.request; p=pathlib.Path('.venv/get-pip.py'); p.parent.mkdir(parents=True,exist_ok=True); urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', p)"; .venv/bin/python .venv/get-pip.py; fi
	bash scripts/bootstrap_venv.sh
	$(PIP) install --upgrade pip setuptools wheel
	$(PIP) install -r requirements.txt

data: setup
	$(PYTHON) -m cbcis.data.download_coco --manifest data/manifests/coco2017.json --raw-dir data/raw --extract-dir data/coco --verify --skip-existing
	$(PYTHON) -m cbcis.data.sanity_check --coco-root data/coco --num-samples 100

train: setup
	$(PYTHON) -m cbcis.train --config $(CONFIG)

eval: setup
	$(PYTHON) -m cbcis.eval --config $(CONFIG)

report: setup
	$(PYTHON) -m cbcis.report --config $(CONFIG) --results-out artifacts/results.json --report-out artifacts/report.md

all: setup train eval report

clean:
	rm -rf runs artifacts/results.json artifacts/report.md
