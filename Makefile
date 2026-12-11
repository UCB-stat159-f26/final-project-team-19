# STAT 159 Final Project, Team 19
# Usage:
#   make env    create the conda env from environment.yml, or update it if it exists
#   make data   download raw BPD Transparency Hub data into data/raw/ (skips files already there)
#   make test   run the pytest suite
#   make all    download data if needed, then execute every notebook in numeric order

ENV_NAME := bpd-final
NOTEBOOKS := $(sort $(wildcard notebooks/[0-9][0-9]_*.ipynb))

.PHONY: env data test all clean

env:
	@if conda env list | grep -qE "^$(ENV_NAME)[[:space:]]"; then \
		echo "Updating existing env $(ENV_NAME)"; \
		conda env update --name $(ENV_NAME) --file environment.yml --prune; \
	else \
		echo "Creating env $(ENV_NAME)"; \
		conda env create --file environment.yml; \
	fi
	conda run -n $(ENV_NAME) python -m ipykernel install --user --name $(ENV_NAME) --display-name "Python ($(ENV_NAME))"

data:
	python -m src.fetch_data

test:
	python -m pytest -q tests

all: data
	@for nb in $(NOTEBOOKS); do \
		echo "=== Running $$nb ==="; \
		jupyter nbconvert --to notebook --execute --inplace \
			--ExecutePreprocessor.timeout=1200 "$$nb" || exit 1; \
	done

clean:
	rm -rf outputs/figures/*.png outputs/tables/*.csv
