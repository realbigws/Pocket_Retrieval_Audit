# Checks for the released package. `make check` must pass before any commit.
PY ?= python3

.PHONY: check check-data check-json check-py bundle

check: check-data check-json check-py
	@echo "ALL CHECKS PASSED"

check-data:
	@echo "== supplementary data (SD13 checksums)"
	@$(PY) scripts/check_data.py

check-json:
	@echo "== splits and benchmark cards"
	@$(PY) scripts/check_json.py

check-py:
	@echo "== python syntax"
	@$(PY) -m compileall -q code supplementary_data/SD12_code >/dev/null && echo "[ok]   python syntax"

bundle:
	@git bundle create ../pocket-retrieval-audit.bundle --all
