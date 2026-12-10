# Pre-submission checks. `make check` must pass before any commit that changes
# the manuscript, the supplementary data or the analysis code.
PY ?= python3

.PHONY: check check-tex check-data check-json check-py bundle sync-sd check-sd-mirror

check: check-tex check-data check-json check-py check-sd-mirror
	@echo "ALL CHECKS PASSED"

check-tex:
	@echo "== manuscript consistency"
	@cd manuscript && bash check_consistency.sh
	@echo "== latex lint"
	@$(PY) scripts/check_tex_lint.py

check-data:
	@echo "== supplementary data"
	@$(PY) scripts/check_data.py

check-json:
	@echo "== splits and cards"
	@$(PY) scripts/check_json.py

check-sd-mirror:
	@echo "== supplementary-data mirror"
	@$(PY) scripts/check_sd_mirror.py

sync-sd:
	@bash scripts/sync_docs_sd.sh

check-py:
	@echo "== python syntax"
	@$(PY) -m compileall -q code >/dev/null && echo "[ok]   python syntax"

bundle:
	@git bundle create ../pocket-retrieval-$$(date +%Y%m%d).bundle --all
