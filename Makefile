PYTHON ?= python

.PHONY: ci lint test validate gate experiments monitor
# Recursive targets enforce this order even when make is given -j.
ci:
	$(MAKE) lint
	$(MAKE) test
	$(MAKE) validate
	$(MAKE) gate

lint:
	$(PYTHON) -m ruff check src tests

test:
	$(PYTHON) -B -m pytest -p no:cacheprovider -v

validate:
	$(PYTHON) -B -m late_delivery.holdout

gate:
	$(PYTHON) -B -m late_delivery.gate

experiments:
	$(PYTHON) -B -m late_delivery.entry2 --all

monitor:
	MPLCONFIGDIR=/tmp/late-delivery-matplotlib $(PYTHON) -B -m late_delivery.monitor_drift
