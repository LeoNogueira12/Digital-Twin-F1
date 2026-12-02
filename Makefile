PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

.PHONY: test calibrate crossval mpc sc snapshot loco podium causal strategy sensitivity

test:
	$(PYTEST) -q

calibrate:
	$(PYTHON) scripts/12_calibrate_engine.py

crossval:
	$(PYTHON) scripts/15_crossval_racewise.py

mpc:
	$(PYTHON) scripts/08_mpc.py --sc

sc:
	$(PYTHON) scripts/09_sc_model.py

snapshot:
	$(PYTHON) scripts/17_snapshot_and_loco.py

loco: snapshot

podium:
	$(PYTHON) scripts/13_podium_baselines.py

causal:
	$(PYTHON) scripts/18_causal_backtest.py

strategy:
	$(PYTHON) scripts/07_strategy_comparison.py --targets ZHO,GAS --cf-drivers ZHO,GAS,OCO --prefix level4_midfield

sensitivity:
	$(PYTHON) scripts/19_sensitivity.py
