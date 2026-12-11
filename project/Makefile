HW2_DATA ?= data/hw2
DATA ?= data/raw
PYTHON ?= python

.PHONY: requirements train predict
requirements:
	$(PYTHON) -m pip install -r requirements.txt
train:
	$(PYTHON) solution.py $(DATA) --train-catboost --hw2-data $(HW2_DATA)
predict:
	$(PYTHON) solution.py --submission_file=submission.csv $(DATA)
