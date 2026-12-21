.PHONY: install train test lint notebooks app clean

install:
	pip install -e ".[dev,app]"

train:            ## retrain, evaluate and save models/ (model, metrics.json, intervals)
	python -m insurance_cost.train

test:
	pytest -q

lint:
	ruff check src tests app

notebooks:        ## re-execute both notebooks in place (regenerates reports/figures)
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_EDA.ipynb
	jupyter nbconvert --to notebook --execute --inplace notebooks/02_Modeling.ipynb --ExecutePreprocessor.timeout=900

app:
	streamlit run app/streamlit_app.py

clean:
	rm -rf .pytest_cache .ruff_cache src/*.egg-info
