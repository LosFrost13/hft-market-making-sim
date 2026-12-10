.PHONY: install run test dashboard
install:
	pip install -r requirements.txt
run:
	python scripts/run_all.py
test:
	pytest -q
dashboard:
	streamlit run dashboard/app.py
