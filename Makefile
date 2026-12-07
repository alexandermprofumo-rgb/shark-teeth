.PHONY: start app worker stop migrate

PYTHON := .venv/bin/python
UVICORN := .venv/bin/uvicorn

# Start both processes
# Runs the worker in the background and the review app in the foreground.
# Ctrl-C stops the app; the worker continues until 'make stop'.
start:
	@echo "Starting ingestion worker (background) + review app (foreground)..."
	@$(PYTHON) -m shark_teeth.worker &
	@$(MAKE) app

# Individual processes
app:
	$(UVICORN) shark_teeth.review_app.server:app \
		--host 127.0.0.1 --port 8001 --reload

worker:
	$(PYTHON) -m shark_teeth.worker

# Stop both
stop:
	@pkill -f "python -m shark_teeth.worker"  2>/dev/null || true
	@pkill -f "uvicorn.*shark_teeth"           2>/dev/null || true
	@echo "Stopped."
