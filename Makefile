.PHONY: install seed run mcp test eval docker
install: ; pip install -r requirements.txt
seed:    ; python -m aegisiq.data.seed
run:     ; uvicorn aegisiq.api.main:app --reload
mcp:     ; python -m aegisiq.mcp_server
test:    ; pytest -q
eval:    ; python -m aegisiq.evaluation.run_eval --gate --out data/eval_report.json
docker:  ; docker compose up --build
