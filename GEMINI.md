# Agentic AI Supervisory HVAC Control — Workspace Rules

Full architecture, parameters, and deliverables live here:
@[Project Spec](docs/PROJECT_SPEC.md)

## Hard Repo Conventions
- Active testbed: local Docker BOPTEST at `http://127.0.0.1:8000` (`bestest_hydronic_heat_pump`, `dt = 900` s).
- Never read, modify, print, or commit `.env` or `GEMINI_API_KEY`.
- Do not change existing baseline logs (`logs/pi_baseline.csv`, `logs/week1_checkpoint.jsonl`) unless explicitly asked.
- All custom controllers (Custom RBC, RC MPC, Guardrailed LLM) must route through the shared `controllers/pi_controller.py` ($K_p=0.5, K_i=0.0001, I_{\max}=10000$) and 4-layer `controllers/guardrails.py`.
- Keep Built-In BOPTEST RBC (`harness/test_boptest.py`) untouched as the external literature reference.

## Coding & Verification Style
- Write clean, modular Python runnable from root via `python -m <package>.<module>`.
- Add concise inline comments explaining *why* each control, safety, and API decision exists.
- Include a short `if __name__ == "__main__":` self-test in every new controller or verifier module.
- Before editing multiple files, propose a brief plan and wait for confirmation; run `git status` / unit tests after each batch.