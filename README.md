# MEDNEXUS AI
Research prototype, not a clinical device. Use only public/de-identified research material. Regex redaction is incomplete; never upload real patient data. Citation checking verifies IDs only, not entailment. No authentication; localhost only.

## Windows local setup (PowerShell, Python 3.11)
Install Ollama and run `ollama pull qwen2.5:1.5b`. Keep Ollama running.
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest
python datasets_import.py
uvicorn api:app --port 8000
```
In another terminal activate the environment and run `streamlit run ui.py`. Open http://localhost:8501. Stop the API before running the importer again (local Qdrant locks its index).

## Docker alternative
With Ollama running on Windows and Docker Desktop running Linux containers, execute `docker compose up --build`. Open http://localhost:8501. Import public data with `docker compose exec api python datasets_import.py` after Qdrant starts. If Ollama is unreachable, check host binding and firewall; do not expose Ollama publicly.

## GPU experiments
On Colab GPU, upload and extract this archive, change to its directory, install requirements, then run `python train_lora.py`. This trains LoRA, not QLoRA; adapter integration into serving is not automatic. For vision, use `from vision import describe; print(describe('public_example.png'))`. Vision is standalone, not wired to the UI. PubMedQA is used by importer and training; do not evaluate retrieval against the same indexed/training records as if held out. MedQA and VQA-RAD are suggested independent benchmarks, not integrated loaders. Review dataset/model licenses.

## Scope
Implemented: dense biomedical retrieval, PDF text extraction, cited generation, API/local LLM configuration, fictional tabular simulator, standalone VLM and LoRA experiment, unit tests. Not implemented: GAN/VAE/diffusion, hybrid search, agent orchestration, clinical validation, production authentication, full monitoring, benchmark suite. No model downloads or live inference were tested in the build environment.
