# Denovo-Pinal Web Apps (Gradio + FastAPI)

This directory contains the Gradio frontends, unified FastAPI dispatcher, and GPU inference workers for both:

1. **Pinal** (`app/frontends/pinal_app.py`): *De novo* functional protein design from natural language instructions.
2. **SaProt-T / SaProt-O** (`app/frontends/saprot_app.py`): Structure- and text-guided protein sequence design and editing.

Both web apps reuse the core models and utilities in `models/`, `utils/design_utils.py`, and `utils/foldseek_utils.py` without duplicating model code.

## Directory Layout

```text
app/
├── .env.example                     # Configuration template (copy to app/.env)
├── config.py                        # Loads app/.env and exposes typed settings
├── requirements.txt                 # Extra dependencies for web frontends/backends
├── common/
│   ├── design_service.py            # PinalService and SaProtService wrappers
│   ├── evaluate_utils.py            # Optional ProTrek scorer (local / api / off)
│   ├── formatting.py                # Markdown tables and per-request TSV export
│   └── net_utils.py                 # IP/port discovery and worker state flags
├── backend/
│   ├── server_manager.py            # Unified FastAPI router (/design & /SequenceDesign)
│   └── workers/
│       ├── pinal_worker.py          # GPU worker for Pinal (+ optional ProTrek)
│       └── saprot_worker.py         # GPU worker for SaProt-T and SaProt-O
├── frontends/
│   ├── pinal_app.py                 # Gradio UI for Pinal (default port 7860)
│   └── saprot_app.py                # Gradio UI for SaProt-T/O (default port 7720)
└── scripts/
    ├── common_env.sh                # Shared .env loader, conda helper, SSH tunnel helper
    ├── launch_pinal_worker.sh       # Launch Pinal GPU worker
    ├── launch_pinal_frontend.sh     # Launch manager + Pinal frontend (+ optional SSH tunnel)
    ├── launch_saprot_worker.sh      # Launch SaProt-T/O GPU worker
    └── launch_saprot_frontend.sh    # Launch manager + SaProt-T/O frontend (+ optional SSH tunnel)
```

## Setup

1. Install base dependencies from the repository root (`pip install -r requirements.txt`) and web app dependencies:

```bash
pip install -r app/requirements.txt
```

2. Create your local environment file from the template (`app/.env` is ignored by git):

```bash
cp app/.env.example app/.env
```

3. Edit `app/.env` to match your environment:
   - **Model weights**: `PINAL_MODEL_ROOT`, `T2struct_NAME`, `DEFAULT_MODEL_T2STRUCT`, `SAPROT_T_NAME`, `SAPROT_O_NAME`
   - **Optional ProTrek scoring**: set `PROTREK_MODE` to `local` (with `PROTREK_REPO_DIR` and `PROTREK_WEIGHT_DIR`), `api`, or `off`
   - **Optional Foldseek / UniRef50 LMDB** (for SaProt-T/O): `FOLDSEEK_EXEC_PATH` and `UNIREF50_LMDB_PATH`
   - **Optional SSH reverse tunnel**: set `SSH_HOST`, `SSH_USER`, `SSH_PASSWORD`, `PINAL_SSH_REMOTE_PORT`, `SAPROT_SSH_REMOTE_PORT` (leave `SSH_HOST` empty for local-only launch)

## Running the Apps

Run all commands from the `Denovo-Pinal` repository root.

### Pinal App

```bash
# 1. Start one or more GPU workers
bash app/scripts/launch_pinal_worker.sh

# 2. Start the FastAPI manager + Gradio frontend (and SSH tunnel if SSH_HOST is set)
bash app/scripts/launch_pinal_frontend.sh
```

### SaProt-T / SaProt-O App

```bash
# 1. Start one or more GPU workers
bash app/scripts/launch_saprot_worker.sh

# 2. Start the FastAPI manager + Gradio frontend (and SSH tunnel if SSH_HOST is set)
bash app/scripts/launch_saprot_frontend.sh
```

> Note: Both frontends share `app/backend/server_manager.py` on `MANAGER_PORT` (default `7861`). If a manager is already listening on that port, the second frontend launch script automatically reuses it.
