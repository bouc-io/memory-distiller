# Memory Distiller

The Memory Distiller is a Python-based component effectively serving as the "Hippocampus" of the bouc.io AI assistant platform. Its primary purpose is to process raw interaction logs (chat transcripts or agent traces), distill them into atomic, meaningful memories, scoring them for confidence and importance, and forwarding them to the long-term memory store.

## Architecture

The Distiller operates as a pipeline:
1.  **Segmentation**: Breaks raw text into discrete semantic events.
2.  **Worthiness Detection**: Filters out noise (chitchat, temporary context) to find memory-worthy items.
3.  **Synthesis**: Rewrites events into self-contained, declarative memory statements.
4.  **Scoring**: Assigns confidence (correctness) and importance (impact) scores.
5.  **Deduplication**: Removes redundant information.
6.  **Integration**: Maps data to the Memory API schema and POSTs it for storage.

It uses **Ollama** (or the provider assigned in admin-api-server) as the LLM backend for all
semantic processing.

## API

agent-api-server calls the distill endpoint after a run. The request carries a source (a chat or
an agent assignment) and, optionally, the transcript text; when the text is omitted the distiller
fetches the transcript from agent-api-server itself. The request and response schemas are
documented in the aggregated API docs at `https://api.<CLUSTER_DOMAIN>/v1/api-docs`.

## Configuration

The application is configured via environment variables. Copy `.env.example` to `.env` to get
started; every variable is listed and commented there.

The caller's token is sent to the LLM endpoint only when its host ends with
`.svc.cluster.local`; for any other host it is withheld and `llm_auth_withheld` is logged with
the host.

## Setup & Running

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.ai/) running, with the model you configure pulled.

### Local Development

1.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run Application**
    ```bash
    uvicorn main:app --reload --port 8000
    ```

### Docker

1.  **Build Image**
    ```bash
    docker build -t memory-distiller .
    ```

2.  **Run Container**
    ```bash
    docker run -p 8000:8000 --env-file .env memory-distiller
    ```

## Logic Mapping

The distiller maps its internal memory types to the Memory API categories as follows:

| Distiller Type | Memory API Category |
| :--- | :--- |
| `semantic` | `fact` |
| `episodic` | `context` |
| `procedural` | `instruction` |

Importance scores (0.0 - 1.0) are mapped to:
- `critical`: >= 0.9
- `high`: >= 0.7
- `medium`: >= 0.4
- `low`: < 0.4

## Prompts

All prompt text lives in `prompts/*.md`, one file per stage, loaded by `prompts.py` at
import time. **Prompts are not configurable at runtime.** The `PROMPT_SEGMENTATION`,
`PROMPT_WORTHINESS`, `PROMPT_SYNTHESIS`, `PROMPT_SCORING`, `PROMPT_COMBINED_EVAL` and
`SYSTEM_PREAMBLE` environment overrides were removed on purpose: with any of them set, the
reported `promptset_hash` described text that was not what ran, which silently invalidates
an eval baseline.

Editing a prompt:

1. Edit the `.md` file under `prompts/`.
2. Bump `version` in its frontmatter, and `prompts/promptset.json` if the change is
   meaningful.
3. `python prompts.py --write-lock` to regenerate `prompts/promptset.lock.json`.
4. `python -m pytest -q` to confirm the drift gate passes.
5. Commit the markdown and the regenerated lock together.

`tests/test_prompts.py::TestDriftGate` fails when the markdown no longer matches the
committed lock, which is what catches a prompt edit that shipped without a version bump.
A running deployment exposes read-only prompt inspection endpoints to bouc.io staff roles
(see the API docs).

Full design, including the inventory and the known divergences preserved on purpose:
[PROMPT_MANAGEMENT.md](../../agent/agent-api-server/PROMPT_MANAGEMENT.md)

## Quality Gates

```bash
ruff check .            # lint
ruff check . --fix      # auto-fix what is mechanically fixable
ruff format .           # format, write
ruff format --check .   # format, check only
python -m pytest -q     # unit tests
```

CI runs `lint` and `unit-test` from the shared `bouc-io/ci-templates` project
(`python.yml`). Ruff replaces flake8, black, and isort in one tool; its configuration
lives in `pyproject.toml`.

- **Both lint and format gate the pipeline.** Like the Node repos, the gate
  is simply "stays clean": ruff currently reports zero findings.
- **`E501` (line too long) is disabled on purpose.** `ruff format` already enforces line
  length everywhere it can. The only lines that exceeded it were inside strings it cannot
  split: long log and error messages in `assignment_config_client.py` and `main.py`.
  Prompt text lives in `prompts/*.md`, which ruff does not lint.
- **`ruff format` is idempotent**, so unlike the prettier-based repos a single pass is
  enough.
- Unit tests must stay free of live dependencies. Anything needing a running memory-api,
  agent-api, or LLM belongs in a local integration run, not CI.

## License

[Elastic License 2.0](./LICENSE) — source-available; not OSI open source.
