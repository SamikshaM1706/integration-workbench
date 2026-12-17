# integration-builder

A Python CLI that fetches API documentation from a URL, sends the extracted docs and requested goals to a swappable single-function LLM client, validates the generated code, and writes a ready-to-use integration package into `./out/<app>/`.

## Installation

```bash
pip install -e ".[dev]"
```

## Configuration

Set your LLM API key (and optionally model/base URL) in environment variables:

- `LLM_API_KEY`: API key for your LLM provider (also falls back to `OPENAI_API_KEY` or `GEMINI_API_KEY`)
- `LLM_MODEL`: Optional generator model name override (can also be passed via `--model`)
- `REVIEWER_LLM_MODEL`: Optional second-pass reviewer model override (can also be passed via `--reviewer-model`; defaults automatically to a different model from the generator)
- `LLM_BASE_URL`: Optional OpenAI-compatible base URL (defaults to OpenAI or Gemini's OpenAI-compatible endpoint when `GEMINI_API_KEY` is used)

To swap the model or provider SDK in code, edit only `call_llm()` in `src/integration_builder/llm.py`.

## Usage (Calendly Test Case)

```bash
export LLM_API_KEY="your-api-key"

integration-builder \
  --url https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer \
  --goals auth "list users" "usage data" \
  --app calendly
```

To inspect documentation extraction without calling the LLM:

```bash
integration-builder \
  --url https://developer.calendly.com/api-docs/4b402d5ab3edd-calendly-developer \
  --goals auth "list users" "usage data" \
  --dry-run
```

## Generated Output (`./out/<app>/`)

Each generated package includes:

- `client.py`: Reusable `requests.Session`, auth read from environment variables, explicit timeouts, exponential backoff retries, `Retry-After` handling on HTTP `429`, and structured JSON logging (with secrets and PII masked).
- `sync.py`: `fetch_users` and `fetch_usage` with pagination and an explicit `max_pages` cap.
- `README.md`: Setup, environment variables, and usage examples.
- `requirements.txt` and `__init__.py`.

## Static Security Scanner

Before finishing, the CLI runs `integration_builder.scanner` across the generated Python files and refuses to complete (exit code `1`) if any rule fails:

- `only_get_requests`: Only `GET` HTTP requests are allowed (no `POST`/`PUT`/`PATCH`/`DELETE`).
- `no_hardcoded_secrets`: No hardcoded API keys, tokens, passwords, or `Authorization` literals.
- `only_vendor_api_host`: All URLs in code must target only the vendor's API host.
- `max_pages_present`: `max_pages` pagination cap must be defined and enforced.
- `backoff_present`: Exponential backoff and `sleep` retry logic must be present.
- `no_raw_email_logging`: No unmasked email addresses or raw email fields in logs/prints.

## Second-Pass LLM Reviewer

After the static scanner passes, `integration_builder.reviewer` runs a second LLM call using a **different model** from the generator, comparing the fetched API docs against the generated code and returning JSON findings (`wrong_endpoint`, `missing_pagination`, `wrong_auth_header`, `risky_behavior`). If the reviewer marks the integration unapproved, the CLI exits with code `1`.

## Sandbox Verification & Production Gate

Run the generated integration against the built-in local mock Calendly server (12 paginated fake users, 50 paginated events, 1 forced HTTP `429`, non-`GET` detection, and masked email output):

```bash
integration-builder sandbox --app-dir ./out/calendly
```

Production runs are gated on three conditions: (1) sandbox passed, (2) `--approved-by` provided, and (3) a dry run of at least 50 records completed:

```bash
integration-builder production --app-dir ./out/calendly --approved-by "<your-name>"
```

## Streamlit Web UI

Launch the 4-step web UI (`Source` → `Generate` → `Sandbox` → `Production` with the persistent right-hand `Guardrails` panel):

```bash
integration-builder ui
# or:
streamlit run src/integration_builder/ui.py
```

When no LLM API key environment variable is set, the UI uses the built-in mock LLM so the full 4-step flow can be exercised immediately.

## Running Tests

```bash
pytest
```

## Web UI

```bash
integration-builder ui
```

Four steps (Source, Generate, Sandbox, Production) with a persistent Guardrails panel.
Production unlocks only after the scan passes, the sandbox passes, and a second admin approves.

## Demo mode

If no LLM API key is set, the UI and sample output use a deterministic **mock LLM**.
Set `LLM_API_KEY` (or `OPENAI_API_KEY` / `GEMINI_API_KEY`) for live generation.
See `sample_output/calendly/` for a reference run.
