# Contributing

Thanks for your interest. This is a small, deliberately framework-light project
(the RAG mechanics stay visible on purpose), so contributions that keep it
simple and well-explained are especially welcome.

## Development setup

See the [README](README.md) for full setup. In short:

```bash
# Database
docker compose up -d db

# API (Python 3.11+)
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash); elsewhere: .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
uvicorn api.main:app --reload

# Frontend
cd web && npm install && npm run dev
```

## Before opening a pull request

- **Run the tests:** `python -m pytest` (they need no database or API key).
- **Build the frontend:** `cd web && npm run build` (this also type-checks).
- Keep changes focused; one logical change per PR.
- Update the docs when behavior changes: [`docs/architecture.md`](docs/architecture.md)
  is the living reference, and [`docs/concepts.md`](docs/concepts.md) holds the
  concept notes referenced from code comments.

## Code style

- **All code and identifiers are in English**, including comments. Comments
  should explain the *why*, not restate the *what*.
- **Python:** type hints on public functions, small focused modules, standard
  library and the existing dependencies before adding new ones. No heavy
  frameworks (e.g. no LangChain) — that is a design choice, not an oversight.
- **TypeScript/React:** functional components, no new state libraries; match the
  existing style in `web/src`.
- Prefer clear names and short functions over cleverness.

## Reporting bugs and requesting features

- Open a GitHub issue with clear steps to reproduce or a concrete use case.
- **Do not attach real, sensitive documents.** Use redacted or synthetic samples.
- For security issues, follow [SECURITY.md](SECURITY.md) instead of opening a
  public issue.

## License

By contributing, you agree that your contributions are licensed under the
project's [MIT License](LICENSE).
