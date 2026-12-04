# Build

Use Python 3.13 and uv. Install with uv pip install -e ".[test,mcp]" -c manifests/test-requirements.txt, then run .venv/bin/python -m pytest -q -rs. Headless play additionally requires an owned game installation, .NET 9 and the pinned upstream checkout. See README.md and NATIVE_HOST.md.
