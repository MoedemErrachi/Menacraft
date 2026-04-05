from __future__ import annotations

from pathlib import Path
import os
import warnings

warnings.filterwarnings(
	"ignore",
	message=r"You are sending unauthenticated requests to the HF Hub.*",
)

try:
	from huggingface_hub.utils import logging as hf_logging

	hf_logging.set_verbosity_error()
except Exception:
	pass


def _load_backend_env() -> None:
	env_path = Path(__file__).resolve().parents[1] / ".env"
	if not env_path.exists():
		return

	try:
		from dotenv import load_dotenv

		load_dotenv(env_path, override=False)
		return
	except Exception:
		# Fallback parser keeps startup resilient if python-dotenv is missing.
		pass

	try:
		for raw_line in env_path.read_text(encoding="utf-8").splitlines():
			line = raw_line.strip()
			if not line or line.startswith("#") or "=" not in line:
				continue
			key, value = line.split("=", 1)
			os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
	except Exception:
		# Ignore malformed .env content and continue with process env.
		return


_load_backend_env()
