import os
import re
from pathlib import Path

from .types.evaluation import EvaluationData

# Characters a file name can't hold, plus the `%` that escapes them, so two case names never share a file.
_ESCAPED_CHARACTERS = re.compile(r'[%/\\<>:"|?*\x00-\x1f]' if os.name == "nt" else r"[%/\x00]")


class LocalFileTaskResultStore:
    """Task result store backed by local JSON files.

    Saves one JSON file per case in the specified directory,
    using the case name as the filename. Characters that a filename can't hold
    are percent-encoded: `billing/refund` is saved as `billing%2Frefund.json`.
    """

    def __init__(self, directory: str | Path):
        self._directory = Path(directory)
        self._directory.mkdir(parents=True, exist_ok=True)

    def _path(self, case_name: str) -> Path:
        file_name = _ESCAPED_CHARACTERS.sub(lambda match: f"%{ord(match[0]):02X}", case_name)
        return self._directory / f"{file_name}.json"

    def load(self, case_name: str) -> EvaluationData | None:
        """Load a cached task result from a JSON file.

        Args:
            case_name: The name of the case to load results for.

        Returns:
            The cached EvaluationData if the file exists, None otherwise.
        """
        path = self._path(case_name)
        if not path.exists():
            return None
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            # Files saved before the encoding was fixed to UTF-8 use the platform's own.
            text = path.read_text()
        return EvaluationData.model_validate_json(text)

    def save(self, case_name: str, result: EvaluationData) -> None:
        """Save a task result to a JSON file.

        Args:
            case_name: The name of the case to save results for.
            result: The EvaluationData to save.
        """
        path = self._path(case_name)
        path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
