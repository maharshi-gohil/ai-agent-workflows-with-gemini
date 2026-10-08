import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
from google.genai import errors

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts/ask_question.py"


@pytest.fixture
def cli(monkeypatch, tmp_path):
    # Load the terminal script without executing main().
    spec = importlib.util.spec_from_file_location("ask_question", SCRIPT_PATH)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    # Replace real configuration and database access.
    database_path = tmp_path / "lancedb"
    database_path.mkdir()

    monkeypatch.setattr(script, "DATABASE_PATH", database_path)
    monkeypatch.setattr(script, "load_dotenv", Mock())
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    table = Mock()
    database = Mock()
    database.open_table.return_value = table
    monkeypatch.setattr(script.lancedb, "connect", Mock(return_value=database))

    # Replace the real Gemini client with a context manager.
    client_manager = MagicMock()
    monkeypatch.setattr(script.genai, "Client", Mock(return_value=client_manager))

    monkeypatch.setattr(
        sys,
        "argv",
        ["ask_question.py", "How does Docling extract tables?"],
    )

    return script, client_manager


def test_503_prints_message_and_exits(cli, monkeypatch, capsys):
    script, client_manager = cli

    error = errors.ServerError(
        503,
        {"error": {"status": "UNAVAILABLE", "message": "High demand"}},
    )
    monkeypatch.setattr(script, "answer_question", Mock(side_effect=error))

    with pytest.raises(SystemExit) as exc_info:
        script.main()

    output = capsys.readouterr()

    assert exc_info.value.code == 1
    assert output.out == ""
    assert "temporarily unavailable (503)" in output.err
    assert "try again later" in output.err
    assert "Traceback" not in output.err

    client_manager.__enter__.assert_called_once()
    client_manager.__exit__.assert_called_once()


def test_other_server_error_is_not_hidden(cli, monkeypatch):
    script, client_manager = cli

    error = errors.ServerError(
        500,
        {"error": {"status": "INTERNAL", "message": "Server error"}},
    )
    monkeypatch.setattr(script, "answer_question", Mock(side_effect=error))

    with pytest.raises(errors.ServerError) as exc_info:
        script.main()

    assert exc_info.value.code == 500
    client_manager.__exit__.assert_called_once()


def test_unexpected_error_is_not_hidden(cli, monkeypatch):
    script, _ = cli

    monkeypatch.setattr(
        script,
        "answer_question",
        Mock(side_effect=RuntimeError("Unexpected failure")),
    )

    with pytest.raises(RuntimeError, match="Unexpected failure"):
        script.main()