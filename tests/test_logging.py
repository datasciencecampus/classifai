"""Tests for shared logger creation and verbosity."""

import logging

import pytest

from classifai._logging import make_logs


@pytest.fixture
def isolated_logging(monkeypatch):
    root = logging.getLogger()
    original_level = root.level
    dependency_levels = {
        logging.getLogger(name): logging.getLogger(name).level
        for name in ("httpcore", "httpx", "urllib3.connectionpool")
    }
    monkeypatch.setattr(root, "handlers", [])
    try:
        yield root
    finally:
        root.setLevel(original_level)
        for logger, level in dependency_levels.items():
            logger.setLevel(level)


def test_make_logs_preserves_application_configuration(isolated_logging):
    root = isolated_logging
    handler = logging.NullHandler()
    root.addHandler(handler)
    root.setLevel(logging.ERROR)
    original_handlers = root.handlers.copy()

    logger = make_logs("classifai.tests.logging")

    assert logger is logging.getLogger("classifai.tests.logging")
    assert root.handlers == original_handlers
    assert root.level == logging.ERROR


@pytest.mark.parametrize("quiet_mode", [False, True])
def test_make_logs_configures_verbosity(quiet_mode, isolated_logging, capsys):
    for name in ("httpcore", "httpx", "urllib3.connectionpool"):
        logging.getLogger(name).setLevel(logging.NOTSET)

    logger = make_logs("classifai.tests.logging", quiet_mode=quiet_mode)
    logger.info("information")
    logger.warning("warning")
    for name in ("httpcore", "httpx", "urllib3.connectionpool"):
        logging.getLogger(name).info("HTTP details")

    expected = "WARNING - warning\n"
    if not quiet_mode:
        expected = "INFO - information\n" + expected
    assert capsys.readouterr().err == expected

    make_logs("classifai.tests.logging", quiet_mode=quiet_mode)
    logger.warning("once")
    assert capsys.readouterr().err == "WARNING - once\n"
