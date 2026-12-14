"""Centralized logging configuration for SmartDocs Agent 2.0."""

import logging
import os


def setup_logging(level: str | None = None) -> logging.Logger:
    """Configure and return the application logger.

    Reads LOG_LEVEL from the environment (default: INFO) if no explicit
    level is provided. Avoids adding duplicate handlers on Streamlit reruns.
    """
    log_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    log_level = getattr(logging, log_level_name, logging.INFO)

    logger = logging.getLogger("smartdocs")
    logger.setLevel(log_level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(log_level)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


logger = setup_logging()
