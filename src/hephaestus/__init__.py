"""Hephaestus: a local LLM job service for small devices."""

from hephaestus.client import Client
from hephaestus.jobs import Job

__version__ = "0.12.0"
__all__ = ["Client", "Job", "__version__"]
