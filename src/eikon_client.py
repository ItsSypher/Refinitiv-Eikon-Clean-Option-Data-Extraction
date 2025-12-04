"""Lightweight Eikon/LSEG Data client wrapper with retries and batching."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable, List, Sequence

import lseg.data as ld
import pandas as pd


@dataclass
class EikonConfig:
    app_key_env: str = "EIKON_APP_KEY"
    batch_size: int = 80  # stay under common limits
    max_retries: int = 3
    retry_backoff: float = 1.5


class EikonClient:
    """Thin wrapper around lseg.data for session and batched get_data calls."""

    def __init__(self, config: EikonConfig) -> None:
        self.config = config
        self._session_open = False

    def open(self) -> None:
        if self._session_open:
            return
        ld.open_session()
        self._session_open = True

    def close(self) -> None:
        if self._session_open:
            ld.close_session()
            self._session_open = False

    def _retry(self, func, *args, **kwargs):
        delay = self.config.retry_backoff
        for attempt in range(self.config.max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                if attempt == self.config.max_retries - 1:
                    raise
                time.sleep(delay)
                delay *= self.config.retry_backoff
        raise RuntimeError("Unreachable retry state")

    def get_data_batched(self, universe: Sequence[str], fields: Sequence[str], parameters: dict | None = None) -> pd.DataFrame:
        """Fetch data in batches to respect service limits."""
        self.open()
        batches: List[pd.DataFrame] = []
        seq = list(universe)
        for i in range(0, len(seq), self.config.batch_size):
            sub = seq[i : i + self.config.batch_size]
            df = self._retry(ld.get_data, universe=sub, fields=list(fields), parameters=parameters or {})
            batches.append(df)
        if not batches:
            return pd.DataFrame(columns=fields)
        return pd.concat(batches, ignore_index=True)


__all__ = ["EikonClient", "EikonConfig"]
