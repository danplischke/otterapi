"""Retry and backoff helpers for OtterAPI generated clients."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Any

logger = logging.getLogger(__name__)


def _compute_backoff_delay(attempt: int, factor: float, response: Any) -> float:
    """Compute retry delay in seconds, honouring ``Retry-After`` when present."""
    status = getattr(response, 'status_code', None) if response is not None else None
    if response is not None:
        retry_after = response.headers.get('Retry-After')
        if retry_after is not None:
            try:
                delay = float(retry_after)
            except ValueError:
                delay = -1.0
            # Negative, NaN or infinite values would make time.sleep() raise or
            # asyncio.sleep() hang, so treat them like an unparseable header.
            if math.isfinite(delay) and delay >= 0:
                logger.warning(
                    'Retry-After header present; sleeping %.1fs before retry attempt %d '
                    '(status=%s)',
                    delay,
                    attempt + 1,
                    status,
                )
                return delay
            logger.debug(
                'Unrecognised Retry-After value %r; falling back to exponential backoff',
                retry_after,
            )
    delay = min(factor * (2**attempt), 60.0)
    logger.debug(
        'Retry attempt %d: sleeping %.1fs (status=%s)',
        attempt + 1,
        delay,
        status,
    )
    return delay


def _backoff_sleep(attempt: int, factor: float, response: Any) -> None:
    """Sleep before a retry, honouring the Retry-After header when present."""
    time.sleep(_compute_backoff_delay(attempt, factor, response))


async def _backoff_sleep_async(attempt: int, factor: float, response: Any) -> None:
    """Async variant of :func:`_backoff_sleep`."""
    await asyncio.sleep(_compute_backoff_delay(attempt, factor, response))
