"""HTTP helpers: one shared session with retries, timeouts and a real User-Agent."""
from __future__ import annotations

import logging
import threading

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import config

log = logging.getLogger(__name__)
_local = threading.local()


def get_session() -> requests.Session:
    """Return a per-thread session (requests sessions are not thread-safe)."""
    session = getattr(_local, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": config.USER_AGENT, "Accept-Language": "fr-FR,fr;q=0.9"})
        retry = Retry(
            total=config.MAX_RETRIES,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        _local.session = session
    return session


def get_html(url: str) -> str | None:
    """Download ``url``. Returns None (and logs why) on failure."""
    try:
        response = get_session().get(url, timeout=config.REQUEST_TIMEOUT)
        response.raise_for_status()
    except requests.RequestException as exc:
        log.warning("Request failed for %s: %s", url, exc)
        return None
    return response.text


def get_soup(url: str) -> BeautifulSoup | None:
    html = get_html(url)
    return BeautifulSoup(html, "html.parser") if html is not None else None
