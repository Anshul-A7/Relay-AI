"""python -m islserver [--open]"""
from __future__ import annotations

import argparse
import logging
import threading
import time
import urllib.request
import webbrowser

import uvicorn

from .app import create_app
from .config import Settings


def open_when_ready(url: str) -> None:
    for _ in range(240):
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=1):  # noqa: S310
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.5)


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--open", action="store_true", help="open the website when ready")
    opts = args.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    if settings.host not in ("127.0.0.1", "localhost") and not settings.access_token:
        logging.warning("Listening publicly without ISL_ACCESS_TOKEN: anyone can use this server.")
    if opts.open:
        url = f"http://localhost:{settings.port}"
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port,
                ws_max_size=settings.max_frame_bytes + 1024)


if __name__ == "__main__":
    main()
