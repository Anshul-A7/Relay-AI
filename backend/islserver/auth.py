"""Supabase Auth: ask Supabase who owns an access token. Works with every Supabase signing-key type."""
from __future__ import annotations

import hashlib
import json
import logging
import time
import urllib.error
import urllib.request

log = logging.getLogger("islserver.auth")
CACHE_SECONDS = 60


class SupabaseAuth:
    def __init__(self, url: str, key: str) -> None:
        self.url, self.key = url.rstrip("/"), key
        self._cache: dict[str, tuple[float, str]] = {}

    def user_id(self, token: str | None) -> str | None:
        """Blocking. Returns the user id, or None for a missing, expired or forged token."""
        if not token or len(token) > 8192:
            return None
        digest = hashlib.sha256(token.encode()).hexdigest()
        cached = self._cache.get(digest)
        if cached and cached[0] > time.monotonic():
            return cached[1]
        request = urllib.request.Request(f"{self.url}/auth/v1/user",
                                         headers={"apikey": self.key, "Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(request, timeout=8) as response:  # noqa: S310 - operator-configured URL
                user = json.load(response).get("id")
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            log.info("token rejected or Supabase unreachable: %s", exc)
            return None
        if not isinstance(user, str) or not user:
            return None
        if len(self._cache) > 1000:
            self._cache.clear()
        self._cache[digest] = (time.monotonic() + CACHE_SECONDS, user)
        return user
