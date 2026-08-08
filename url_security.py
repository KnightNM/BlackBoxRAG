"""Outbound URL validation and bounded downloading for untrusted URLs."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

import requests

from app_config import settings


class UnsafeUrlError(ValueError):
    """Raised when an outbound URL violates the application's egress policy."""


def validate_public_http_url(url: str) -> str:
    parsed = urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeUrlError("Only HTTP and HTTPS URLs are allowed")
    if not parsed.hostname or parsed.username or parsed.password:
        raise UnsafeUrlError("URL must have a hostname and must not contain credentials")

    try:
        addresses = {
            item[4][0]
            for item in socket.getaddrinfo(parsed.hostname, parsed.port, type=socket.SOCK_STREAM)
        }
    except socket.gaierror as exc:
        raise UnsafeUrlError("URL hostname could not be resolved") from exc

    if not addresses:
        raise UnsafeUrlError("URL hostname did not resolve to an address")
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global:
            raise UnsafeUrlError(
                "Private, loopback, link-local, and reserved addresses are blocked"
            )
    return parsed.geturl()


def download_public_file(
    url: str,
    *,
    expected_content_types: tuple[str, ...] = (),
    max_redirects: int = 5,
) -> bytes:
    """Download a bounded public resource while validating every redirect target."""
    current_url = url
    headers = {"User-Agent": "RAGResearchBot/1.0"}

    with requests.Session() as session:
        for redirect_count in range(max_redirects + 1):
            current_url = validate_public_http_url(current_url)
            with session.get(
                current_url,
                timeout=settings.outbound_timeout_seconds,
                headers=headers,
                allow_redirects=False,
                stream=True,
            ) as response:
                if response.is_redirect or response.is_permanent_redirect:
                    if redirect_count == max_redirects:
                        raise UnsafeUrlError("Too many redirects")
                    location = response.headers.get("Location")
                    if not location:
                        raise UnsafeUrlError("Redirect response did not include a location")
                    current_url = urljoin(current_url, location)
                    continue

                response.raise_for_status()
                content_type = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
                if expected_content_types and content_type not in expected_content_types:
                    displayed_type = content_type or "missing"
                    raise UnsafeUrlError(f"Unexpected response content type: {displayed_type}")

                content_length = response.headers.get("Content-Length")
                if content_length and int(content_length) > settings.max_download_bytes:
                    raise UnsafeUrlError("Response exceeds the configured download limit")

                body = bytearray()
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    body.extend(chunk)
                    if len(body) > settings.max_download_bytes:
                        raise UnsafeUrlError("Response exceeds the configured download limit")
                return bytes(body)

    raise UnsafeUrlError("Download failed")
