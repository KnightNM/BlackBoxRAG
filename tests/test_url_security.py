import socket

import pytest

import url_security


def test_rejects_non_http_schemes():
    with pytest.raises(url_security.UnsafeUrlError, match="HTTP and HTTPS"):
        url_security.validate_public_http_url("file:///etc/passwd")


def test_rejects_urls_with_credentials():
    with pytest.raises(url_security.UnsafeUrlError, match="credentials"):
        url_security.validate_public_http_url("https://user:secret@example.com/data.pdf")


def test_rejects_private_addresses(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))],
    )
    with pytest.raises(url_security.UnsafeUrlError, match="Private"):
        url_security.validate_public_http_url("http://internal.example/test")


def test_accepts_public_addresses(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    result = url_security.validate_public_http_url("https://example.com/test")
    assert result == "https://example.com/test"
