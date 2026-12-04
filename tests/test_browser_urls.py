"""URL parsing, which is where the browser's security actually lives.

    .venv\\Scripts\\python.exe -m pytest tests/test_browser_urls.py -q

Every case here is a real technique. If any of them passes, a string that looks like a
trusted address reaches somewhere else -- and the rest of the policy is decoration,
because it will be reasoning about a host the browser never connects to.
"""

from __future__ import annotations

import pytest

from jarvis.browser.urls import (
    ALLOWED_SCHEMES,
    Target,
    UrlRefused,
    parse_url,
)

# --- schemes ---------------------------------------------------------------


@pytest.mark.parametrize("url", ["https://example.com", "http://example.com/path"])
def test_ordinary_web_addresses_are_accepted(url: str) -> None:
    """Normal browsing must keep working; over-restricting is its own failure."""
    assert parse_url(url).scheme in ALLOWED_SCHEMES


@pytest.mark.parametrize(
    "url",
    [
        "file:///C:/Windows/win.ini",
        "file:///etc/passwd",
        "FILE:///etc/passwd",
        "javascript:alert(1)",
        "JavaScript:alert(document.cookie)",
        "  javascript:alert(1)  ",
        "data:text/html,<script>alert(1)</script>",
        "blob:https://example.com/uuid",
        "chrome://settings/passwords",
        "chrome-extension://abc/page.html",
        "devtools://devtools/bundled/inspector.html",
        "view-source:https://example.com",
        "about:config",
        "filesystem:https://example.com/temporary/x",
        "ws://example.com/socket",
        "ftp://example.com/file",
        "intent://scan#Intent;scheme=zxing;end",
    ],
)
def test_dangerous_schemes_are_refused(url: str) -> None:
    with pytest.raises(UrlRefused):
        parse_url(url)


def test_the_javascript_scheme_is_not_hidden_by_the_https_default() -> None:
    """A bare string gets https:// prepended. That must not launder a scheme.

    `javascript:alert(1)` has no `://`, so a naive "add https:// if missing" would turn
    it into `https://javascript:alert(1)` -- which parses as a host called javascript on
    a nonsense port, and never reaches the scheme check that would have refused it.
    """
    with pytest.raises(UrlRefused) as caught:
        parse_url("javascript:alert(1)")
    assert "javascript" in str(caught.value)


def test_a_bare_hostname_becomes_https_not_http() -> None:
    """What a person means by "go to example.com". Defaulting to http would silently
    downgrade every spoken instruction to a plaintext connection."""
    assert parse_url("example.com").scheme == "https"


# --- userinfo, the one that actually fools people --------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://trusted.com@evil.com/",
        "https://trusted.com:443@evil.com/",
        "https://user:pass@evil.com/",
        "https://trusted.com%40evil.com@evil.com/",
        "http://google.com@127.0.0.1/",
    ],
)
def test_urls_carrying_credentials_are_refused(url: str) -> None:
    """Everything before `@` is credentials, not a host. `https://trusted.com@evil.com`
    genuinely starts with the trusted prefix and genuinely goes to evil.com."""
    with pytest.raises(UrlRefused) as caught:
        parse_url(url)
    assert "username or password" in str(caught.value)


def test_the_prefix_trick_would_have_worked_on_a_string_check() -> None:
    """States the thing the refusal buys, so nobody 'simplifies' it later."""
    hostile = "https://example.com@evil.com/"
    assert hostile.startswith("https://example.com")  # a prefix check says yes
    with pytest.raises(UrlRefused):
        parse_url(hostile)  # structured parsing says no


# --- host confusion --------------------------------------------------------


def test_a_lookalike_subdomain_is_not_the_real_host() -> None:
    assert parse_url("https://example.com.evil.com/").host == "example.com.evil.com"


def test_a_missing_separator_is_a_different_host() -> None:
    assert parse_url("https://examplecom.evil.com/").host == "examplecom.evil.com"


def test_a_percent_encoded_dot_is_decoded_before_anything_compares_it() -> None:
    """`trusted.com%2Eevil.com` must not look like the host `trusted.com`."""
    assert parse_url("https://trusted.com%2Eevil.com/").host == "trusted.com.evil.com"


def test_double_encoding_is_refused_rather_than_unwrapped() -> None:
    with pytest.raises(UrlRefused):
        parse_url("https://trusted.com%252Eevil.com/")


def test_a_unicode_homograph_becomes_a_visibly_different_host() -> None:
    """A Cyrillic letter renders identically to its Latin twin. IDNA makes them differ."""
    homograph = parse_url("https://exаmple.com/").host  # noqa: RUF001 - deliberate
    assert homograph != "example.com"
    assert homograph.startswith("xn--")


def test_case_is_normalised() -> None:
    assert parse_url("https://EXAMPLE.COM/Path").host == "example.com"


@pytest.mark.parametrize(
    "url",
    [
        "https://exa mple.com/",
        "https://example.com\\@evil.com/",
        "https://",
        "https:///path",
        "not a url at all",
        "",
        "   ",
        "https://exa\x00mple.com/",
        "https://example.com\nHost: evil.com",
    ],
)
def test_malformed_urls_are_refused(url: str) -> None:
    with pytest.raises(UrlRefused):
        parse_url(url)


def test_an_absurdly_long_url_is_refused() -> None:
    with pytest.raises(UrlRefused):
        parse_url("https://example.com/" + "a" * 5000)


# --- ports and IP literals -------------------------------------------------


def test_a_port_is_kept_and_defaults_are_filled_in() -> None:
    assert parse_url("https://example.com").port == 443
    assert parse_url("http://example.com").port == 80
    assert parse_url("https://example.com:8443").port == 8443


def test_an_invalid_port_is_refused() -> None:
    with pytest.raises(UrlRefused):
        parse_url("https://example.com:99999/")


def test_the_default_port_does_not_change_the_origin() -> None:
    """A browser treats these as one origin; so must the policy."""
    assert parse_url("https://x.com").origin == parse_url("https://x.com:443").origin


def test_a_nonstandard_port_does_change_the_origin() -> None:
    assert parse_url("https://x.com").origin != parse_url("https://x.com:8443").origin


@pytest.mark.parametrize(
    ("url", "loopback"),
    [
        ("http://127.0.0.1:8000/", True),
        ("http://localhost:3000/", True),
        ("http://[::1]:8080/", True),
        ("http://127.0.0.2/", True),
        ("https://example.com/", False),
    ],
)
def test_loopback_is_recognised_in_every_spelling(url: str, loopback: bool) -> None:
    assert parse_url(url).is_loopback is loopback


@pytest.mark.parametrize(
    ("url", "private"),
    [
        ("http://192.168.1.1/", True),
        ("http://10.0.0.5/", True),
        ("http://172.16.0.1/", True),
        ("http://169.254.169.254/", True),  # the cloud metadata address
        ("http://[fd00::1]/", True),
        ("https://example.com/", False),
        ("https://8.8.8.8/", False),
    ],
)
def test_internal_addresses_are_recognised(url: str, private: bool) -> None:
    assert parse_url(url).is_private_network is private


def test_zero_address_is_refused() -> None:
    with pytest.raises(UrlRefused):
        parse_url("http://0.0.0.0/")


# --- containment -----------------------------------------------------------


def test_a_true_subdomain_is_within_its_parent() -> None:
    assert parse_url("https://docs.example.com/").is_within("https://example.com")


def test_a_lookalike_is_not_within() -> None:
    """The dot is required, or `evilexample.com` matches `example.com`."""
    assert not parse_url("https://evilexample.com/").is_within("https://example.com")


def test_containment_does_not_cross_schemes() -> None:
    """Otherwise an https approval silently authorises the plaintext downgrade."""
    assert not parse_url("http://example.com/").is_within("https://example.com")


def test_containment_does_not_cross_ports() -> None:
    assert not parse_url("https://example.com:8443/").is_within("https://example.com")


def test_a_parent_is_not_within_its_own_subdomain() -> None:
    assert not parse_url("https://example.com/").is_within("https://docs.example.com")


def test_describe_never_includes_a_query_string() -> None:
    """Query strings carry session tokens and search terms; neither belongs in a log."""
    described = parse_url("https://example.com/search?q=secret&token=abc123").describe()
    assert "secret" not in described
    assert "abc123" not in described


def test_a_target_is_hashable_and_frozen() -> None:
    target = parse_url("https://example.com")
    assert isinstance(target, Target)
    with pytest.raises(AttributeError):
        target.host = "evil.com"  # type: ignore[misc]
