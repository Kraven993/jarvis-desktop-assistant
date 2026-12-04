"""Parsing URLs safely, which is harder than it looks and is the whole security story.

Every browser vulnerability class that matters here starts with two pieces of code
disagreeing about what a URL *means*. So this module has one job: turn a string into a
structured :class:`Target` whose ``host`` is the host a browser would actually connect
to, or refuse it. Nothing above this file does string matching on URLs.

**Why not ``url.startswith("https://trusted.com")``.** Because all of these start with
that prefix and none of them go there:

===============================================  ==========================
``https://trusted.com@evil.com/``                userinfo -- goes to evil.com
``https://trusted.com.evil.com/``                a subdomain of evil.com
``https://trusted.com%2Eevil.com/``              percent-encoded dot
``https://trusted.com:8080@evil.com/``           userinfo with a port
``https://trusted.comevil.com/``                 no separator at all
===============================================  ==========================

The first is the one that gets people: everything before ``@`` in an authority is
*credentials*, not a host, so the string prefix is real and the destination is not.
JARVIS refuses userinfo outright rather than parsing around it -- no legitimate
navigation the user asks for needs it, and accepting it means every later comparison has
to remember it exists.

**Unicode.** A hostname spelled with Cyrillic letters that render identically to
Latin ones -- a homograph -- is a different host that looks the same.
Hosts are IDNA-encoded to their ASCII form before anything compares them, so a
homograph becomes a visibly different ``xn--`` string rather than a silent match.

**What "same site" means.** Registrable-suffix logic (``co.uk`` vs ``com``) needs the
Public Suffix List, which is a dependency and a moving target. This module does not
pretend to have one: :meth:`Target.is_within` matches an exact host or a true
dot-separated subdomain, which is stricter than a PSL check and never wider. The cost is
that ``example.com`` does not automatically approve ``example.co.uk``; that is the right
direction to be wrong in.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

#: Schemes a browser may be asked to navigate to. Everything else is refused, because an
#: allow-list is the only form of this check that stays correct as browsers add schemes.
ALLOWED_SCHEMES = frozenset({"http", "https"})

#: Schemes that are refused with a specific explanation, because they are the ones a
#: confused or steered model actually reaches for. Anything not in ALLOWED_SCHEMES is
#: refused regardless; these just get a better error.
#:
#: ``javascript:`` is script execution in the page's own origin -- the arbitrary-JS
#: capability this phase deliberately does not offer, wearing a URL costume.
#: ``file:``/``filesystem:`` read the local disk through a component that has no
#: filesystem sandbox. ``chrome:``/``devtools:`` reach browser internals including
#: saved passwords. ``data:`` and ``blob:`` are inert on their own but are the standard
#: way to smuggle a page whose origin is opaque, so navigation to them is refused too.
NAMED_FORBIDDEN_SCHEMES: dict[str, str] = {
    "javascript": "running script in the page -- JARVIS does not execute arbitrary code",
    "file": "reading local files through the browser, which has no filesystem sandbox",
    "filesystem": "reading local files through the browser",
    "chrome": "browser-internal pages, which include saved passwords and settings",
    "chrome-extension": "browser extension internals",
    "chrome-search": "browser-internal pages",
    "chrome-untrusted": "browser-internal pages",
    "devtools": "the browser's own debugging interface",
    "view-source": "reading page source through a privileged scheme",
    "about": "browser-internal pages",
    "edge": "browser-internal pages",
    "res": "browser-internal resources",
    "data": "inline documents, which have no origin to police",
    "blob": "opaque in-memory documents, which have no origin to police",
    "ws": "raw websocket connections",
    "wss": "raw websocket connections",
    "ftp": "file transfer, which is not browsing",
    "mailto": "opening a mail client",
    "intent": "handing the URL to another application",
}

#: Hostnames that mean "this machine". Kept separate from the IP check because they are
#: names, not addresses, and a policy may treat local development differently.
LOOPBACK_NAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost"})

#: Hosts a browser resolves to something privileged or meaningless. ``0.0.0.0`` is
#: "every interface" and on some stacks connects to loopback.
_UNSAFE_HOSTS = frozenset({"", "0.0.0.0", "[::]", "::"})

#: A conservative hostname shape: letters, digits, hyphens and dots, or a bracketed
#: IPv6 literal. Anything else -- whitespace, a slash, a backslash, a percent that
#: survived decoding -- means the string is not a hostname and the parse disagreed with
#: something. Refuse rather than guess.
_HOSTNAME_RE = re.compile(r"\A(?:\[[0-9a-fA-F:.]+\]|[A-Za-z0-9._-]+)\Z")

#: Default ports, so an origin comparison does not distinguish https://x from
#: https://x:443 -- a browser does not.
_DEFAULT_PORTS = {"http": 80, "https": 443}

MAX_URL_LENGTH = 2048


class UrlRefused(ValueError):
    """A URL was rejected before anything tried to open it.

    Carries a human sentence, because every refusal here ends up in front of either a
    user or a model that has to choose differently.
    """


@dataclass(frozen=True)
class Target:
    """A URL that has been parsed and found structurally acceptable.

    Construct only through :func:`parse_url`. The invariant every caller relies on is
    that ``host`` is the host a browser would connect to -- lowercased, IDNA-encoded,
    with userinfo already refused rather than stripped.
    """

    url: str
    scheme: str
    host: str
    port: int
    path: str = "/"

    @property
    def origin(self) -> str:
        """Scheme, host and port -- the unit navigation policy reasons about.

        The default port is omitted so ``https://x`` and ``https://x:443`` are one
        origin, which is what a browser thinks too.
        """
        if _DEFAULT_PORTS.get(self.scheme) == self.port:
            return f"{self.scheme}://{self.host}"
        return f"{self.scheme}://{self.host}:{self.port}"

    @property
    def is_loopback(self) -> bool:
        """Whether this points at the machine JARVIS is running on.

        Worth knowing separately: loopback is where a developer's own server lives, and
        also where anything on this machine that trusted "requests only come from
        localhost" is listening.
        """
        if self.host in LOOPBACK_NAMES:
            return True
        address = _as_ip(self.host)
        return address is not None and address.is_loopback

    @property
    def is_private_network(self) -> bool:
        """Whether this addresses a private, link-local or otherwise internal range.

        Includes the cloud metadata address (169.254.169.254) by virtue of being
        link-local. A page persuading the browser to fetch an internal address is the
        server-side-request-forgery shape, and it is worth naming even when the policy
        decides to allow it.
        """
        address = _as_ip(self.host)
        if address is None:
            return False
        return bool(
            address.is_private
            or address.is_link_local
            or address.is_loopback
            or address.is_reserved
        )

    def is_within(self, other: Target | str) -> bool:
        """Whether this target is the same origin as ``other``, or a subdomain of it.

        Scheme and port must match exactly -- ``http://x`` is not within ``https://x``,
        because that downgrade is the whole point of an attack. The host matches if it
        is identical, or ends with ``.`` + the other host, which is a true subdomain
        boundary. ``evilexample.com`` does not match ``example.com`` because the dot is
        required.
        """
        base = other if isinstance(other, Target) else parse_url(other)
        if self.scheme != base.scheme or self.port != base.port:
            return False
        return self.host == base.host or self.host.endswith(f".{base.host}")

    def describe(self) -> str:
        """Short, safe rendering. Never includes a query string."""
        return f"{self.origin}{self.path}" if self.path not in ("", "/") else self.origin


def parse_url(raw: str, *, allow_relative_scheme: bool = True) -> Target:
    """Parse and vet a URL. Raises :class:`UrlRefused` with a reason if unusable.

    ``allow_relative_scheme`` lets a bare ``example.com`` become ``https://example.com``,
    because that is what a person means when they say "go to example.com" out loud. The
    default is **https**, never http: a scheme-less string should not silently become a
    plaintext connection.
    """
    if not isinstance(raw, str):
        raise UrlRefused("that is not a URL.")
    candidate = raw.strip()
    if not candidate:
        raise UrlRefused("no URL was given.")
    if len(candidate) > MAX_URL_LENGTH:
        raise UrlRefused(
            f"that URL is {len(candidate)} characters, over the {MAX_URL_LENGTH} limit."
        )
    # A control character in a URL is either an encoding bug or an attempt to split a
    # header or confuse a parser. Neither is a thing to normalise away.
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in candidate):
        raise UrlRefused("that URL contains control characters.")

    if allow_relative_scheme and "://" not in candidate and not _has_scheme(candidate):
        candidate = f"https://{candidate}"

    try:
        split = urlsplit(candidate)
    except ValueError as exc:
        raise UrlRefused(f"that URL could not be parsed: {exc}") from None

    scheme = (split.scheme or "").lower()
    if not scheme:
        raise UrlRefused("that URL has no scheme.")
    if scheme not in ALLOWED_SCHEMES:
        reason = NAMED_FORBIDDEN_SCHEMES.get(scheme)
        if reason:
            raise UrlRefused(f"{scheme}: URLs are not allowed -- they mean {reason}.")
        raise UrlRefused(
            f"{scheme}: URLs are not allowed. JARVIS browses http and https only."
        )

    # Userinfo is refused, not stripped. `https://trusted.com@evil.com` has a real
    # `trusted.com` prefix and connects to evil.com; a policy that stripped it would
    # then be comparing a host the user never saw. Nothing legitimate needs it.
    if "@" in split.netloc:
        raise UrlRefused(
            "that URL carries a username or password in it. Those are used to disguise "
            "the real destination, so JARVIS refuses them. Give the plain address."
        )

    try:
        raw_host = split.hostname
        port = split.port
    except ValueError as exc:
        # urlsplit defers port validation to attribute access, so `:99999` lands here.
        raise UrlRefused(f"that URL has an invalid port: {exc}") from None

    if not raw_host:
        raise UrlRefused("that URL has no hostname.")

    host = _normalise_host(raw_host)
    if host in _UNSAFE_HOSTS:
        raise UrlRefused(f"{raw_host!r} is not a host JARVIS will open.")

    resolved_port = port if port is not None else _DEFAULT_PORTS[scheme]
    if not 1 <= resolved_port <= 65535:
        raise UrlRefused(f"port {resolved_port} is out of range.")

    return Target(
        url=candidate,
        scheme=scheme,
        host=host,
        port=resolved_port,
        path=split.path or "/",
    )


def _has_scheme(candidate: str) -> bool:
    """Whether the string already names a scheme.

    Checked before prepending ``https://`` so that ``javascript:alert(1)`` is not turned
    into ``https://javascript:alert(1)`` and thereby *hidden* from the scheme check --
    it must reach :func:`parse_url`'s refusal as the ``javascript`` scheme it is.
    """
    head, sep, _ = candidate.partition(":")
    if not sep or not head:
        return False
    return head.replace("+", "").replace("-", "").replace(".", "").isalnum()


def _normalise_host(raw_host: str) -> str:
    """Lowercase, percent-decode, IDNA-encode, and verify the result is a hostname.

    The order matters. Decoding first means ``trusted.com%2Eevil.com`` becomes
    ``trusted.com.evil.com`` -- visibly a subdomain of evil.com -- before any comparison
    sees it. IDNA next means a Cyrillic homograph becomes a distinct ``xn--`` label
    rather than something that renders identically to the real host. The shape check
    last catches anything the decoding turned into a non-host, such as a smuggled slash.
    """
    host = raw_host.strip().lower()
    decoded = unquote(host)
    if decoded != host:
        # Decoding changed the host, so the string was hiding its real structure.
        # Re-check the decoded form; a second round-trip that still changes means
        # double encoding, which has no honest use.
        host = decoded.lower()
        if unquote(host) != host:
            raise UrlRefused("that URL's hostname is doubly encoded.")

    # IP literals are checked before the IDNA path, and *without* assuming brackets:
    # `urlsplit().hostname` strips them, so an IPv6 host arrives here as `::1` rather
    # than `[::1]`. Sending that through IDNA and a hostname pattern would reject every
    # IPv6 address for containing colons -- which would quietly exempt IPv6 loopback and
    # private ranges from the checks that exist to catch them.
    if host.startswith("[") and host.endswith("]"):
        if _as_ip(host[1:-1]) is None:
            raise UrlRefused("that URL has a malformed IPv6 address.")
        return host
    if ":" in host:
        if _as_ip(host) is None:
            raise UrlRefused("that URL has a malformed IPv6 address.")
        # Normalised to the compressed form, so two spellings of one address compare
        # equal rather than becoming two origins.
        return str(_as_ip(host))

    try:
        # encode/decode round-trip is what turns unicode labels into their ASCII form.
        host = host.encode("idna").decode("ascii")
    except (UnicodeError, UnicodeDecodeError):
        # An empty label (`a..b`), an over-long label, or characters IDNA cannot map.
        # A hostname that will not encode is not one a browser can resolve either.
        if not _HOSTNAME_RE.match(host):
            raise UrlRefused("that URL's hostname is not valid.") from None

    if not _HOSTNAME_RE.match(host):
        raise UrlRefused("that URL's hostname contains characters a host cannot have.")
    return host


def _as_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """The host as an IP address, or ``None`` if it is a name.

    Brackets are stripped first: ``[::1]`` is how a URL writes an IPv6 literal and
    ``::1`` is how the stdlib parses one.
    """
    candidate = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    try:
        return ipaddress.ip_address(candidate)
    except ValueError:
        return None
