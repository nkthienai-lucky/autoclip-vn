"""Chống SSRF & DNS Rebinding TOCTOU cho webhook outbound."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
from collections.abc import Iterable

import httpcore
import httpx
from httpcore._backends.base import SOCKET_OPTION, NetworkStream
from httpcore._backends.sync import SyncStream
from httpcore._exceptions import ConnectError, ConnectTimeout, map_exceptions

IPAddr = ipaddress.IPv4Address | ipaddress.IPv6Address

MAX_URL_LENGTH = 500

_BLOCKED_HOSTNAMES = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
})

_ALWAYS_BLOCKED_NETS = (
    ipaddress.ip_network("169.254.0.0/16"),   # IPv4 link-local & AWS/GCP/Azure IMDS
    ipaddress.ip_network("fe80::/10"),        # IPv6 link-local
    ipaddress.ip_network("fd00:ec2::254/128"),  # AWS EC2 IPv6 metadata
    ipaddress.ip_network("100.100.100.200/32"),  # Alibaba Cloud metadata
)

_NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")
_SIIT_NET = ipaddress.ip_network("::ffff:0:0:0/96")


class SSRFError(ValueError):
    """URL hoặc địa chỉ IP đích vi phạm chính sách chống SSRF."""


def _block_private_enabled() -> bool:
    return os.getenv("AUTOCLIP_WEBHOOK_BLOCK_PRIVATE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _check_hostname(hostname: str, block_private: bool) -> None:
    norm = (hostname or "").strip().strip("[]").rstrip(".").lower()
    if not norm:
        return
    if norm in _BLOCKED_HOSTNAMES or norm.endswith(".metadata.google.internal"):
        raise SSRFError(f"Hostname metadata bị chặn bởi SSRF guard: {hostname}")
    if block_private and (norm == "localhost" or norm.endswith(".localhost")):
        raise SSRFError(f"Hostname nội bộ bị chặn khi bật AUTOCLIP_WEBHOOK_BLOCK_PRIVATE: {hostname}")


def _unwrap_ip(ip_obj: IPAddr) -> list[IPAddr]:
    """Trả về IP gốc kèm các IPv4 bên trong (mapped / 6to4 / Teredo / NAT64 / SIIT)."""
    out: list[IPAddr] = [ip_obj]
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None:
            out.append(ip_obj.ipv4_mapped)
        if ip_obj.sixtofour is not None:
            out.append(ip_obj.sixtofour)
        if ip_obj.teredo is not None:
            out.extend(ip_obj.teredo)
        if ip_obj in _NAT64_WELL_KNOWN or ip_obj in _NAT64_LOCAL or ip_obj in _SIIT_NET:
            out.append(ipaddress.IPv4Address(int(ip_obj) & 0xFFFFFFFF))
    return out


def validate_resolved_ip(
    ip_str: str,
    hostname: str = "",
    *,
    block_private: bool | None = None,
) -> None:
    """Kiểm tra một địa chỉ IP đã phân giải (kể cả bọc IPv6) theo quy tắc SSRF."""
    bp = _block_private_enabled() if block_private is None else bool(block_private)
    _check_hostname(hostname, bp)

    raw = (ip_str or "").strip().strip("[]").split("%", 1)[0]
    try:
        root_ip = ipaddress.ip_address(raw)
    except ValueError as exc:
        raise SSRFError(f"Địa chỉ IP không hợp lệ: {ip_str!r}") from exc

    for cand in _unwrap_ip(root_ip):
        # Lưu ý: Python 3.12 gắn cờ is_reserved=True cho ::1 nên cần chừa is_loopback.
        if (
            cand.is_link_local
            or cand.is_unspecified
            or cand.is_multicast
            or (cand.is_reserved and not cand.is_loopback)
        ):
            raise SSRFError(f"Địa chỉ IP bị chặn bởi SSRF guard: {ip_str}")
        if any(cand in net for net in _ALWAYS_BLOCKED_NETS):
            raise SSRFError(f"Địa chỉ metadata/link-local bị chặn bởi SSRF guard: {ip_str}")
        if bp and not cand.is_global:
            raise SSRFError(f"Địa chỉ nội bộ/riêng tư bị chặn (AUTOCLIP_WEBHOOK_BLOCK_PRIVATE=1): {ip_str}")


def validate_webhook_url(
    url: str,
    *,
    max_length: int = MAX_URL_LENGTH,
    block_private: bool | None = None,
) -> str:
    """Kiểm tra cú pháp URL webhook và chặn metadata/IP nguy hiểm trước khi lưu."""
    if not isinstance(url, str) or not url:
        raise SSRFError("URL webhook không được để trống")
    if len(url) > max_length:
        raise SSRFError(f"URL webhook tối đa {max_length} ký tự")
    if any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F or c == "\\" for c in url):
        raise SSRFError("URL webhook không được chứa khoảng trắng, ký tự điều khiển hoặc '\\'")

    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise SSRFError(f"URL webhook không hợp lệ: {exc}") from exc

    if parsed.scheme not in ("http", "https"):
        raise SSRFError("URL webhook chỉ hỗ trợ http:// hoặc https://")
    if not parsed.host:
        raise SSRFError("URL webhook thiếu tên miền hoặc địa chỉ host")

    after_scheme = url.split("://", 1)[1]
    authority = re.split(r"[/?#]", after_scheme, maxsplit=1)[0]
    if parsed.userinfo or "@" in authority or b"@" in parsed.netloc:
        raise SSRFError("URL webhook không được chứa '@' hoặc thông tin đăng nhập (userinfo)")

    if parsed.port is not None and not (1 <= parsed.port <= 65535):
        raise SSRFError(f"Cổng URL webhook không hợp lệ: {parsed.port}")

    bp = _block_private_enabled() if block_private is None else bool(block_private)
    host = parsed.host
    _check_hostname(host, bp)

    host_ip_cand = host.split("%", 1)[0]
    try:
        ipaddress.ip_address(host_ip_cand)
    except ValueError:
        port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError:
            infos = []
        for _af, _st, _pr, _cn, sockaddr in infos:
            validate_resolved_ip(str(sockaddr[0]), hostname=host, block_private=bp)
    else:
        validate_resolved_ip(host, hostname=host, block_private=bp)

    return url


class PinnedSyncBackend(httpcore.SyncBackend):
    """Backend TCP phân giải DNS đúng 1 lần, kiểm SSRF toàn bộ IP rồi mới kết nối trực tiếp."""

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[SOCKET_OPTION] | None = None,
        sni_hostname: str | None = None,
    ) -> NetworkStream:
        """Phân giải DNS 1 lần, chặn IP không hợp lệ trước khi mở socket (giữ nguyên SNI ở tầng TLS)."""
        host_clean = (host or "").strip().strip("[]")
        if not host_clean:
            raise SSRFError("Thiếu host đích để kết nối webhook")

        block_private = _block_private_enabled()
        _check_hostname(host_clean, block_private)
        if sni_hostname:
            _check_hostname(sni_hostname, block_private)

        try:
            infos = socket.getaddrinfo(host_clean, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ConnectError(f"Không thể phân giải DNS cho {host_clean}: {exc}") from exc

        if not infos:
            raise ConnectError(f"DNS không trả về địa chỉ nào cho {host_clean}")

        # Kiểm tra toàn bộ địa chỉ trả về trước khi kết nối (tránh bypass multi-record/dual-stack).
        for _af, _socktype, _proto, _canon, sockaddr in infos:
            validate_resolved_ip(str(sockaddr[0]), hostname=host_clean)

        source_address = None if local_address is None else (local_address, 0)
        opts = list(socket_options) if socket_options is not None else []
        last_exc: BaseException | None = None

        for af, socktype, proto, _canon, sockaddr in infos:
            sock: socket.socket | None = None
            try:
                with map_exceptions({socket.timeout: ConnectTimeout, OSError: ConnectError}):
                    sock = socket.socket(af, socktype or socket.SOCK_STREAM, proto)
                    if timeout is not None:
                        sock.settimeout(timeout)
                    if source_address is not None:
                        sock.bind(source_address)
                    sock.connect(sockaddr)
                    for option in opts:
                        sock.setsockopt(*option)
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return SyncStream(sock)
            except (ConnectTimeout, ConnectError) as exc:
                last_exc = exc
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass

        assert last_exc is not None
        raise last_exc
