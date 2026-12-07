"""Trình kết nối đăng video thật cho YouTube Shorts và TikTok (tiêm transport trong test)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Protocol

import httpx

from ..webhooks.ssrf import SSRFError, validate_webhook_url
from .models import Post, PublishResult
from .secrets import redact, sensitive_values


class PublishError(RuntimeError):
    """Lỗi khi gọi API đăng video lên nền tảng ngoài (đã ẩn secret)."""


def _iter_file(path: Path, chunk_size: int = 262_144) -> Iterator[bytes]:
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            yield chunk


def _validate_upload_url(url: str, *, allowed_suffixes: tuple[str, ...] = ()) -> str:
    try:
        clean = validate_webhook_url(url, max_length=2000, block_private=True)
    except SSRFError as exc:
        raise PublishError(f"Upload URL không an toàn: {exc}") from exc
    parsed = httpx.URL(clean)
    if parsed.scheme != "https":
        raise PublishError("Upload URL bắt buộc phải dùng https://")
    host = (parsed.host or "").lower()
    if allowed_suffixes and not any(host == suf.lstrip(".") or host.endswith(suf) for suf in allowed_suffixes):
        raise PublishError(f"Upload URL không thuộc tên miền cho phép: {host}")
    return clean


class PublishConnector(Protocol):
    platform: str

    def publish(self, post: Post, video_path: Path, creds: dict[str, str]) -> PublishResult: ...


def _http_err(
    prefix: str,
    resp: httpx.Response,
    creds: dict[str, str],
    extra: Iterable[str] = (),
) -> PublishError:
    body = redact(resp.text, (*sensitive_values(creds), *extra))[:300]
    return PublishError(f"{prefix} (HTTP {resp.status_code}): {body or 'lỗi phản hồi API'}")


class YouTubeShortsConnector:
    platform = "youtube"
    TOKEN_URL = "https://oauth2.googleapis.com/token"
    UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status"

    def __init__(self, timeout: float = 60.0, transport: httpx.BaseTransport | None = None) -> None:
        self.timeout = timeout
        self.transport = transport

    def _access_token(self, client: httpx.Client, creds: dict[str, str]) -> str:
        from ..integrations.google_oauth import GoogleAuthError, refresh_google_access_token

        if creds.get("refresh_token", "").strip():
            try:
                return refresh_google_access_token(
                    creds,
                    transport=self.transport,
                    timeout=self.timeout,
                    _client=client,
                    use_cache=(self.transport is None),
                )
            except (GoogleAuthError, ValueError) as exc:
                raise PublishError(str(exc)) from exc
        tok = creds.get("access_token", "").strip()
        if tok:
            return tok
        raise PublishError("Thiếu refresh_token hoặc access_token YouTube")

    def publish(self, post: Post, video_path: Path, creds: dict[str, str]) -> PublishResult:
        if not video_path.is_file():
            raise PublishError(f"Không thấy file video: {video_path}")
        size = video_path.stat().st_size
        title = (post.title or video_path.stem)[:100]
        if "#shorts" not in title.lower() and len(title) <= 92:
            title = f"{title} #Shorts"
        tags = [t.lstrip("#") for t in post.hashtags if t.strip()][:30]
        desc = post.description or ""
        if post.hashtags:
            tag_line = " ".join(f"#{t.lstrip('#')}" for t in post.hashtags if t.strip())
            if tag_line and tag_line not in desc:
                desc = f"{desc}\n\n{tag_line}".strip()
        meta = {
            "snippet": {
                "title": title,
                "description": desc[:5000],
                "tags": tags,
                "categoryId": post.category_id or "10",
            },
            "status": {
                "privacyStatus": post.privacy_status or "private",
                "selfDeclaredMadeForKids": False,
            },
        }
        tok = ""
        try:
            with httpx.Client(transport=self.transport, timeout=self.timeout) as client:
                tok = self._access_token(client, creds)
                init = client.post(
                    self.UPLOAD_URL,
                    headers={
                        "Authorization": f"Bearer {tok}",
                        "X-Upload-Content-Length": str(size),
                        "X-Upload-Content-Type": "video/mp4",
                    },
                    json=meta,
                )
                if init.status_code >= 400:
                    raise _http_err("YouTube khởi tạo tải lên lỗi", init, creds, extra=(tok,))
                upload_url = init.headers.get("location") or init.headers.get("Location")
                if not upload_url:
                    raise PublishError("YouTube không trả về Location upload URL")
                upload_url = _validate_upload_url(
                    upload_url,
                    allowed_suffixes=(".googleapis.com",) if self.transport is None else (),
                )
                up = client.put(
                    upload_url,
                    headers={
                        "Authorization": f"Bearer {tok}",
                        "Content-Type": "video/mp4",
                        "Content-Length": str(size),
                    },
                    content=_iter_file(video_path),
                )
                if up.status_code >= 400:
                    raise _http_err("YouTube tải video thất bại", up, creds, extra=(tok,))
                data = up.json() if up.content else {}
                vid = str(data.get("id") or "").strip()
                if not vid:
                    raise PublishError("YouTube không trả về video id")
                return PublishResult(remote_id=vid, remote_url=f"https://www.youtube.com/shorts/{vid}", raw=data)
        except httpx.HTTPError as e:
            extra = (*sensitive_values(creds), tok) if tok else sensitive_values(creds)
            raise PublishError(redact(f"Lỗi mạng YouTube upload: {e}", extra)) from e


class TikTokConnector:
    platform = "tiktok"
    INIT_URL = "https://open.tiktokapis.com/v2/post/publish/video/init/"

    def __init__(self, timeout: float = 60.0, transport: httpx.BaseTransport | None = None) -> None:
        self.timeout = timeout
        self.transport = transport

    def publish(self, post: Post, video_path: Path, creds: dict[str, str]) -> PublishResult:
        tok = creds.get("access_token", "").strip()
        if not tok:
            raise PublishError("Thiếu TikTok access_token trong data/secrets.json.")
        if not video_path.is_file():
            raise PublishError(f"Không thấy file video: {video_path}")
        size = video_path.stat().st_size
        if size == 0:
            raise PublishError("File video rỗng (0 byte).")
        tags = " ".join(f"#{t.lstrip('#')}" for t in post.hashtags if t.strip())
        caption = " ".join(x for x in (post.title, post.description, tags) if x).strip()[:2200]
        payload = {
            "post_info": {
                "title": caption,
                "privacy_level": "SELF_ONLY",
                "disable_duet": False,
                "disable_comment": False,
                "disable_stitch": False,
            },
            "source_info": {
                "source": "FILE_UPLOAD",
                "video_size": size,
                "chunk_size": size,
                "total_chunk_count": 1,
            },
        }
        try:
            with httpx.Client(transport=self.transport, timeout=self.timeout) as client:
                init = client.post(
                    self.INIT_URL,
                    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json; charset=UTF-8"},
                    json=payload,
                )
                if init.status_code >= 400:
                    raise _http_err("TikTok khởi tạo đăng lỗi", init, creds)
                body = init.json() if init.content else {}
                data = body.get("data") or {}
                pub_id = str(data.get("publish_id") or "").strip()
                upload_url = str(data.get("upload_url") or "").strip()
                if not pub_id or not upload_url:
                    raise PublishError("TikTok không trả về publish_id hoặc upload_url")
                upload_url = _validate_upload_url(upload_url)
                up = client.put(
                    upload_url,
                    headers={
                        "Content-Type": "video/mp4",
                        "Content-Length": str(size),
                        "Content-Range": f"bytes 0-{size - 1}/{size}",
                    },
                    content=_iter_file(video_path),
                )
                if up.status_code >= 400:
                    raise _http_err("TikTok tải video lên thất bại", up, creds)
                return PublishResult(remote_id=pub_id, remote_url="", raw=body)
        except httpx.HTTPError as e:
            raise PublishError(redact(f"Lỗi mạng TikTok upload: {e}", sensitive_values(creds))) from e
