# -*- coding: utf-8 -*-
"""查 GitHub 最新 Release，拿版本号、链接以及 Windows 更新包与 SHA-256 校验资产信息。
离线/限流/GFW 一律返回 None，绝不抛异常、绝不重试。"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
import urllib.request

_API = "https://api.github.com/repos/li20240713/EQReply/releases/latest"
_HEX64 = re.compile(r"\b([0-9a-fA-F]{64})\b")


@dataclass(frozen=True)
class ReleaseInfo:
    version: str
    html_url: str
    asset_name: str = ""
    asset_url: str = ""
    asset_size: int = 0
    sha256_url: str = ""
    sha256: str = ""


def parse_sha256_text(text: str, asset_name: str = "") -> str | None:
    """从 .sha256 或 SHA256SUMS 文本中提取目标资产的 64 位小写 SHA-256。"""
    if not text:
        return None
    target = asset_name.strip().lower()
    fallback = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _HEX64.search(line)
        if not m:
            continue
        digest = m.group(1).lower()
        rest = line[m.end():].strip().lstrip("*").strip()
        if target and rest:
            fname = rest.replace("\\", "/").rsplit("/", 1)[-1].lower()
            if fname == target:
                return digest
        if fallback is None and (not target or not rest):
            fallback = digest
    return fallback


def parse_version(v: str) -> tuple[int, ...] | None:
    """"1.2.3" → (1, 2, 3)。哪一段不是纯数字（比如 "0.0.0-dev" 的 "0-dev"）就判不出来，返回 None——
    current 和 latest 标签统一走这条：不是正经版本号就别比了。"""
    segs = v.split(".")
    if not segs or any(not seg.isdigit() for seg in segs):
        return None
    return tuple(int(s) for s in segs)


def check_release(current: str, timeout=6) -> ReleaseInfo | None:
    """查最新 Release 及 Windows x64 zip / sha256 资产元数据；无更新或任何异常返回 None。"""
    cur = parse_version(current)
    if cur is None:
        return None
    try:
        req = urllib.request.Request(_API, headers={
            "User-Agent": f"EQReply/{current}",
            "Accept": "application/vnd.github+json",
        })
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
        tag = str(data.get("tag_name") or "")
        tag = tag[1:] if tag.startswith("v") else tag
        url = str(data.get("html_url") or "")
        latest = parse_version(tag)
        if latest is None or not url or latest <= cur:
            return None
        assets = data.get("assets") or []
        asset_name = ""
        asset_url = ""
        asset_size = 0
        sha256_url = ""
        sha256 = ""
        for item in assets:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "")
            dl = str(item.get("browser_download_url") or "")
            low = name.lower()
            if low.endswith(".zip") and "windows" in low and not asset_url:
                asset_name = name
                asset_url = dl
                try:
                    asset_size = int(item.get("size") or 0)
                except (TypeError, ValueError):
                    asset_size = 0
                digest_field = str(item.get("digest") or "")
                if digest_field.lower().startswith("sha256:"):
                    cand = digest_field.split(":", 1)[1].strip().lower()
                    if re.fullmatch(r"[0-9a-f]{64}", cand):
                        sha256 = cand
            elif (low.endswith(".sha256") or low == "sha256sums.txt") and not sha256_url:
                sha256_url = dl
        if not sha256 and sha256_url:
            for item in assets:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "")
                if asset_name and name.lower() == (asset_name + ".sha256").lower():
                    sha256_url = str(item.get("browser_download_url") or sha256_url)
                    break
        return ReleaseInfo(
            version=tag,
            html_url=url,
            asset_name=asset_name,
            asset_url=asset_url,
            asset_size=asset_size,
            sha256_url=sha256_url,
            sha256=sha256,
        )
    except Exception:
        return None


def check_latest(current: str, timeout=6) -> tuple[str, str] | None:
    """current 不是纯数字版本（源码跑/开发版）→ 直接跳过，不发请求，源码用户不会被打扰。
    本地模式下连请求都不发（core.data_boundary 判定），直接 None。
    latest 比 current 严格新才返回 (最新版本号, Release 页链接)；否则/任何异常都是 None。"""
    try:
        from core.data_boundary import MODE_LOCAL_ONLY, get_mode
    except ImportError:  # 单独跑脚本、找不到 core 包时照旧能查更新
        get_mode = None
    if get_mode is not None and get_mode() == MODE_LOCAL_ONLY:
        return None
    info = check_release(current, timeout=timeout)
    return (info.version, info.html_url) if info else None


if __name__ == "__main__":
    # 自测：不碰网络，monkeypatch urlopen。跑法：python -m app.update
    from io import BytesIO
    from unittest.mock import patch

    def _fake(payload):
        def _open(*a, **k):
            return BytesIO(json.dumps(payload).encode())
        return _open

    def _boom(*a, **k):
        raise OSError("offline")

    assert parse_version("1.2.3") == (1, 2, 3)
    assert parse_version("0.0.0-dev") is None
    assert parse_version("dev") is None

    with patch("urllib.request.urlopen", _fake({"tag_name": "v9.9.9", "html_url": "https://x/release"})):
        assert check_latest("1.0.0") == ("9.9.9", "https://x/release")  # 新版本 → 元组

    with patch("urllib.request.urlopen", _fake({"tag_name": "v1.0.0", "html_url": "https://x/release"})):
        assert check_latest("1.0.0") is None  # 同版本 → None
        assert check_latest("1.5.0") is None  # 比 latest 还新（本地跑的开发分支）→ None

    with patch("urllib.request.urlopen", _boom):
        assert check_latest("1.0.0") is None  # 网络错误 → None

    with patch("urllib.request.urlopen", _boom):
        assert check_latest("0.0.0-dev") is None  # 开发版：根本不该走到 urlopen，_boom 也证明了这点

    print("app/update.py 自测通过")
