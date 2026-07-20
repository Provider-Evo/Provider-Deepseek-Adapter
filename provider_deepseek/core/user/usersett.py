from __future__ import annotations

# src/platforms/deepseek/core/usersettings.py
"""DeepSeek 用户账号/设置相关 API 封装（当前用户/登出/设置/导出等）"""

from typing import Any, Dict, Optional

from src.foundation.logger import get_logger

import aiohttp

from provider_deepseek.core.protocol.consts import DEFAULT_HOST
from provider_deepseek.core.protocol.headers import build_basic_headers, build_headers

logger = get_logger(__name__)


async def get_current_user(
    session: aiohttp.ClientSession,
    token: str,
) -> Optional[Dict[str, Any]]:
    """获取当前登录用户信息。

    Args:
        session: aiohttp ClientSession。
        token: Bearer 令牌。

    Returns:
        用户信息字典或 None。
    """
    headers = build_headers(token)
    try:
        async with session.get(
            "https://{}/api/v0/users/current".format(DEFAULT_HOST),
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=15),
            ssl=False,
        ) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()
            return data.get("data", {}).get("biz_data", {}).get("user")
    except Exception as exc:
        logger.warning("get_current_user 失败: %s", exc)
        return None


async def logout(
    session: aiohttp.ClientSession,
    token: str,
) -> bool:
    """登出当前会话。

    Args:
        session: aiohttp ClientSession。
        token: Bearer 令牌。

    Returns:
        是否成功。
    """
    headers = build_headers(token)
    try:
        async with session.post(
            "https://{}/api/v0/users/logout".format(DEFAULT_HOST),
            headers=headers,
            json={},
            timeout=aiohttp.ClientTimeout(total=15),
            ssl=False,
        ) as resp:
            return resp.status == 200
    except Exception as exc:
        logger.warning("logout 失败: %s", exc)
        return False


async def logout_all(
    session: aiohttp.ClientSession,
    token: str,
) -> bool:
    """登出所有设备。

    Args:
        session: aiohttp ClientSession。
        token: Bearer 令牌。

    Returns:
        是否成功。
    """
    headers = build_headers(token)
    try:
        async with session.post(
            "https://{}/api/v0/users/logout_all_sessions".format(DEFAULT_HOST),
            headers=headers,
            json={},
            timeout=aiohttp.ClientTimeout(total=15),
            ssl=False,
        ) as resp:
            return resp.status == 200
    except Exception as exc:
        logger.warning("logout_all 失败: %s", exc)
        return False


async def get_user_settings(
    session: aiohttp.ClientSession,
    token: str,
) -> Optional[Dict[str, Any]]:
    """获取用户设置。

    Args:
        session: aiohttp ClientSession。
        token: Bearer 令牌。

    Returns:
        设置字典或 None。
    """
    headers = build_headers(token)
    try:
        async with session.get(
            "https://{}/api/v0/users/settings".format(DEFAULT_HOST),
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=15),
            ssl=False,
        ) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()
            return data.get("data", {}).get("biz_data")
    except Exception as exc:
        logger.warning("get_user_settings 失败: %s", exc)
        return None


async def update_user_settings(
    session: aiohttp.ClientSession,
    token: str,
    training_allowed: bool,
) -> bool:
    """更新用户设置。

    Args:
        session: aiohttp ClientSession。
        token: Bearer 令牌。
        training_allowed: 是否允许数据训练。

    Returns:
        是否成功。
    """
    headers = build_headers(token)
    try:
        async with session.post(
            "https://{}/api/v0/users/update_settings".format(DEFAULT_HOST),
            headers=headers,
            json={"training_allowed": training_allowed},
            timeout=aiohttp.ClientTimeout(total=15),
            ssl=False,
        ) as resp:
            return resp.status == 200
    except Exception as exc:
        logger.warning("update_user_settings 失败: %s", exc)
        return False


async def get_client_settings(
    session: aiohttp.ClientSession,
    device_id: str,
    scope: str = "",
) -> Optional[Dict[str, Any]]:
    """获取远程特征开关。

    Args:
        session: aiohttp ClientSession。
        device_id: 设备 ID。
        scope: 作用域（可选）。

    Returns:
        设置字典或 None。
    """
    headers = build_basic_headers()
    params: Dict[str, str] = {"did": device_id}
    if scope:
        params["scope"] = scope
    try:
        async with session.get(
            "https://{}/api/v0/client/settings".format(DEFAULT_HOST),
            headers=headers,
            params=params,
            timeout=aiohttp.ClientTimeout(total=15),
            ssl=False,
        ) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()
            return data.get("data", {}).get("biz_data")
    except Exception as exc:
        logger.warning("get_client_settings 失败: %s", exc)
        return None


async def export_all_history(
    session: aiohttp.ClientSession,
    token: str,
) -> Optional[Dict[str, Any]]:
    """导出所有历史数据。

    Args:
        session: aiohttp ClientSession。
        token: Bearer 令牌。

    Returns:
        导出状态字典或 None。
    """
    headers = build_headers(token)
    try:
        async with session.get(
            "https://{}/api/v0/users/export_all".format(DEFAULT_HOST),
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=30),
            ssl=False,
        ) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()
            return data.get("data", {}).get("biz_data")
    except Exception as exc:
        logger.warning("export_all_history 失败: %s", exc)
        return None
