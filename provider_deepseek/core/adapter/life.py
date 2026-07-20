from __future__ import annotations

"""DeepSeek 客户端后台生命周期任务混入类。

从 ``client.py`` 拆分而来，承载账号登录、WASM 定期检查、HIF 令牌定期刷新
等后台协程逻辑，减少 ``client.py`` 行数并保持职责单一。
本模块只提供 Mixin，供 ``DeepseekClient`` 组合使用，不单独实例化。
"""

import asyncio

from src.foundation.logger import get_logger

from provider_deepseek.core.adapter.helpers.pmtutil import Account
from provider_deepseek.core.guard.hif import fetch_hif_tokens
from provider_deepseek.core.guard.pow import WasmPow, download_wasm
from provider_deepseek.core.protocol.consts import HIF_REFRESH_INTERVAL
from provider_deepseek.core.user.userapi import login

logger = get_logger(__name__)


class _ClientLifecycleMixin:
    """封装后台登录 / WASM 检查 / HIF 刷新协程的混入类，供 ``DeepseekClient`` 继承。

    依赖宿主类提供以下属性：
    ``_session``、``_pow``、``_accounts``、``_hif_managers``、``_closing``，
    以及 ``_rebuild_candidates`` 方法。
    """

    async def background_setup(self) -> None:
        """后台完善：下载 WASM 并并发登录所有账号。"""
        asyncio.ensure_future(download_wasm(self._session))
        asyncio.ensure_future(self._bg_wasm_check())
        asyncio.ensure_future(self._bg_hif_refresh())

        tasks = [
            asyncio.ensure_future(self._login_account(account))
            for account in self._accounts
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for account, result in zip(self._accounts, results):
            if isinstance(result, Exception):
                logger.error("deepseek 登录失败 %s: %s", account.username, result)

    async def _bg_wasm_check(self) -> None:
        """后台每 24 小时检查并更新 WASM。"""
        while not self._closing:
            await asyncio.sleep(86400)
            if self._closing:
                break
            try:
                await download_wasm(self._session)
                self._pow = WasmPow()
            except Exception as exc:
                logger.warning("WASM 更新失败: %s", exc)

    async def _bg_hif_refresh(self) -> None:
        """后台每隔一段时间刷新所有账号的 HIF 令牌。"""
        while True:
            await asyncio.sleep(HIF_REFRESH_INTERVAL)
            for account in self._accounts:
                if not account.token:
                    continue
                mgr = self._hif_managers.get(account.username)
                if mgr is None:
                    continue
                try:
                    leim, dliq, expire = await fetch_hif_tokens(self._session)
                    mgr._leim = leim
                    mgr._dliq = dliq
                    mgr._expire_at = expire
                except Exception as exc:
                    logger.warning("HIF 刷新失败 %s: %s", account.username, exc)

    async def _login_account(self, account: Account) -> None:
        """登录单个账号并更新 token。

        Args:
            account: 账号对象。
        """
        token, user_id = await login(
            self._session, account.username, account.password
        )
        account.token = token
        account.user_id = user_id
        logger.info("deepseek 登录成功: %s (id=%s)", account.username, user_id)

        # 立即获取 HIF 令牌
        mgr = self._hif_managers.get(account.username)
        if mgr is not None:
            try:
                leim, dliq, expire = await fetch_hif_tokens(self._session)
                mgr._leim = leim
                mgr._dliq = dliq
                mgr._expire_at = expire
            except Exception as exc:
                logger.warning("首次 HIF 令牌获取失败 %s: %s", account.username, exc)

        self._rebuild_candidates()
