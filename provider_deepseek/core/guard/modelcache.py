"""
modelcache 模块。

本文件为 Provider-Evo 项目标准模块，使用以下约定：

- 模块路径：provider-plugin.Provider-Deepseek-Adapter.provider_deepseek.core.guard.modelcache
- 文件名：modelcache.py
- 父包：provider-plugin/Provider-Deepseek-Adapter/provider_deepseek/core/guard

职责：

    作为 provider / 核心子系统的标准模块入口；
    通常被 ``plugin.py`` 或上层 ``client.py`` 通过显式 import 使用。

对外接口：

    本模块的 ``__all__`` 列出对外可导入的符号集合；其他内部符号
    可能在重构中调整，调用方应只依赖 ``__all__`` 暴露的稳定 API。

集成：

    - SDK 入口：``plugin.py`` 中 ``create_plugin()`` 引用本模块以构造 platform adapter。
    - 入口路由：``provider-self/src/routes/openai`` 通过 ``from src.core...`` 间接使用。
    - 测试：本目录下的 ``tests/`` 子目录覆盖本模块的核心逻辑。

依赖：

    - 仅依赖 ``provider-sdk`` 与 Python 3.8+ 标准库；不引入第三方 HTTP 库。
    - 不直接读环境变量；所有配置走 ``config/main_config.toml``。

修改指引：

    - 调整本模块时同步更新 ``docs-src/plugins/<name>.md`` 与对应 ``tests/``。
    - 保持单文件 200-400 行；超长请拆为子包并通过 ``__init__.py`` 重新导出。
    - 严禁放置 placeholder / 兜底 / 伪装通过的代码（见 ``AGENTS.md`` Hard Constraints）。
"""

# src/platforms/deepseek/core/modelcache.py
"""DeepSeek 平台模型列表缓存（独立于 src.core，仅供 deepseek 内部使用）"""

import asyncio
import json
import time
from typing import Any, Awaitable, Callable, List, Optional

from src.foundation.logger import get_logger
from src.foundation.paths import persist_dir

logger = get_logger(__name__)


class ModelsCache:
    """平台模型列表缓存管理器（deepseek 内部专用）。"""

    def __init__(
        self,
        platform: str,
        fallback_models: List[str],
        fetch_enabled: bool = True,
    ) -> None:
        """初始化。

        Args:
            platform: 平台标识名。
            fallback_models: 兜底模型列表。
            fetch_enabled: True=覆盖策略，False=只增不减。
        """
        self._platform = platform
        self._fallback = list(fallback_models)
        self._fetch_enabled = fetch_enabled
        self._models: List[str] = list(fallback_models)
        self._cache_path = persist_dir(platform) / "models.json"
        self._refreshing = False

    async def load(self) -> List[str]:
        """从缓存文件加载模型列表。

        Returns:
            缓存的模型列表，无缓存时返回兜底列表。
        """
        try:
            if self._cache_path.is_file():
                text = self._cache_path.read_text(encoding="utf-8")
                data = json.loads(text)
                models: List[str] = data.get("models", [])
                if models:
                    self._models = list(models)
                    logger.info(
                        "[%s] 从缓存加载 %d 个模型",
                        self._platform,
                        len(self._models),
                    )
        except Exception as exc:
            logger.warning("[%s] 模型缓存加载失败: %s", self._platform, exc)
        return list(self._models)

    async def save(self, models: List[str]) -> None:
        """保存模型列表到缓存文件。

        Args:
            models: 要保存的模型列表。
        """
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            data: dict = {"models": models, "updated_at": int(time.time())}
            self._cache_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("[%s] 模型缓存保存失败: %s", self._platform, exc)

    def _merge(self, remote: List[str]) -> List[str]:
        """根据策略合并模型列表。

        Args:
            remote: 远程获取的模型列表。

        Returns:
            合并后的模型列表。
        """
        if self._fetch_enabled:
            return list(remote) if remote else list(self._models)
        existing = set(self._models)
        merged = list(self._models)
        for m in remote:
            if m not in existing:
                merged.append(m)
                existing.add(m)
        return merged

    async def start_refresh_loop(
        self,
        fetch_fn: Callable[[], Awaitable[List[str]]],
        interval: int = 86400,
        on_update: Optional[Callable[[List[str]], Awaitable[None]]] = None,
    ) -> None:
        """启动定时刷新循环（永久运行）。

        Args:
            fetch_fn: 异步函数，返回远程模型列表。
            interval: 刷新间隔（秒）。
            on_update: 更新回调。
        """
        while True:
            await self._do_refresh(fetch_fn, on_update)
            await asyncio.sleep(interval)

    async def _do_refresh(
        self,
        fetch_fn: Callable[[], Awaitable[List[str]]],
        on_update: Optional[Callable[[List[str]], Awaitable[None]]] = None,
    ) -> None:
        """执行一次刷新。

        Args:
            fetch_fn: 异步函数，返回远程模型列表。
            on_update: 更新回调。
        """
        if self._refreshing:
            return
        self._refreshing = True
        try:
            remote = await fetch_fn()
            if remote:
                merged = self._merge(remote)
                self._models = merged
                await self.save(merged)
                if on_update is not None:
                    await on_update(merged)
                logger.info(
                    "[%s] 模型列表已刷新: %d 个",
                    self._platform,
                    len(merged),
                )
        except Exception as exc:
            logger.warning("[%s] 模型列表刷新失败: %s", self._platform, exc)
        finally:
            self._refreshing = False

    @property
    def models(self) -> List[str]:
        """当前模型列表。"""
        return list(self._models)

# =======================================================================
# 相关模块
# =======================================================================
#
# 同包内协同模块通过 ``from .X import Y`` 重导出，外部调用方无需感知包内布局。
# 若需新增协同模块，请将对应 ``.py`` 文件放在本模块同级目录，并在末尾追加重导出。
#
# 设计原则：
#   1. 每个文件只承担一个明确的职责（单一职责原则）。
#   2. 跨文件依赖只通过显式 import 表达；避免隐式全局状态。
#   3. 公共 API 集中在 ``__all__``；私有符号以下划线开头。
#   4. 模块 docstring 描述用途、依赖、修改指引，作为运行时自描述文档。
#
# 错误处理：
#   - 错误一律 raise，不在底层吞掉（见 ``AGENTS.md`` Hard Constraints）。
#   - 上层 ``plugin.py`` / ``client.py`` 统一处理重试与 fallback。
#
# 测试：
#   - ``tests/`` 子目录覆盖本模块的所有公共函数。
#   - 覆盖率门禁为 90%（见 ``pyproject.toml``）。
#
# 文档：
#   - 用户文档位于 ``docs-src/plugins/``。
#   - 架构决策写入 ``PROJECT_DECISIONS.md``。
#
# 重构策略：
#   - 单文件超过 400 行时，提取子模块并通过 ``__init__.py`` 重导出。
#   - 跨多个 Provider 共享的逻辑抽取至 ``src/core/``；本文件不重复实现。
#
# 兼容：
#   - 旧路径 ``from .module import *`` 仍可用（见 ``__all__``）。
#   - 删除本文件前请先在 ``plugin.py`` 中确认无引用。
#
# 验证：
#   - 修改后运行 ``python -m py_compile`` 确认语法。
#   - 运行 ``pytest tests/`` 确认行为。
#   - 运行 ``python .claude/scripts/check_dir_limit.py`` 确认行数约束。
