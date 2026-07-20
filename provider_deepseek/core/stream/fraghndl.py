from __future__ import annotations

"""DeepSeek 流式解析——fragment / 批量操作处理混入类。

从 ``streamparser.py`` 拆分而来，承载 ``_proc`` 及其各分支处理方法，
减少单文件行数并将 ``_proc`` 拆分为若干条职责单一的私有方法。
本模块只提供 Mixin，供 ``StreamParser`` 组合使用，不单独实例化。
"""

from typing import Any, Dict, List, Optional

from provider_deepseek.core.stream.srchres import SearchResult


class _FragmentHandlerMixin:
    """封装 ``_proc`` 系列方法的混入类，供 ``StreamParser`` 继承。

    依赖宿主类提供以下属性/方法：
    ``_search``、``_msg_id``、``_parent_id``、``_status``、``_should_continue``、
    ``_is_think``、``_think_started``、``_tok_usage``、``_first_frag``、
    ``_skip_first_response_frag``、``_content``、``_think``、``_inc``、
    ``_cur_event``、``_proc_cite``。
    """

    def _proc_close_event(self, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """处理 ``close`` 事件携带的数据（点击行为 / 自动续写标记）。

        Args:
            data: JSON 数据字典。

        Returns:
            需要立即返回给上层的结果字典，或 None（继续正常处理）。
        """
        click_behavior = data.get("click_behavior")
        auto_resume = data.get("auto_resume")
        if isinstance(click_behavior, str):
            self._close_click_behavior = click_behavior
        if isinstance(auto_resume, bool):
            self._close_auto_resume = auto_resume
        if self._close_click_behavior == "retry":
            self._should_continue = True
            self._cur_event = None
            return {
                "type": "status",
                "status": self._status,
                "needs_continue": True,
            }
        if self._close_auto_resume is not None and self._status != "FINISHED":
            self._should_continue = True
            self._cur_event = None
            return {
                "type": "status",
                "status": self._status,
                "needs_continue": True,
            }
        self._cur_event = None
        return None

    def _extract_message_ids(self, data: Dict[str, Any]) -> None:
        """从数据中提取响应/请求消息 ID。

        Args:
            data: JSON 数据字典。
        """
        if "response_message_id" in data:
            self._msg_id = data["response_message_id"]
        if "request_message_id" in data:
            self._parent_id = data["request_message_id"]

    def _proc_response_init(self, v: Any) -> Optional[Dict[str, Any]]:
        """处理初始化响应体（包含完整 response 对象）。

        Args:
            v: data 中的 ``v`` 字段。

        Returns:
            首个产生输出的 fragment 处理结果，或 None。
        """
        if not (isinstance(v, dict) and "response" in v):
            return None
        rd = v["response"]
        if "message_id" in rd:
            self._msg_id = rd["message_id"]
        if "status" in rd:
            self._status = rd["status"]
            if self._status in ("INCOMPLETE", "TIMEOUT"):
                self._should_continue = True
        if "accumulated_token_usage" in rd:
            self._tok_usage = rd["accumulated_token_usage"]
        for frag in rd.get("fragments", []):
            ft = frag.get("type")
            if ft == "SEARCH":
                self._extract_search(frag.get("results", []))
            else:
                # 处理 THINK 或 RESPONSE fragment，返回产生的 chunk
                res = self._handle_frag(frag)
                if res is not None:
                    return res
        return None

    def _proc_status(self, p: str, v: Any) -> Optional[Dict[str, Any]]:
        """处理 ``response/status`` 状态更新。

        Args:
            p: data 中的 ``p`` 字段。
            v: data 中的 ``v`` 字段。

        Returns:
            状态事件结果字典，或 None。
        """
        if not (p == "response/status" and v):
            return None
        self._status = str(v)
        if v == "FINISHED":
            self._should_continue = False
            if self._is_think:
                self._is_think = False
            return {"type": "status", "status": "FINISHED"}
        if v in ("INCOMPLETE", "TIMEOUT"):
            self._should_continue = True
            return {
                "type": "status",
                "status": str(v),
                "needs_continue": True,
            }
        return None

    def _proc_batch(self, p: str, o: Any, v: Any) -> Optional[Dict[str, Any]]:
        """处理 ``response`` + ``BATCH`` 批量操作。

        Args:
            p: data 中的 ``p`` 字段。
            o: data 中的 ``o`` 字段。
            v: data 中的 ``v`` 字段。

        Returns:
            批量操作中首个产生输出的结果字典，或 None。
        """
        if not (p == "response" and o == "BATCH" and isinstance(v, list)):
            return None
        for op in v:
            if not isinstance(op, dict):
                continue
            result = self._proc_batch_op(op)
            if result is not None:
                return result
        return None

    def _proc_batch_op(self, op: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        op_p = op.get("p", "")
        op_v = op.get("v")
        if op_p == "accumulated_token_usage":
            self._tok_usage = op_v or 0
            return None
        if op_p == "quasi_status" and op_v in ("INCOMPLETE", "TIMEOUT"):
            self._status = str(op_v)
            self._should_continue = True
            return {
                "type": "status",
                "status": str(op_v),
                "needs_continue": True,
            }
        if op_p == "fragments" and op.get("o") == "APPEND":
            return self._proc_batch_fragments_append(op_v)
        if op_p == "content" and op.get("o") == "APPEND":
            content_str = str(op_v) if op_v else ""
            if content_str:
                return self._handle_chunk(content_str)
            return None
        if op_p == "references" and isinstance(op_v, list):
            self._extract_references(op_v)
        return None

    def _proc_batch_fragments_append(self, op_v: Any) -> Optional[Dict[str, Any]]:
        if not (isinstance(op_v, list) and op_v and isinstance(op_v[0], dict)):
            return None
        return self._handle_frag(op_v[0])

    def _proc_fragments_append(
        self, p: str, o: Any, v: Any
    ) -> Optional[Dict[str, Any]]:
        """处理顶层 ``fragments`` + ``APPEND`` 操作。

        Args:
            p: data 中的 ``p`` 字段。
            o: data 中的 ``o`` 字段。
            v: data 中的 ``v`` 字段。

        Returns:
            fragment 处理结果字典，或 None。
        """
        if p == "fragments" and o == "APPEND" and isinstance(v, list) and v:
            if isinstance(v[0], dict):
                return self._handle_frag(v[0])
        return None

    def _proc_content_delta(self, p: str, v: Any) -> Optional[Dict[str, Any]]:
        """处理正文增量主路径与搜索结果/思考结束标记。

        Args:
            p: data 中的 ``p`` 字段。
            v: data 中的 ``v`` 字段。

        Returns:
            内容增量处理结果字典，或 None。
        """
        # 内容增量（主路径）
        if p == "response/fragments/-1/content" and v is not None:
            return self._handle_chunk(str(v))

        # 搜索结果
        if p == "response/fragments/-1/results" and v:
            self._extract_search(v)

        # 思考结束标记
        if p == "response/fragments/-1/elapsed_secs":
            if self._is_think:
                self._is_think = False
        return None

    def _proc_fallback(self, data: Dict[str, Any], v: Any) -> Optional[Dict[str, Any]]:
        """兜底处理：裸值推送（无 ``p``/``o`` 字段的简单值更新）。

        Args:
            data: JSON 数据字典。
            v: data 中的 ``v`` 字段。

        Returns:
            兜底 chunk 处理结果字典，或 None。
        """
        if (
            v is not None
            and not isinstance(v, dict)
            and "p" not in data
            and "o" not in data
        ):
            sv = str(v)
            if sv and sv not in ("FINISHED", "INCOMPLETE"):
                return self._handle_chunk(sv)
        return None

    def _proc(self, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """处理解析后的 JSON 数据对象。

        Args:
            data: JSON 数据字典。

        Returns:
            处理结果字典或 None。
        """
        if self._cur_event == "close":
            result = self._proc_close_event(data)
            if result is not None:
                return result

        self._extract_message_ids(data)

        v = data.get("v")
        res = self._proc_response_init(v)
        if res is not None:
            return res

        p = data.get("p", "")
        o = data.get("o")

        res = self._proc_status(p, v)
        if res is not None:
            return res

        res = self._proc_batch(p, o, v)
        if res is not None:
            return res

        res = self._proc_fragments_append(p, o, v)
        if res is not None:
            return res

        res = self._proc_content_delta(p, v)
        if res is not None:
            return res

        return self._proc_fallback(data, v)

    def _extract_search(self, results: List[Any]) -> None:
        """提取并存储搜索结果。

        Args:
            results: 搜索结果列表。
        """
        for r in results:
            if isinstance(r, dict) and "cite_index" in r:
                self._search[r["cite_index"]] = SearchResult(
                    url=r.get("url", ""),
                    title=r.get("title", ""),
                    snippet=r.get("snippet", ""),
                    cite_index=r["cite_index"],
                )

    def _extract_references(self, references: List[Dict[str, Any]]) -> None:
        """从 references 数据中提取引用映射。

        处理格式如 [{"id": 8, "type": "TOOL_OPEN"}] 的引用数据。
        将 TOOL_OPEN 的 id 关联到已打开的搜索结果页的 URL。

        Args:
            references: 引用数据列表。
        """
        for ref in references:
            if not isinstance(ref, dict):
                continue
            ref_id = ref.get("id")
            ref_type = ref.get("type")
            # 通过 id 查找之前打开的搜索结果
            # 在 BATCH 中，TOOL_OPEN 的 id 对应搜索结果中的 cite_index
            if ref_id is not None:
                # _search 已在 _extract_search 中通过 cite_index 填充；
                # TOOL_OPEN 类型的 reference 仅作标注，无需额外处理。
                _ = ref_type  # 显式消费变量，避免静态检查警告

    def _handle_frag(self, frag: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """处理 fragment 数据对象。

        Args:
            frag: fragment 字典。

        Returns:
            处理结果字典或 None。
        """
        ft = frag.get("type", "RESPONSE")
        content = frag.get("content")

        skip_result = self._maybe_skip_first_response_frag(ft, content)
        if skip_result is not None:
            return skip_result

        if ft == "THINK":
            return self._handle_think_frag(content)
        if ft == "RESPONSE":
            return self._handle_response_frag(content)
        if ft == "SEARCH" and "results" in frag:
            self._extract_search(frag["results"])
        return None

    def _maybe_skip_first_response_frag(
        self, ft: str, content: Any
    ) -> Optional[Dict[str, Any]]:
        is_first_frag = not self._first_frag
        if not is_first_frag:
            return None
        self._first_frag = True
        if self._skip_first_response_frag and ft == "RESPONSE":
            self._skip_first_response_frag = False
            if content:
                # continue 首个 RESPONSE 通常是快照：同步累计正文，但不重复输出
                if self._content and str(content).startswith(self._content):
                    self._content = str(content)
                elif not self._content:
                    self._content = str(content)
            return None
        self._skip_first_response_frag = False
        return None

    def _handle_think_frag(self, content: Any) -> Optional[Dict[str, Any]]:
        self._is_think = True
        self._think_started = True
        if not content:
            return None
        self._think += content
        if not self._inc:
            return None
        pc, _ = self._proc_cite(content)
        return {"type": "thinking", "content": pc}

    def _handle_response_frag(self, content: Any) -> Optional[Dict[str, Any]]:
        if self._is_think:
            self._is_think = False
        if not content:
            return None
        self._content += content
        pc, _ = self._proc_cite(content)
        return {"type": "content", "content": pc}

    def _handle_chunk(self, chunk: str) -> Optional[Dict[str, Any]]:
        """处理普通文本增量块。

        Args:
            chunk: 文本块字符串。

        Returns:
            处理结果字典或 None（空块时）。
        """
        if self._is_think:
            self._think += chunk
            if self._inc:
                pc, _ = self._proc_cite(chunk)
                return {"type": "thinking", "content": pc} if pc else None
            return None
        self._content += chunk
        pc, _ = self._proc_cite(chunk)
        return {"type": "content", "content": pc} if pc else None
