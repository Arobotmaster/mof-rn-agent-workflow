"""Shared Pydantic base classes for structured agent outputs."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class AgentBaseModel(BaseModel):
    """Base model for structured outputs returned by LangGraph agents.

    This class centralizes common configuration for schemas that are exposed to
    LLM tool responses, ensuring consistent serialization and validation rules.
    Downstream models should inherit from this base rather than directly from
    ``pydantic.BaseModel``.
    """

    model_config = ConfigDict(populate_by_name=True, extra="forbid", strict=True)


class VerificationSignal(AgentBaseModel):
    """AgentFlow 风格的统一验证信号
    
    所有 Agent 执行后的标准附加输出，用于控制流决策。
    
    Attributes:
        status: 验证状态
            - pass: 结果满足要求，可以继续下一步或结束
            - revise: 需要修正/补充，建议重试或调整策略
            - fail: 彻底失败，无法修复
        reasoning: 判断理由（人类可读的解释）
        next_step_hint: 给 Router 的下一步建议（可选）
        completeness_score: 完整度评分 0.0-1.0
        missing_info: 缺失的关键信息列表（可选）
    """
    
    status: Literal["pass", "revise", "fail"] = Field(
        description="pass=结果满足要求, revise=需要修正/补充, fail=彻底失败"
    )
    reasoning: str = Field(
        description="判断理由，人类可读的解释"
    )
    next_step_hint: Optional[str] = Field(
        default=None,
        description="给 Router 的下一步建议，例如 '切换到 web 搜索'"
    )
    completeness_score: float = Field(
        ge=0.0,
        le=1.0,
        default=0.0,
        description="完整度评分，0.0-1.0"
    )
    missing_info: list[str] = Field(
        default_factory=list,
        description="缺失的关键信息列表"
    )
    
    # 便捷方法
    def should_continue(self) -> bool:
        """是否应该继续执行（需要修正）"""
        return self.status == "revise"
    
    def should_stop(self) -> bool:
        """是否应该停止（成功或失败）"""
        return self.status in ["pass", "fail"]
    
    def is_success(self) -> bool:
        """是否成功"""
        return self.status == "pass"


__all__ = ["AgentBaseModel", "VerificationSignal"]

