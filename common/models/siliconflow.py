"""SiliconFlow model integrations for ReAct agent."""

import os
from typing import Any, Iterator, Optional

from langchain_core.messages import BaseMessage, AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_siliconflow import ChatSiliconFlow

from ..utils import normalize_region


class ChatSiliconFlowFixed(ChatSiliconFlow):
    """
    Wrapper around ChatSiliconFlow to fix response_metadata duplication bug.

    The langchain-siliconflow package has a bug where finish_reason and model_name
    get concatenated multiple times in response_metadata, resulting in strings like:
    "tool_callstool_callstool_calls..." and "model/namemodel/namemodel/name...".

    This wrapper intercepts the responses and cleans the metadata.
    """

    @staticmethod
    def _clean_metadata_field(value: str) -> str:
        """Clean a duplicated metadata field by extracting the first occurrence."""
        if not isinstance(value, str):
            return value

        # Handle finish_reason
        if "tool_calls" in value:
            return "tool_calls"
        if "stop" in value:
            return "stop"
        if "length" in value:
            return "length"

        # Handle model_name (e.g., "org/modelorg/model..." → "org/model")
        if "/" in value:
            parts = value.split("/")
            if len(parts) >= 2:
                # Find first complete pattern by looking for repetition
                first_part = parts[0]
                second_part = parts[1]
                # Extract until we see repetition
                return f"{first_part}/{second_part}"

        return value

    def _create_chat_result(self, response: Any, generation_info: Optional[dict] = None) -> ChatResult:
        """Override to clean duplicated metadata and make it immutable."""
        result = super()._create_chat_result(response, generation_info)

        # Fix response_metadata in each generation
        for generation in result.generations:
            if isinstance(generation, ChatGeneration):
                msg = generation.message
                if isinstance(msg, AIMessage) and msg.response_metadata:
                    # Create a cleaned copy of metadata
                    cleaned_metadata = {}
                    for key, value in msg.response_metadata.items():
                        if key in ("finish_reason", "model_name") and isinstance(value, str):
                            cleaned_metadata[key] = self._clean_metadata_field(value)
                        else:
                            cleaned_metadata[key] = value

                    # Create a NEW AIMessage with cleaned metadata to avoid reference issues
                    # This ensures that any subsequent access gets the cleaned version
                    new_msg = AIMessage(
                        content=msg.content,
                        additional_kwargs=msg.additional_kwargs,
                        response_metadata=cleaned_metadata,  # Fresh dict
                        id=msg.id,
                        name=msg.name,
                        tool_calls=msg.tool_calls if hasattr(msg, 'tool_calls') else [],
                        invalid_tool_calls=msg.invalid_tool_calls if hasattr(msg, 'invalid_tool_calls') else [],
                        usage_metadata=msg.usage_metadata if hasattr(msg, 'usage_metadata') else None,
                    )
                    generation.message = new_msg

        return result

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGeneration]:
        """Override streaming to clean metadata."""
        for chunk in super()._stream(messages, stop, run_manager, **kwargs):
            # Clean metadata in streaming chunks
            if isinstance(chunk, ChatGeneration):
                msg = chunk.message
                if isinstance(msg, AIMessage) and msg.response_metadata:
                    # Create cleaned metadata
                    cleaned_metadata = {}
                    for key, value in msg.response_metadata.items():
                        if key in ("finish_reason", "model_name") and isinstance(value, str):
                            cleaned_metadata[key] = self._clean_metadata_field(value)
                        else:
                            cleaned_metadata[key] = value

                    # Create new message with cleaned metadata
                    new_msg = AIMessage(
                        content=msg.content,
                        additional_kwargs=msg.additional_kwargs,
                        response_metadata=cleaned_metadata,
                        id=msg.id,
                        name=msg.name,
                        tool_calls=msg.tool_calls if hasattr(msg, 'tool_calls') else [],
                        invalid_tool_calls=msg.invalid_tool_calls if hasattr(msg, 'invalid_tool_calls') else [],
                        usage_metadata=msg.usage_metadata if hasattr(msg, 'usage_metadata') else None,
                    )
                    chunk.message = new_msg

            yield chunk


def create_siliconflow_model(
    model_name: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    region: Optional[str] = None,
    **kwargs: Any,
) -> ChatSiliconFlow:
    """Create a SiliconFlow model using ChatSiliconFlow.

    Args:
        model_name: The model name (e.g., 'Qwen/Qwen3-8B', 'THUDM/GLM-4.1V-9B-Thinking')
        api_key: SiliconFlow API key (defaults to env var SILICONFLOW_API_KEY)
        base_url: Custom base URL for API (optional)
        region: Region setting ('prc'/'cn' for China, 'international'/'en' for global)
                Defaults to env var REGION
        **kwargs: Additional model parameters

    Returns:
        Configured ChatSiliconFlow instance
    """
    # Get API key from env if not provided
    if api_key is None:
        api_key = os.getenv("SILICONFLOW_API_KEY")

    # Get region from env if not provided
    if region is None:
        region = os.getenv("REGION")

    # Set base URL based on region if not explicitly provided
    if base_url is None and region:
        # Normalize region aliases
        normalized_region = normalize_region(region)
        if normalized_region == "prc":
            base_url = "https://api.siliconflow.cn/v1"
        elif normalized_region == "international":
            base_url = "https://api.siliconflow.com/v1"

    # Create ChatSiliconFlow configuration
    config = {"model": model_name, "api_key": api_key, **kwargs}

    # Only add base_url if explicitly provided
    if base_url is not None:
        config["base_url"] = base_url

    # Use fixed version to avoid metadata duplication bug
    return ChatSiliconFlowFixed(**config)
