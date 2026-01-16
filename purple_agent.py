"""
Time Series Purple Agent - Base Implementation (No Tools)

This is a baseline purple agent for the AgentX Time Series benchmark.
It receives prompts from the green agent and responds with JSON-formatted answers
or forecasts, using only the LLM's reasoning capabilities (no tools).

This agent is designed to be:
1. Tool-free: Tests raw model performance on timeseries tasks
2. Extensible: Easy to add tools, change prompts, or swap models
3. Best-effort: Optimized prompt structure for timeseries performance

For workshop participants: See README.md for extension instructions.
"""

import argparse
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

import uvicorn
from dotenv import load_dotenv

load_dotenv()

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentSkill
from a2a.utils import new_agent_text_message

# Import prompt engine for optimal timeseries prompting
from prompt_engine import build_system_prompt, extract_task_info, format_response
# Import prompt processor for extensible prompt post-processing
from prompt_processor import post_process_prompt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("purple_agent")

# ===========================
# LLM Configuration
# ===========================
# All settings can be overridden via environment variables or command-line arguments.
# This allows purple agent developers to easily configure their preferred model and provider.
#
# Model Selection:
# - Set PURPLE_AGENT_MODEL to your preferred model
# - For OpenRouter: use provider-prefixed format (e.g., "openai/gpt-4o", "anthropic/claude-3-5-sonnet")
# - For OpenAI: use bare model name (e.g., "gpt-4o", "gpt-4-turbo")
# - The system automatically normalizes model names based on which API key is present
#
# Provider Selection:
# - Set OPENROUTER_API_KEY to use OpenRouter (supports multiple model providers)
# - Set OPENAI_API_KEY to use OpenAI directly
# - If both are set, OpenRouter takes precedence
#
# Examples:
#   export OPENROUTER_API_KEY=sk-or-...
#   export PURPLE_AGENT_MODEL=anthropic/claude-3-5-sonnet-20241022
#
#   OR
#
#   export OPENAI_API_KEY=sk-proj-...
#   export PURPLE_AGENT_MODEL=gpt-4o
#
DEFAULT_MODEL = os.getenv("PURPLE_AGENT_MODEL", "openai/gpt-4o")
DEFAULT_TEMPERATURE = float(os.getenv("PURPLE_AGENT_TEMPERATURE", "0.0"))
DEFAULT_MAX_TOKENS = int(os.getenv("PURPLE_AGENT_MAX_TOKENS", "4000"))


def get_llm_client():
    """
    Get the LLM client based on environment configuration.

    Supports:
    - OpenAI (via openai package with OPENAI_API_KEY)
    - OpenRouter (via openai package with OPENROUTER_API_KEY and base_url)

    Auto-detects provider based on environment variables:
    - If OPENROUTER_API_KEY is set, uses OpenRouter
    - Otherwise, uses OpenAI (requires OPENAI_API_KEY)

    Returns:
        Callable that takes (messages, model, temperature, max_tokens) and returns response
    """
    try:
        from openai import OpenAI, APIError, APIConnectionError, RateLimitError, AuthenticationError
    except ImportError:
        raise ImportError(
            "OpenAI package is required. Install with: pip install openai"
        )

    # Check for OpenRouter API key first (preferred if both exist)
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if openrouter_api_key:
        # Use OpenRouter with correct base URL
        # Note: OpenRouter is fully OpenAI-compatible at /api/v1 endpoint
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=openrouter_api_key,
            default_headers={
                # Optional: helps OpenRouter route requests and provide better support
                "HTTP-Referer": "https://github.com/usc-melady/agentx",
                "X-Title": "AgentX Purple Agent",
            }
        )

        def llm_call(messages, model, temperature, max_tokens):
            """
            OpenRouter inference with robust error handling.

            OpenRouter requires provider-prefixed model names (e.g., "openai/gpt-4o").
            If a bare model name is passed, we attempt to add a reasonable prefix.
            """
            # Normalize model name for OpenRouter
            # OpenRouter requires format: "provider/model-name"
            if "/" not in model:
                # Bare model name detected - add provider prefix
                # Common heuristics for auto-prefixing:
                if model.startswith("gpt-") or model.startswith("o1-"):
                    normalized_model = f"openai/{model}"
                    logger.warning(
                        f"Bare model name '{model}' detected. "
                        f"Auto-prefixing to '{normalized_model}' for OpenRouter. "
                        f"Recommend using explicit provider prefix."
                    )
                elif model.startswith("claude-"):
                    normalized_model = f"anthropic/{model}"
                    logger.warning(
                        f"Bare model name '{model}' detected. "
                        f"Auto-prefixing to '{normalized_model}' for OpenRouter. "
                        f"Recommend using explicit provider prefix."
                    )
                elif model.startswith("gemini-"):
                    normalized_model = f"google/{model}"
                    logger.warning(
                        f"Bare model name '{model}' detected. "
                        f"Auto-prefixing to '{normalized_model}' for OpenRouter. "
                        f"Recommend using explicit provider prefix."
                    )
                else:
                    # Unknown provider - fail explicitly rather than silently
                    raise ValueError(
                        f"Model '{model}' requires provider prefix for OpenRouter. "
                        f"Use format 'provider/model' (e.g., 'openai/gpt-4o', 'anthropic/claude-3-5-sonnet')"
                    )
            else:
                normalized_model = model

            try:
                logger.debug(f"OpenRouter API call: model={normalized_model}, temp={temperature}, max_tokens={max_tokens}")
                response = client.chat.completions.create(
                    model=normalized_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

                # Validate response structure to avoid silent failures
                if not response or not response.choices:
                    raise ValueError("OpenRouter returned empty response (no choices)")

                content = response.choices[0].message.content

                # Ensure we never return None or empty string silently
                if content is None:
                    raise ValueError("OpenRouter returned None content")

                if not content.strip():
                    logger.warning("OpenRouter returned empty content string")

                return content

            except AuthenticationError as e:
                # API key is invalid or missing
                logger.error(f"OpenRouter authentication failed: {e}")
                raise RuntimeError(
                    f"OpenRouter authentication failed. Check OPENROUTER_API_KEY. Error: {e}"
                ) from e

            except RateLimitError as e:
                # Rate limit hit - should retry with backoff in production
                logger.error(f"OpenRouter rate limit exceeded: {e}")
                raise RuntimeError(
                    f"OpenRouter rate limit exceeded. Retry after cooldown. Error: {e}"
                ) from e

            except APIConnectionError as e:
                # Network connectivity issue
                logger.error(f"OpenRouter connection error: {e}")
                raise RuntimeError(
                    f"Failed to connect to OpenRouter API. Check network. Error: {e}"
                ) from e

            except APIError as e:
                # General API error (invalid model, bad request, etc.)
                logger.error(f"OpenRouter API error: {e}")
                # Preserve original error for debugging
                raise RuntimeError(
                    f"OpenRouter API error. Model='{normalized_model}'. Error: {e}"
                ) from e

            except Exception as e:
                # Catch-all for unexpected errors - preserve stack trace
                logger.error(f"Unexpected error during OpenRouter inference: {e}", exc_info=True)
                raise RuntimeError(
                    f"Unexpected OpenRouter error. Model='{normalized_model}'. Error: {e}"
                ) from e

        logger.info(f"Using OpenRouter API client (base_url={client.base_url})")
        return llm_call

    elif openai_api_key:
        # Use OpenAI directly
        client = OpenAI(api_key=openai_api_key)

        def llm_call(messages, model, temperature, max_tokens):
            """
            OpenAI inference with robust error handling.

            OpenAI uses bare model names (e.g., "gpt-4o").
            If a provider-prefixed name is passed, we strip the prefix.
            """
            # Normalize model name for OpenAI
            # OpenAI expects bare model names (e.g., "gpt-4o", not "openai/gpt-4o")
            if "/" in model:
                # Provider-prefixed name detected - extract model name
                provider, model_name = model.split("/", 1)
                logger.warning(
                    f"Provider-prefixed model '{model}' detected. "
                    f"Stripping to '{model_name}' for OpenAI API."
                )
                normalized_model = model_name
            else:
                normalized_model = model

            try:
                logger.debug(f"OpenAI API call: model={normalized_model}, temp={temperature}, max_tokens={max_tokens}")
                response = client.chat.completions.create(
                    model=normalized_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

                # Validate response structure to avoid silent failures
                if not response or not response.choices:
                    raise ValueError("OpenAI returned empty response (no choices)")

                content = response.choices[0].message.content

                # Ensure we never return None or empty string silently
                if content is None:
                    raise ValueError("OpenAI returned None content")

                if not content.strip():
                    logger.warning("OpenAI returned empty content string")

                return content

            except AuthenticationError as e:
                logger.error(f"OpenAI authentication failed: {e}")
                raise RuntimeError(
                    f"OpenAI authentication failed. Check OPENAI_API_KEY. Error: {e}"
                ) from e

            except RateLimitError as e:
                logger.error(f"OpenAI rate limit exceeded: {e}")
                raise RuntimeError(
                    f"OpenAI rate limit exceeded. Retry after cooldown. Error: {e}"
                ) from e

            except APIConnectionError as e:
                logger.error(f"OpenAI connection error: {e}")
                raise RuntimeError(
                    f"Failed to connect to OpenAI API. Check network. Error: {e}"
                ) from e

            except APIError as e:
                logger.error(f"OpenAI API error: {e}")
                raise RuntimeError(
                    f"OpenAI API error. Model='{normalized_model}'. Error: {e}"
                ) from e

            except Exception as e:
                logger.error(f"Unexpected error during OpenAI inference: {e}", exc_info=True)
                raise RuntimeError(
                    f"Unexpected OpenAI error. Model='{normalized_model}'. Error: {e}"
                ) from e

        logger.info("Using OpenAI API client")
        return llm_call

    else:
        raise ValueError(
            "No API key found. Set either OPENAI_API_KEY or OPENROUTER_API_KEY environment variable."
        )


def prepare_agent_card(url: str):
    """Create the agent card for the purple agent."""
    skill = AgentSkill(
        id="timeseries_forecasting",
        name="Time Series Forecasting",
        description="Performs time series forecasting and analysis tasks without tools",
        tags=["benchmark", "timeseries", "forecasting", "baseline"],
        examples=[],
    )
    return AgentCard(
        name="Melady_Agent-TS-Base-Purple",
        description="Baseline purple agent for Time Series benchmark (no tools, extensible)",
        url=url,
        version="1.0.0",
        default_input_modes=["text"],
        default_output_modes=["text"],
        capabilities=AgentCapabilities(streaming=False),
        skills=[skill],
    )


class PurpleAgentExecutor(AgentExecutor):
    """
    Executor for the purple agent.
    
    Handles A2A protocol messages from the green agent and responds with
    JSON-formatted answers or forecasts.
    """
    
    def __init__(self, model: str = None, temperature: float = None, max_tokens: int = None):
        """
        Initialize the purple agent executor.
        
        Args:
            model: LLM model identifier (defaults to DEFAULT_MODEL)
            temperature: Sampling temperature (defaults to DEFAULT_TEMPERATURE)
            max_tokens: Maximum tokens in response (defaults to DEFAULT_MAX_TOKENS)
        """
        self.ctx_id_to_messages: Dict[str, List[Dict[str, Any]]] = {}
        self.llm_client = get_llm_client()
        self.model = model or DEFAULT_MODEL
        self.temperature = temperature if temperature is not None else DEFAULT_TEMPERATURE
        self.max_tokens = max_tokens or DEFAULT_MAX_TOKENS
        
        logger.info(
            f"Initialized PurpleAgentExecutor: model={self.model}, "
            f"temperature={self.temperature}, max_tokens={self.max_tokens}"
        )
    
    async def execute(self, context: RequestContext, event_queue: EventQueue):
        """
        Execute a task from the green agent.
        
        Communication Flow (A2A Protocol via Uvicorn):
        1. Green agent sends A2A HTTP POST request to purple agent's /a2a endpoint
        2. Uvicorn (ASGI server) receives request and routes to DefaultRequestHandler
        3. Handler calls this execute() method with context and event_queue
        4. We extract user_input (task prompt) from context.get_user_input()
        5. Post-process the prompt (extensible point for workshop participants)
        6. Build system prompt and prepare messages for LLM
        7. Call LLM API (OpenAI or OpenRouter)
        8. Format response as JSON
        9. Send response back via event_queue.enqueue_event() which returns through A2A protocol
        10. Green agent receives the response to complete the round-trip
        
        Each task is a fresh conversation (new_conversation=True in green agent),
        so we don't maintain context across tasks.
        """
        # Extract the raw task prompt from the green agent
        raw_user_input = context.get_user_input()
        logger.info(f"Received task (context_id={context.context_id[:8]}...): {raw_user_input[:200]}...")
        
        # Extract task information from the prompt
        task_info = extract_task_info(raw_user_input)
        task_type = task_info.get("task_type", "unknown")
        
        # Post-process the prompt (extensible point for workshop participants)
        # This allows custom prompt enhancement without modifying core agent logic
        processed_prompt = post_process_prompt(raw_user_input, task_info)
        
        # Build system prompt optimized for timeseries tasks
        system_prompt = build_system_prompt(task_type, task_info)
        
        # Prepare messages for LLM
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": processed_prompt}
        ]
        
        # Call LLM
        try:
            logger.debug(f"Calling LLM with model={self.model}")
            response_text = self.llm_client(
                messages=messages,
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            logger.info(f"LLM response length: {len(response_text)} chars")
            logger.debug(f"LLM response preview: {response_text[:200]}...")
            
            # Format response as JSON (extract if needed)
            formatted_response = format_response(response_text, task_type, task_info)
            
        except Exception as e:
            logger.error(f"LLM error: {e}", exc_info=True)
            # Return error response in expected format
            if task_type in ["T1", "T3"]:
                formatted_response = json.dumps({"answers": {}, "error": str(e)})
            else:  # T2, T4
                formatted_response = json.dumps({"forecasts": [], "error": str(e)})
        
        # Send response back to green agent via A2A protocol
        # event_queue.enqueue_event() sends the message back through the A2A protocol
        # The green agent receives this as the response to its original A2A request
        await event_queue.enqueue_event(
            new_agent_text_message(formatted_response, context_id=context.context_id)
        )
    
    async def cancel(self, context: RequestContext, event_queue: EventQueue):
        """Handle task cancellation (not implemented for this baseline agent)."""
        logger.warning(f"Cancel requested for context {context.context_id}")
        # For baseline agent, we don't implement cancellation
        # Workshop participants can extend this if needed


def main():
    """
    Main entrypoint for the purple agent server.
    
    Server Architecture:
    - Uvicorn is the ASGI server that hosts the A2A application
    - A2AStarletteApplication creates the A2A-compliant web application
    - DefaultRequestHandler routes incoming A2A requests to PurpleAgentExecutor
    - The executor processes tasks and sends responses back through the A2A protocol
    """
    parser = argparse.ArgumentParser(description="Run the Time Series Purple Agent (baseline, no tools).")
    parser.add_argument("--host", type=str, default=os.getenv("AGENT_HOST", "0.0.0.0"), help="Host to bind")
    parser.add_argument("--port", type=int, default=int(os.getenv("AGENT_PORT", "9019")), help="Port to bind")
    parser.add_argument("--card-url", type=str, default=os.getenv("CARD_URL"), help="External URL for agent card")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="LLM model identifier")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Sampling temperature")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Max tokens in response")
    args = parser.parse_args()
    
    logger.info(f"Starting Time Series Purple Agent on {args.host}:{args.port}")
    logger.info(f"Model: {args.model}, Temperature: {args.temperature}, Max Tokens: {args.max_tokens}")
    
    card_url = args.card_url or f"http://{args.host}:{args.port}/"
    card = prepare_agent_card(card_url)
    
    executor = PurpleAgentExecutor(
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    
    # Request handler routes A2A requests to the executor
    request_handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=InMemoryTaskStore(),
    )
    
    # Create A2A-compliant application
    app = A2AStarletteApplication(
        agent_card=card,
        http_handler=request_handler,
    )
    
    logger.info(f"Agent card available at: {card_url}.well-known/agent.json")
    
    # Start uvicorn server (ASGI server for A2A application)
    # This listens for HTTP requests and routes them through the A2A protocol
    uvicorn.run(
        app.build(),
        host=args.host,
        port=args.port,
        timeout_keep_alive=300,
    )


if __name__ == "__main__":
    main()

