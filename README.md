# Melady Agent TS Base Purple

Baseline purple agent for the AgentX Time Series benchmark. This agent is designed to:

1. **No Tools**: Test raw model performance on timeseries data without any tool use
2. **Extensible**: Easy template for workshop participants to add tools, change prompts, or swap models
3. **Best-Effort**: Optimized prompt structure for timeseries performance

## Quick Start

### Prerequisites

- Python 3.11+
- Docker (for containerization)
- API key for your LLM provider (OpenAI, Anthropic, OpenRouter, etc.)

### Local Development

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Set environment variables**:

   **For OpenAI:**
   ```bash
   export OPENAI_API_KEY="sk-proj-..."
   export PURPLE_AGENT_MODEL="gpt-4o"  # Optional: defaults to "openai/gpt-4o"
   ```

   **For OpenRouter (supports multiple providers):**
   ```bash
   export OPENROUTER_API_KEY="sk-or-..."
   export PURPLE_AGENT_MODEL="anthropic/claude-3-5-sonnet-20241022"
   # Other examples:
   # export PURPLE_AGENT_MODEL="openai/gpt-4o"
   # export PURPLE_AGENT_MODEL="google/gemini-pro-1.5"
   # export PURPLE_AGENT_MODEL="meta-llama/llama-3.1-70b-instruct"
   ```

3. **Run the agent**:
   ```bash
   python purple_agent.py --host 0.0.0.0 --port 9019
   ```

4. **Test the agent card**:
   ```bash
   curl http://localhost:9019/.well-known/agent.json
   ```

### Docker Build & Push to GHCR

1. **Build the image** (from the agent directory):
   ```bash
   docker build --platform linux/amd64 -t ghcr.io/YOUR_USERNAME/melady-ts-base-purple:v1.0 .
   docker tag ghcr.io/YOUR_USERNAME/melady-ts-base-purple:v1.0 ghcr.io/YOUR_USERNAME/melady-ts-base-purple:latest
   ```

2. **Login to GHCR**:
   ```bash
   echo $GITHUB_TOKEN | docker login ghcr.io -u YOUR_USERNAME --password-stdin
   ```

3. **Push the image**:
   ```bash
   docker push ghcr.io/YOUR_USERNAME/melady-ts-base-purple:v1.0
   docker push ghcr.io/YOUR_USERNAME/melady-ts-base-purple:latest
   ```

### Register on AgentBeats

1. Go to [AgentBeats](https://agentbeats.dev) and log in
2. Click "Register Agent" → Select "Purple"
3. Fill in:
   - **Agent Name**: `Melady_Agent-TS-Base-Purple`
   - **Docker Image**: `ghcr.io/YOUR_USERNAME/melady-ts-base-purple:latest`
   - **Repository URL**: Your GitHub repo URL
   - **Environment Variables**:
     - For OpenRouter: `OPENROUTER_API_KEY` and `PURPLE_AGENT_MODEL` (e.g., `anthropic/claude-3-5-sonnet-20241022`)
     - For OpenAI: `OPENAI_API_KEY` and `PURPLE_AGENT_MODEL` (e.g., `gpt-4o`)
4. Copy the agent ID for use in scenario.toml

## Architecture

### Core Files

- **`purple_agent.py`**: Main A2A agent executor
  - Handles A2A protocol messages
  - Calls LLM with optimized prompts
  - Formats responses as JSON

- **`prompt_engine.py`**: Prompt engineering module
  - Extracts task information from prompts
  - Builds task-type-specific system prompts
  - Formats LLM responses to expected JSON structure

- **`agent_card.toml`**: Agent metadata (A2A agent card)

- **`Dockerfile`**: Container definition for GHCR deployment

- **`docker-entrypoint.sh`**: Entrypoint script that handles runtime configuration

### How It Works

1. **Green agent sends task**: The green agent sends a formatted prompt containing:
   - Task type (T1, T2, T3, or T4)
   - Time series data
   - Questions or forecasting requests

2. **Purple agent processes**:
   - Extracts task type and information
   - Builds optimized system prompt for timeseries analysis
   - Calls LLM with the prompt
   - Formats response as JSON

3. **Response format**:
   - **T1/T3** (accuracy tasks): `{"answers": {"q1": "answer1", ...}}`
   - **T2/T4** (forecasting tasks): `{"forecasts": [val1, val2, ...]}`
   - **T4** (with MCQ): Also includes `{"mcq": {"q1": "option_a", ...}}`

4. **Green agent evaluates**: Compares response to ground truth and computes metrics

## Extending the Agent

This agent is designed to be easily extensible for workshop participants. Here are common extension points:

### 1. Change the Model

The `PURPLE_AGENT_MODEL` environment variable allows you to easily switch between models and providers.

**Option A: Environment Variable (Recommended)**
```bash
# Use Claude via OpenRouter
export OPENROUTER_API_KEY="sk-or-..."
export PURPLE_AGENT_MODEL="anthropic/claude-3-5-sonnet-20241022"
python purple_agent.py

# Use Llama via OpenRouter
export OPENROUTER_API_KEY="sk-or-..."
export PURPLE_AGENT_MODEL="meta-llama/llama-3.1-70b-instruct"
python purple_agent.py

# Use GPT-4 via OpenAI directly
export OPENAI_API_KEY="sk-proj-..."
export PURPLE_AGENT_MODEL="gpt-4o"
python purple_agent.py
```

**Option B: Command Line**
```bash
python purple_agent.py --model "anthropic/claude-3-5-sonnet-20241022"
```

**Option C: Modify Default in Code**
Edit `purple_agent.py` line 70:
```python
DEFAULT_MODEL = os.getenv("PURPLE_AGENT_MODEL", "anthropic/claude-3-5-sonnet-20241022")
```

### 2. Add Tools

To add tools (e.g., for data analysis, plotting, statistical functions):

1. **Create a tools module** (`tools.py`):
   ```python
   def analyze_timeseries(data):
       # Your analysis logic
       return {"mean": ..., "std": ..., "trend": ...}
   ```

2. **Modify `purple_agent.py`**:
   ```python
   from tools import analyze_timeseries
   
   class PurpleAgentExecutor(AgentExecutor):
       async def execute(self, context, event_queue):
           # ... existing code ...
           
           # Use tools before calling LLM
           analysis = analyze_timeseries(task_data)
           
           # Include analysis in prompt
           enhanced_prompt = f"{user_input}\n\nAnalysis: {analysis}"
   ```

3. **Update system prompt** in `prompt_engine.py` to mention available tools

### 3. Modify Prompts

Edit `prompt_engine.py`:

- **`build_system_prompt()`**: Change the system prompts for each task type
- **`extract_task_info()`**: Improve task type detection
- **`format_response()`**: Adjust JSON extraction/formatting logic

Example: Add chain-of-thought reasoning
```python
def build_system_prompt(task_type, task_info):
    base = """You are an expert time series analyst...
    
    Think step by step:
    1. Analyze the data patterns
    2. Identify trends and seasonality
    3. Consider the context
    4. Formulate your answer
    """
    # ... rest of prompt
```

### 4. Add Multi-Turn Conversation

Currently, each task is a fresh conversation. To maintain context:

1. **Modify `PurpleAgentExecutor.execute()`**:
   ```python
   # Store conversation history
   if context.context_id not in self.ctx_id_to_messages:
       self.ctx_id_to_messages[context.context_id] = []
   
   messages = self.ctx_id_to_messages[context.context_id]
   messages.append({"role": "user", "content": user_input})
   
   # After LLM call:
   messages.append({"role": "assistant", "content": response_text})
   ```

2. **Note**: The green agent currently sends `new_conversation=True`, so you may need to coordinate with the green agent for multi-turn support.

### 5. Add Response Validation

Add validation before sending response:

```python
def validate_response(response_json, task_type):
    """Validate response structure."""
    if task_type in ["T1", "T3"]:
        assert "answers" in response_json
        assert isinstance(response_json["answers"], dict)
    elif task_type in ["T2", "T4"]:
        assert "forecasts" in response_json
        assert isinstance(response_json["forecasts"], list)
    return True
```

### 6. Add Logging/Monitoring

```python
import logging
logger = logging.getLogger("purple_agent")

# Log task details
logger.info(f"Task type: {task_type}, Dataset: {dataset}")

# Log response quality
logger.info(f"Response length: {len(response_text)}, Valid JSON: {is_valid}")
```

## Configuration

### Environment Variables

#### API Keys (Required - choose one)
- `OPENROUTER_API_KEY`: OpenRouter API key (supports multiple model providers)
- `OPENAI_API_KEY`: OpenAI API key (if OpenRouter is not used)

**Note**: If both keys are set, OpenRouter takes precedence.

#### Model Configuration
- `PURPLE_AGENT_MODEL`: LLM model identifier (default: `openai/gpt-4o`)
  - For OpenRouter: use provider-prefixed format (e.g., `anthropic/claude-3-5-sonnet-20241022`)
  - For OpenAI: use bare model name (e.g., `gpt-4o`) or provider-prefixed (e.g., `openai/gpt-4o`)
  - The agent automatically normalizes model names based on the active provider

#### Generation Parameters
- `PURPLE_AGENT_TEMPERATURE`: Sampling temperature (default: `0.0`)
- `PURPLE_AGENT_MAX_TOKENS`: Max tokens in response (default: `4000`)

#### Server Configuration
- `AGENT_HOST`: Host to bind (default: `0.0.0.0`)
- `AGENT_PORT`: Port to bind (default: `9019`)
- `CARD_URL`: External URL for agent card (auto-generated if not set)

### Model Support

This agent supports two providers via the OpenAI Python SDK:

#### OpenRouter (Recommended)
Access multiple model providers through a single API:
- **OpenAI**: `openai/gpt-4o`, `openai/gpt-4-turbo`, `openai/o1-preview`
- **Anthropic**: `anthropic/claude-3-5-sonnet-20241022`, `anthropic/claude-3-opus-20240229`
- **Google**: `google/gemini-pro-1.5`, `google/gemini-flash-1.5`
- **Meta**: `meta-llama/llama-3.1-70b-instruct`, `meta-llama/llama-3.1-405b-instruct`
- **Mistral**: `mistralai/mistral-large-2411`
- And many more...

#### OpenAI Direct
Direct access to OpenAI models:
- `gpt-4o`, `gpt-4-turbo`, `gpt-3.5-turbo`
- `o1-preview`, `o1-mini`

**Model Format**:
- OpenRouter requires `provider/model-name` format
- OpenAI accepts bare model names
- The agent auto-normalizes between formats based on the active provider

## Testing Locally

### Test with Green Agent

1. **Start the green agent** (in another terminal):
   ```bash
   cd path/to/green-agent
   python ts_evaluator.py --host 0.0.0.0 --port 8041
   ```

2. **Start this purple agent**:
   ```bash
   python purple_agent.py --host 0.0.0.0 --port 9019
   ```

3. **Run a scenario** (using AgentBeats CLI):
   ```bash
   cd path/to/Melady_Agent-TS-Green
   uv run agentbeats-run scenario.toml
   ```

   Or manually send a test request:
   ```bash
   curl -X POST http://localhost:8041/a2a \
     -H "Content-Type: application/json" \
     -d '{
       "participants": {"purple_agent": "http://localhost:9019"},
       "config": {"dataset": "freshretailnet", "task_type": "T2", "max_tasks": 1, "dev_mode": true}
     }'
   ```

## Troubleshooting

### "No LLM client available"
- Install LiteLLM: `pip install litellm`
- Or install OpenAI: `pip install openai`

### "Invalid JSON response"
- Check `prompt_engine.py` → `format_response()` function
- The function tries to extract JSON from various formats
- Add more robust parsing if needed

### "Connection refused" when green agent calls
- Ensure purple agent is running: `curl http://localhost:9019/.well-known/agent.json`
- Check firewall/network settings
- Verify the URL in scenario.toml matches the purple agent's URL

### Poor performance on tasks
- Try different models (GPT-4, Claude 3.5, etc.)
- Adjust temperature (lower = more deterministic)
- Modify prompts in `prompt_engine.py`
- Consider adding tools for data analysis

## Workshop Notes

This agent is designed as a **baseline template** for workshop participants. Key design decisions:

1. **No tools**: Forces participants to think about prompt engineering and model selection
2. **Modular prompts**: Easy to experiment with different prompt strategies
3. **Clear extension points**: Well-documented places to add functionality
4. **Simple structure**: Minimal code to understand and modify

### Suggested Workshop Activities

1. **Prompt Engineering**: Modify `prompt_engine.py` to improve performance
2. **Model Comparison**: Test different models and compare results
3. **Tool Integration**: Add tools for statistical analysis, visualization, etc.
4. **Response Formatting**: Improve JSON extraction and validation
5. **Multi-Turn**: Add conversation context for complex tasks

## License

MIT

## References

- [AgentBeats Tutorial](https://docs.agentbeats.dev/tutorial/)
- [A2A Protocol](https://a2a-protocol.org/)
- [LiteLLM Documentation](https://docs.litellm.ai/)
- [GitHub Container Registry](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry)
