import asyncio
import inspect
import logging
import os
import re
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

# Ensure repository root is importable when running directly from service/
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from utils import SYSTEM_PROMPT, tokenize_desk  # noqa: E402

# Defaults shared across CLI, lifespan, and Docker configuration
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000
DEFAULT_MODEL = "homebrewltd/AlphaSpace-1.5B"
DEFAULT_GPU_MEMORY_UTILIZATION = 0.7
DEFAULT_MAX_MODEL_LEN = 4096
DEFAULT_MAX_CONCURRENT_REQUESTS = 10

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("robot-reasoning-api")

# Global runtime state
engine: Any = None
request_semaphore: asyncio.Semaphore | None = None
_runtime_config: Dict[str, Any] = {}


def _get_env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _get_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float, got {raw!r}") from exc


def _resolve_config() -> Dict[str, Any]:
    """Merge runtime overrides with environment variables and defaults."""
    return {
        "model_path": _runtime_config.get("model_path") or os.getenv("MODEL_PATH", DEFAULT_MODEL),
        "gpu_memory_utilization": _runtime_config.get(
            "gpu_memory_utilization",
            _get_env_float("GPU_MEMORY_UTILIZATION", DEFAULT_GPU_MEMORY_UTILIZATION),
        ),
        "max_model_len": _runtime_config.get(
            "max_model_len",
            _get_env_int("MAX_MODEL_LEN", DEFAULT_MAX_MODEL_LEN),
        ),
        "max_concurrent_requests": _runtime_config.get(
            "max_concurrent_requests",
            _get_env_int("MAX_CONCURRENT_REQUESTS", DEFAULT_MAX_CONCURRENT_REQUESTS),
        ),
        "use_chat_template": _runtime_config.get(
            "use_chat_template",
            _get_env_bool("USE_CHAT_TEMPLATE", False),
        ),
    }


async def _shutdown_engine() -> None:
    """Gracefully shut down the vLLM engine across vLLM versions."""
    global engine
    if engine is None:
        return

    logger.info("Shutting down LLM engine")
    for method_name in ("unload_model", "shutdown"):
        method = getattr(engine, method_name, None)
        if callable(method):
            try:
                result = method()
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                logger.warning("Error during engine.%s(): %s", method_name, exc)
            break
    engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and clean up the vLLM engine inside uvicorn's event loop."""
    if engine is None and not _get_env_bool("SKIP_ENGINE_INIT", False):
        cfg = _resolve_config()
        await initialize(
            model_path=cfg["model_path"],
            max_concurrent_requests=cfg["max_concurrent_requests"],
            gpu_memory_utilization=cfg["gpu_memory_utilization"],
            max_model_len=cfg["max_model_len"],
        )
    yield
    await _shutdown_engine()


app = FastAPI(title="Robot Reasoning API", lifespan=lifespan)


class RobotTaskRequest(BaseModel):
    instruction: str
    objects: List[Dict[str, List[int]]]

    @field_validator("instruction")
    @classmethod
    def validate_instruction(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("instruction must not be empty")
        return stripped

    @field_validator("objects")
    @classmethod
    def validate_objects(cls, value: List[Dict[str, List[int]]]) -> List[Dict[str, List[int]]]:
        if not value:
            raise ValueError("objects must contain at least one object")
        for entry in value:
            if not entry:
                raise ValueError("object entry must not be empty")
            for obj_name, coords in entry.items():
                if "-" not in obj_name:
                    raise ValueError(
                        f"object name must use 'color-object' format, got {obj_name!r}"
                    )
                if len(coords) != 3:
                    raise ValueError(
                        f"coordinates for {obj_name!r} must have 3 integers [x, y, z], got {coords}"
                    )
        return value


class RobotTaskResponse(BaseModel):
    actions: List[List[int]]  # List of [x, y, z, roll, pitch, yaw, gripper]
    raw_output: str


def parse_and_convert(output_text: str) -> List[List[int]]:
    """
    Parse the model output and convert to 100x100 space, returning a list of action arrays.

    Args:
        output_text: The full output text from the model.

    Returns:
        List of action arrays in 100x100 space format [x, y, z, roll, pitch, yaw, gripper].
    """
    step_pattern = (
        r'Step\s+\d+:\s*\[\s*"<\|(\d+)-(\d+)\|>"\s*,\s*'
        r'"<\|local-(\d+)-(\d+)\|>"\s*,\s*'
        r"(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]"
    )
    matches = re.findall(step_pattern, output_text)

    action_sequences = []
    for match in matches:
        row, col, local_row, local_col, z, roll, pitch, yaw, gripper = map(int, match)

        # Convert from 25x25 + 4x4 local grid to 100x100 space
        x_100 = row * 4 + local_row
        y_100 = col * 4 + local_col

        action_sequences.append([x_100, y_100, z, roll, pitch, yaw, gripper])

    return action_sequences


async def _format_prompt(raw_prompt: str, use_chat_template: bool) -> str:
    """Optionally wrap the prompt using the model's chat template."""
    if not use_chat_template or engine is None:
        return raw_prompt

    get_tokenizer = getattr(engine, "get_tokenizer", None)
    if not callable(get_tokenizer):
        logger.warning("Engine does not expose get_tokenizer(); sending raw prompt")
        return raw_prompt

    tokenizer = get_tokenizer()
    if inspect.isawaitable(tokenizer):
        tokenizer = await tokenizer

    chat = [{"role": "user", "content": raw_prompt.strip()}]
    return tokenizer.apply_chat_template(
        chat,
        tokenize=False,
        add_generation_prompt=True,
    )


@app.get("/health")
async def health():
    """Readiness and liveness health check."""
    if engine is None:
        return JSONResponse(status_code=503, content={"status": "initializing"})
    return {"status": "healthy"}


async def process_robot_task(request: RobotTaskRequest) -> Dict[str, Any]:
    """Process the robot task with concurrency limiting."""
    global request_semaphore

    if request_semaphore is None:
        max_conc = _resolve_config()["max_concurrent_requests"]
        request_semaphore = asyncio.Semaphore(max_conc)

    try:
        from vllm.sampling_params import SamplingParams
    except ImportError as exc:
        logger.error("vllm is required for inference: %s", exc)
        raise RuntimeError("vllm package is not installed") from exc

    async with request_semaphore:
        logger.info("Processing task '%s' with %d object(s)", request.instruction, len(request.objects))
        desk, object_height = tokenize_desk(request.objects)
        raw_prompt = SYSTEM_PROMPT.format(
            object_height=object_height,
            instruction=request.instruction,
            TABLE_MAP=desk,
        )
        prompt = await _format_prompt(
            raw_prompt,
            use_chat_template=_resolve_config()["use_chat_template"],
        )

        sampling_params = SamplingParams(
            temperature=0.6,
            max_tokens=4096,
        )

        request_id = uuid.uuid4().hex
        results_generator = engine.generate(prompt, sampling_params, request_id)

        final_output = None
        async for request_output in results_generator:
            final_output = request_output

        if final_output is None or not getattr(final_output, "outputs", None):
            raise RuntimeError("Failed to generate output")

        output_text = final_output.outputs[0].text
        discrete_actions = parse_and_convert(output_text)

        return {
            "actions": discrete_actions,
            "raw_output": output_text,
        }


@app.post("/robot/task", response_model=RobotTaskResponse)
async def robot_task(request: RobotTaskRequest):
    """Process robot task and return the action sequences."""
    if engine is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Server is still initializing"},
        )

    try:
        result = await process_robot_task(request)
        return RobotTaskResponse(
            actions=result["actions"],
            raw_output=result["raw_output"],
        )
    except ValueError as exc:
        logger.warning("Invalid robot task request: %s", exc)
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception as exc:
        logger.exception("Unhandled exception in robot_task: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"error": f"Internal Server Error: {exc}"},
        )


async def initialize(
    model_path: str = DEFAULT_MODEL,
    max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS,
    **kwargs: Any,
) -> FastAPI:
    """Initialize the vLLM engine with the given model path."""
    global engine, request_semaphore

    try:
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.engine.async_llm_engine import AsyncLLMEngine

        logger.info("Initializing LLM engine with model %s", model_path)
        request_semaphore = asyncio.Semaphore(max_concurrent_requests)

        engine_args = AsyncEngineArgs(
            model=model_path,
            dtype="bfloat16",
            **kwargs,
        )

        engine = AsyncLLMEngine.from_engine_args(engine_args)
        logger.info("LLM engine initialization complete")
        return app
    except Exception as exc:
        logger.error("Failed to initialize engine: %s", exc)
        raise


def start_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    model_path: str = DEFAULT_MODEL,
    max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS,
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    use_chat_template: bool = False,
) -> None:
    """Configure runtime settings and start uvicorn (engine loads inside lifespan)."""
    import uvicorn

    _runtime_config.update(
        {
            "model_path": model_path,
            "max_concurrent_requests": max_concurrent_requests,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "use_chat_template": use_chat_template,
        }
    )

    logger.info("Starting server on %s:%d (model=%s)", host, port, model_path)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Robot Reasoning API Server")
    parser.add_argument("--host", type=str, default=DEFAULT_HOST, help="Host to bind the server to")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port to bind the server to")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Model path or name")
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=DEFAULT_GPU_MEMORY_UTILIZATION,
        help="GPU memory utilization",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=DEFAULT_MAX_MODEL_LEN,
        help="Maximum model length",
    )
    parser.add_argument(
        "--max-concurrent-requests",
        type=int,
        default=DEFAULT_MAX_CONCURRENT_REQUESTS,
        help="Maximum number of concurrent requests to process",
    )
    parser.add_argument(
        "--use-chat-template",
        action="store_true",
        default=_get_env_bool("USE_CHAT_TEMPLATE", False),
        help="Wrap prompts using the model tokenizer chat template",
    )

    args = parser.parse_args()

    try:
        start_server(
            host=args.host,
            port=args.port,
            model_path=args.model,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_concurrent_requests=args.max_concurrent_requests,
            use_chat_template=args.use_chat_template,
        )
    except Exception as exc:
        logger.critical("Fatal error: %s", exc)
        raise SystemExit(1) from exc
