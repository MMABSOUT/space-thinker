# 🌌 AlphaSpace: Spatial Intelligence with Tokens 

**Teaching language models to think in 3D**

![A robot precisely placing a red cube on a target platform](ezgif-725a7d9cda83ca.gif)

## What is this?

AlphaSpace lets language models understand and manipulate objects in 3D space without needing eyes. 

Traditional robots need computer vision to see objects. We've created a different approach: structured tokens that encode spatial information, allowing language models to reason about position, orientation, and physical relationships between objects.

#### 🤔 How it Works: A Token-Based Approach

AlphaSpace uses a hierarchical position-based token system:
1. **Global position tokens**: Represent a 25x25 grid (`<|row-col|>`, e.g., `<|5-10|>`)
2. **Local position tokens**: Provide 4x4 fine-grained positioning within each cell (`<|local-row-col|>`, e.g., `<|local-2-3|>`)
3. **Object attribute tokens**: Encode object properties (`<|color|><|object|>`, e.g., `<|red|><|cube|>`)
4. **State tokens**: Special indicators like `<|empty|>`, `<|origin|>`, and `<|target|>`

Our specialized training teaches models to manipulate these tokens to solve spatial problems.

#### 🔥 Why it matters

- **No cameras needed**: Pure language-based spatial reasoning
- **Precise manipulation**: Robots can position objects at exact coordinates
- **Natural instructions**: Tell robots what to do in plain language
- **Generalizes well**: Works with novel objects and spatial arrangements

## Get the code

- 📄 [Read the paper](https://arxiv.org/abs/2503.18769)
- 🤗 [Download the model](https://huggingface.co/homebrewltd/AlphaSpace-1.5B)
- 🧪 [Try the demo](https://alphaspace.demo.com)

## Try it yourself

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import SYSTEM_PROMPT, tokenize_desk

# Load the model
model_path = "homebrewltd/AlphaSpace-1.5B"
device = "cuda" if torch.cuda.is_available() else "cpu"

model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Define your workspace
objects = [
    {"red-cube": [51, 43, 17]},
    {"black-cube": [44, 58, 17]},
    {"purple-cube": [74, 59, 17]},
    {"green-cube": [65, 82, 17]},
]

# Give a natural language instruction
instruction = "Throw the red cube on top of the blue cylinder"
desk, object_height = tokenize_desk(objects)
final_instruction = SYSTEM_PROMPT.format(
    object_height=object_height,
    instruction=instruction,
    TABLE_MAP=desk,
)
chat = [{"role": "user", "content": final_instruction.strip()}]
tokenized_chat = tokenizer.apply_chat_template(
    chat,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
)
generated_ids = model.generate(
    tokenized_chat.to(device),
    max_new_tokens=2048,
    do_sample=False,
)
# Get the solution
result = tokenizer.decode(generated_ids[0][tokenized_chat.shape[1]:], skip_special_tokens=True)
print(result)
```

## Deploy the API Service

### Static site on Vercel
The repository root contains a static landing page (`index.html`) that Vercel can deploy without a
build step. Import this repository in Vercel, keep the project root as the repository root, and
leave the framework preset, build command, and output directory unset. Pushes to the connected
branch will trigger deployments.

This only deploys the informational site. The vLLM inference API requires a CUDA-compatible GPU
host and is not included in the Vercel static deployment; deploy it separately using the options
below.

### Prerequisites
- Linux host with an **NVIDIA GPU** (CUDA 12.4-compatible driver)
- **Docker** + **NVIDIA Container Toolkit** (for containerized deployment), or **Python 3.10–3.12** with CUDA

### Option 1: Docker Compose (Recommended)
```bash
cp .env.example .env  # Optional: customize model, port, or HF_TOKEN
docker compose up -d --build
docker compose logs -f
```

### Option 2: Docker Build & Run Script
```bash
./service/build_run.sh
```
The script builds from the repository root (so shared `utils.py` is included), mounts `~/.cache/huggingface` to avoid re-downloading the model, and replaces any existing container with the same name. Override settings via env vars (`PORT`, `MODEL_PATH`, `GPU_MEMORY_UTILIZATION`, `MAX_MODEL_LEN`, `MAX_CONCURRENT_REQUESTS`, `USE_CHAT_TEMPLATE`, `HF_TOKEN`).

### Option 3: Direct Python Execution
```bash
pip install -r service/requirements.txt
python3 service/api.py --host 0.0.0.0 --port 8000 --model homebrewltd/AlphaSpace-1.5B
```

### Configuration Reference
| Env Variable | CLI Flag (`service/api.py`) | Default |
| :--- | :--- | :--- |
| `HOST` | `--host` | `0.0.0.0` |
| `PORT` | `--port` | `8000` |
| `MODEL_PATH` | `--model` | `homebrewltd/AlphaSpace-1.5B` |
| `GPU_MEMORY_UTILIZATION` | `--gpu-memory-utilization` | `0.7` |
| `MAX_MODEL_LEN` | `--max-model-len` | `4096` |
| `MAX_CONCURRENT_REQUESTS` | `--max-concurrent-requests` | `10` |
| `USE_CHAT_TEMPLATE` | `--use-chat-template` | `false` |
| `HF_TOKEN` | — | *(empty)* |
| `HF_CACHE_DIR` | — | `~/.cache/huggingface` |

### Verify the Service
```bash
# Readiness health check (returns 503 while initializing, 200 when healthy)
curl http://localhost:8000/health

# Run the example client
python3 service/client.py --url http://localhost:8000
```

Or call `/robot/task` directly:
```bash
curl -X POST http://localhost:8000/robot/task \
  -H "Content-Type: application/json" \
  -d '{
    "instruction": "Stack the black cube on top of the red cube",
    "objects": [
      {"red-cube": [51, 43, 17]},
      {"black-cube": [44, 58, 17]},
      {"purple-cube": [74, 59, 17]},
      {"green-cube": [65, 82, 17]}
    ]
  }'
```

## Synthetic Data Generation

Generate a local JSON dataset (pass `--push-to-hub --repo-id <org/name>` only if uploading to Hugging Face Hub):

```bash
python3 synthetic_data_pick_place.py \
  --placing 100 \
  --stacking 100 \
  --moving 50 \
  --unique-placing 50 \
  --unique-stacking 50 \
  --seed 42 \
  --output synthetic_robotic_data.json
```

## Development & Testing

```bash
pip install fastapi pydantic requests uvicorn httpx pytest ruff
ruff check .
pytest
```

## Looking ahead

We're working on:
- Dynamic scene understanding
- Multi-step manipulation planning
- Physics-aware spatial reasoning

## Join us

We're looking for collaborators and plan to expand the model's capabilities to include additional spatial tasks in the future! Check out the [issues](https://github.com/menloresearch/space-thinker) to get started.

## References

```bibtex
@misc{dao2025alphaspaceenablingroboticactions,
      title={AlphaSpace: Enabling Robotic Actions through Semantic Tokenization and Symbolic Reasoning}, 
      author={Alan Dao and Dinh Bach Vu and Bui Quang Huy},
      year={2025},
      eprint={2503.18769},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2503.18769}, 
}
```

## Acknowledgement

- [llama-factory](https://github.com/hiyouga/LLaMA-Factory)
- [Deepseek](https://github.com/deepseek-ai/DeepSeek-R1)

---

*AlphaSpace was created by [Menlo Research](https://www.menlo.ai/). If you use it in your research, please cite our [paper](https://arxiv.org/abs/2503.18769).*