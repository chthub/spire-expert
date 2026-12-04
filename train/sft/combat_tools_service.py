"""独立回环 vLLM 服务入口；由本任务专用 llmctl profile 启停。"""
import os
from pathlib import Path


def main():
    key = Path('/run/glm53-api-key').read_text().strip()
    if not key:
        raise ValueError('API key 文件为空')
    os.environ.update(VLLM_API_KEY=key, HF_HUB_OFFLINE='1', VLLM_ALLOW_RUNTIME_LORA_UPDATING='1',
                      TORCHINDUCTOR_CACHE_DIR='local/inductor', USER='combat-sft')
    args = ['vllm', 'serve', '/model', '--served-model-name', 'qwen3-4b-instruct-2507',
            '--host', '127.0.0.1', '--port', '8000', '--dtype', 'bfloat16',
            '--max-model-len', '16384', '--max-num-seqs', '128', '--max-lora-rank', '64',
            '--max-loras', '2', '--max-cpu-loras', '3', '--gpu-memory-utilization', '0.85',
            '--enable-lora', '--enable-prefix-caching', '--safetensors-load-strategy', 'eager']
    os.execvp(args[0], args)


if __name__ == '__main__':
    main()
