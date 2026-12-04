"""一张卡一个回环推理副本；通过 llmctl 管理生命周期。"""
import os
from pathlib import Path


def main():
    key = Path('/run/glm53-api-key').read_text().strip()
    if not key:
        raise ValueError('API key 文件为空')
    os.environ.update(VLLM_API_KEY=key, HF_HUB_OFFLINE='1', VLLM_ALLOW_RUNTIME_LORA_UPDATING='1',
                      TORCHINDUCTOR_CACHE_DIR='local/inductor', XDG_CACHE_HOME='local/.cache', HOME='/tmp', USER='rl-speed',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    args = ['vllm', 'serve', '/model', '--served-model-name', 'qwen3-4b-instruct-2507',
            '--host', '127.0.0.1', '--port', '8000', '--dtype', 'bfloat16',
            '--max-model-len', '16384', '--max-num-seqs', os.getenv('RL_MAX_NUM_SEQS', '128'),
            '--max-lora-rank', '64', '--max-loras', '2', '--max-cpu-loras', '3', '--gpu-memory-utilization', '0.85',
            '--enable-lora', '--max-num-batched-tokens', os.getenv('RL_BATCH_TOKENS', '8192'),
            '--safetensors-load-strategy', 'eager']
    args.append('--enable-prefix-caching' if os.getenv('RL_PREFIX_CACHE', '1') == '1' else '--no-enable-prefix-caching')
    os.execvp(args[0], args)


if __name__ == '__main__':
    main()
