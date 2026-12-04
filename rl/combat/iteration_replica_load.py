"""向独占本地副本加载 LoRA，密钥只在进程内读取。"""
import sys
from pathlib import Path

from openai import OpenAI, OpenAIError


def main():
    port, key, name, path = sys.argv[1:]
    try:
        with OpenAI(base_url=f'http://127.0.0.1:{int(port)}/v1', api_key=Path(key).read_text().strip(),
                    timeout=300, max_retries=0) as client:
            client.post('load_lora_adapter', cast_to=object, body={'lora_name': name, 'lora_path': path})
    except OpenAIError as exc:
        raise SystemExit(f'端口 {port} 加载 LoRA 失败：{type(exc).__name__}') from None
    print(f'端口 {port} 已加载 {name}', flush=True)


if __name__ == '__main__':
    main()
