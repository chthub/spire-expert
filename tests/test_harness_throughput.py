"""固定窗口、服务计数器与完成回合的统计口径。"""
import json

import pytest

from harness.throughput import parse_metrics
from harness.throughput_report import quant, stats


def test_metrics_sum_across_models():
    raw = '''# HTTP 计数
vllm:prefix_cache_hits_total{model_name="base"} 32
vllm:prefix_cache_hits_total{model_name="adapter"} 64
vllm:request_queue_time_seconds_bucket{le="0.01"} 42
vllm:request_queue_time_seconds_sum 1.25
vllm:request_queue_time_seconds_count 5
process_open_fds 16
'''
    assert parse_metrics(raw) == {'prefix_cache_hits_total': 96,
                                  'request_queue_time_seconds_sum': 1.25,
                                  'request_queue_time_seconds_count': 5}


def test_report_window(tmp_path):
    meta = {'seconds': 4, 'gpu': [[[3, 10, 120]], [[3, 30, 128]]],
            'start': {'a': {'request_queue_time_seconds_sum': 1, 'request_queue_time_seconds_count': 2,
                            'prefix_cache_hits_total': 64}},
            'end': {'a': {'request_queue_time_seconds_sum': 2, 'request_queue_time_seconds_count': 6,
                          'prefix_cache_hits_total': 80, 'prefix_cache_queries_total': 32}}}
    (tmp_path/'meta.json').write_text(json.dumps(meta))
    events = [{'type': 'request', 'stop': '新回合开始', 'error': None, 'prompt': 16, 'output': 12,
               'ns': {'model_io': 200_000_000, 'simulator': 2_000, 'render': 10_000, 'glue': 200}},
              {'type': 'request', 'stop': '模型请求失败', 'error': 'APITimeoutError'},
              {'type': 'battle', 'stop': '回合调用上限', 'terminal': False, 'full': True, 'wall': 5}]
    (tmp_path/'events.jsonl').write_text('\n'.join(json.dumps(x) for x in events))
    r = stats(tmp_path)
    assert (r['rounds'], r['battle'], r['terminal'], r['req'], r['api_error']) == (1, 1, 0, 1, 1)
    assert r['queue'] == pytest.approx(.25)
    assert (r['gpu_mean'], r['gpu_peak'], r['hits'], r['tps_in'], r['tps_out']) == (20, 128, 16, 4, 3)
    assert quant([.01, .02, .03, .04, 1.2], .95) == 1.2
