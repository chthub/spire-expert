"""核对本地浏览页HTTP加载；可选用无GPU、断网的Chrome执行页面渲染。"""
import argparse
import functools
import hashlib
import http.server
import json
import os
import subprocess
import threading
import urllib.request
from pathlib import Path


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def check(path: Path, browser: str | None = None) -> dict:
    path = path.resolve()
    server = http.server.ThreadingHTTPServer(('127.0.0.1',0), functools.partial(QuietHandler, directory=str(path.parent)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{server.server_port}/{path.name}') as response:
            body = response.read()
            assert response.status == 200 and '局外对局浏览'.encode() in body
    finally:
        server.shutdown()
        server.server_close()
    result = dict(http_status=200, bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
    if browser:
        folder = path.parent
        tmp = folder/'browser-tmp'
        tmp.mkdir(exist_ok=True)
        command = ['bwrap','--ro-bind','/','/','--unshare-net','--dev','/dev','--proc','/proc','--bind',str(folder),str(folder),browser,'--headless','--disable-gpu','--single-process','--no-zygote','--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--disable-component-update','--disable-sync','--disable-breakpad','--disable-crash-reporter','--no-first-run','--no-default-browser-check','--user-data-dir='+str(folder/'browser-profile'),'--dump-dom',path.as_uri()]
        with (folder/'browser.stderr').open('wb') as error:
            completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=error, env={**os.environ,'TMPDIR':str(tmp),'XDG_CACHE_HOME':str(folder/'browser-cache'),'XDG_CONFIG_HOME':str(folder/'browser-config')}, timeout=120)
        assert completed.returncode == 0, ('browser-exit', completed.returncode)
        (folder/'rendered.html').write_bytes(completed.stdout)
        assert b'<details>' in completed.stdout and b'<pre id="meta">{' in completed.stdout, '浏览器未执行房间渲染脚本'
        result.update(browser_exit=completed.returncode, rendered_rooms=completed.stdout.count(b'<details>'), gpu_disabled=True, network_isolated=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('page', type=Path)
    p.add_argument('--browser', help='使用者自备Chrome/headless-shell可执行文件；另需bubblewrap')
    a = p.parse_args()
    print(json.dumps(check(a.page, a.browser)))
