import pathlib
import re
import subprocess
import time
import urllib.request
from urllib.parse import urlparse

import requests

local_url = globals()['local_url']
auth_headers = globals()['auth_headers']
app_token = globals()['app_token']

cloudflared = pathlib.Path('/content/cloudflared')
if not cloudflared.exists():
    urllib.request.urlretrieve(
        'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64',
        cloudflared,
    )
    cloudflared.chmod(0o755)
previous_tunnel = globals().get('tunnel_process')
if previous_tunnel is not None and previous_tunnel.poll() is None:
    previous_tunnel.terminate()
    try:
        previous_tunnel.wait(timeout=5)
    except subprocess.TimeoutExpired:
        previous_tunnel.kill()
        previous_tunnel.wait(timeout=5)

tunnel_log_path = pathlib.Path('/content/upsist-tunnel.log')
with tunnel_log_path.open('w') as tunnel_log:
    tunnel_process = subprocess.Popen(
        [str(cloudflared), 'tunnel', '--url', local_url, '--protocol', 'http2', '--no-autoupdate'],
        stdout=tunnel_log, stderr=subprocess.STDOUT,
    )
public_url = None
deadline = time.monotonic() + 45
while time.monotonic() < deadline and tunnel_process.poll() is None:
    match = re.search(r'https://[-a-z0-9]+\.trycloudflare\.com', tunnel_log_path.read_text(errors='replace'))
    if match:
        public_url = match.group(0)
        break
    time.sleep(1)
if not public_url:
    raise RuntimeError('Cloudflare 주소 생성 실패:\n' + tunnel_log_path.read_text(errors='replace')[-2000:])

public_error = None
public_health_body = None
for _ in range(30):
    if tunnel_process.poll() is not None:
        raise RuntimeError('Cloudflare 터널 종료:\n' + tunnel_log_path.read_text(errors='replace')[-2000:])
    try:
        health = requests.get(public_url + '/health', headers=auth_headers, timeout=5)
        health.raise_for_status()
        public_health_body = health.json()
        break
    except requests.RequestException as exc:
        public_error = exc
        hostname = urlparse(public_url).hostname
        try:
            dns_response = requests.get(
                'https://cloudflare-dns.com/dns-query', params={'name': hostname, 'type': 'A'},
                headers={'accept': 'application/dns-json'}, timeout=5,
            )
            dns_response.raise_for_status()
            addresses = [item['data'] for item in dns_response.json().get('Answer', []) if item.get('type') == 1]
            for address in addresses:
                # Send credentials through stdin, never expose them in a process argument.
                curl_result = subprocess.run(
                    ['curl', '--silent', '--show-error', '--fail-with-body', '--max-time', '8',
                     '--resolve', f'{hostname}:443:{address}', '--header', '@-', public_url + '/health'],
                    input='Authorization: Bearer ' + app_token + '\n', capture_output=True, text=True,
                )
                if curl_result.returncode == 0:
                    import json
                    public_health_body = json.loads(curl_result.stdout)
                    break
            if public_health_body is not None:
                break
        except (requests.RequestException, ValueError, KeyError) as dns_exc:
            public_error = dns_exc
        time.sleep(1)
else:
    raise RuntimeError(f'공개 서버 상태 확인 실패: {public_error}')
print('공개 상태:', public_health_body)
print('\nUPsist 서버 주소:', public_url)
print('앱 접근 토큰:', app_token)
print('앱 서버 설정에 입력하세요. 토큰은 공유하거나 Git에 저장하지 마세요.')
