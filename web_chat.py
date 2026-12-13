import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
from ollama import Client, ResponseError


MODEL = 'qwen2.5:1.5b'
HOST = '127.0.0.1'
PORT = 8000
PAGE = Path(__file__).parent / 'web' / 'index.html'
client = Client()


class ChatHandler(BaseHTTPRequestHandler):
  def do_GET(self) -> None:
    if self.path == '/api/models':
      try:
        models = client.list().models
      except ResponseError as error:
        self._send_json(502, {'error': error.error})
        return
      except httpx.HTTPError as error:
        self._send_json(502, {'error': f'Could not connect to Ollama: {error}'})
        return

      names = sorted({model.model or model.name for model in models if model.model or model.name})
      self._send_json(200, {'models': names})
      return

    if self.path != '/':
      self.send_error(404)
      return

    page = PAGE.read_bytes()
    self.send_response(200)
    self.send_header('Content-Type', 'text/html; charset=utf-8')
    self.send_header('Content-Length', str(len(page)))
    self.end_headers()
    self.wfile.write(page)

  def do_POST(self) -> None:
    if self.path != '/api/chat':
      self.send_error(404)
      return

    try:
      content_length = int(self.headers.get('Content-Length', '0'))
      if content_length <= 0 or content_length > 1_000_000:
        self._send_json(400, {'error': 'Request body must be between 1 byte and 1 MB.'})
        return

      payload: Any = json.loads(self.rfile.read(content_length))
      messages = payload.get('messages') if isinstance(payload, dict) else None
      model = payload.get('model') if isinstance(payload, dict) else None
      if not isinstance(model, str) or not model:
        self._send_json(400, {'error': 'Choose an installed model.'})
        return
      if not isinstance(messages, list) or not messages or any(
        not isinstance(message, dict)
        or message.get('role') not in ('user', 'assistant')
        or not isinstance(message.get('content'), str)
        for message in messages
      ):
        self._send_json(400, {'error': 'Send a non-empty list of user and assistant messages.'})
        return
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
      self._send_json(400, {'error': 'Request body must be valid JSON.'})
      return

    try:
      response = client.chat(model=model, messages=messages)
    except ResponseError as error:
      self._send_json(502, {'error': error.error})
      return
    except httpx.HTTPError as error:
      self._send_json(502, {'error': f'Could not connect to Ollama: {error}'})
      return

    self._send_json(200, {'content': response.message.content})

  def _send_json(self, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode('utf-8')
    self.send_response(status)
    self.send_header('Content-Type', 'application/json; charset=utf-8')
    self.send_header('Content-Length', str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def log_message(self, format: str, *args: Any) -> None:
    print(f'{self.address_string()} - {format % args}')


def main() -> None:
  server = ThreadingHTTPServer((HOST, PORT), ChatHandler)
  print(f'Web chat ready at http://{HOST}:{PORT} (model: {MODEL})')
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    print('\nStopping web chat.')
  finally:
    server.server_close()


if __name__ == '__main__':
  main()
