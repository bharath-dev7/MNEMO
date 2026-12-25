"""Local-only memory management page. Run with: python -m mnemo.memory_page"""
import argparse
import html
import secrets
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from mnemo.manager import MemoryManager


def make_handler(manager, token):
    """Build a request handler for one local server and its form token."""
    class Handler(BaseHTTPRequestHandler):
        def valid_host(self):
            # Only accept the exact local address printed when the server starts.
            return self.headers.get('Host', '') == f'127.0.0.1:{self.server.server_port}'

        def do_GET(self):
            if not self.valid_host():
                self.send_error(403)
                return
            if urlparse(self.path).path != "/":
                self.send_error(404)
                return
            rows = []
            for item in manager.list_memories():
                # Memories are user-controlled text; escape them before rendering HTML.
                mid = html.escape(item.id, quote=True)
                content = html.escape(item.content)
                status = html.escape(str(item.status))
                rows.append(f'''<article><form method="post"><input type="hidden" name="token" value="{token}">
                  <input type="hidden" name="id" value="{mid}"><label>Memory<textarea name="content" required>{content}</textarea></label>
                  <small>Status: {status} - ID: {mid}</small><div><button name="action" value="edit">Save changes</button>
                  <button name="action" value="delete" class="delete" onclick="return confirm('Delete this memory permanently?')">Delete</button></div></form></article>''')
            cards = ''.join(rows) or '<p>No memories yet. Add one below.</p>'
            page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>MNEMO memories</title><style>body{{font:16px system-ui;background:#f4f7fc;color:#17233a;margin:0}}main{{max-width:760px;margin:auto;padding:24px}}h1{{margin-bottom:4px}}p,small{{color:#52627a}}article,section{{background:white;padding:20px;border:1px solid #dce4f0;border-radius:12px;margin:16px 0}}textarea{{display:block;width:100%;box-sizing:border-box;min-height:75px;margin:8px 0;padding:10px;border:1px solid #a8b7cc;border-radius:6px;font:inherit}}button{{background:#2457bd;color:white;border:0;border-radius:6px;padding:10px 14px;margin:10px 8px 0 0;cursor:pointer}}button.delete{{background:#a32828}}</style>
<main><h1>MNEMO memories</h1><p>Stored locally in SQLite. This page manages memories; it is not an AI chat.</p>
<section><h2>Add a memory</h2><form method="post"><input type="hidden" name="token" value="{token}"><label>What should MNEMO remember?<textarea name="content" required></textarea></label><button name="action" value="add">Add memory</button></form></section>
<h2>Saved memories</h2>{cards}<p>Edits correct the existing record; they do not create a history entry. Deletion is permanent.</p></main></html>'''
            body = page.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Security-Policy', "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if not self.valid_host():
                self.send_error(403)
                return
            if self.path != '/':
                self.send_error(404)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 16384:
                    raise ValueError('Invalid request size')
                form = parse_qs(self.rfile.read(size).decode('utf-8'))
                if not secrets.compare_digest(form.get('token', [''])[0], token):
                    self.send_error(403)
                    return
                action = form.get('action', [''])[0]
                mid = form.get('id', [''])[0]
                content = form.get('content', [''])[0].strip()
                if action == 'add' and content:
                    manager.ingest(content, source='manual')
                elif action == 'edit':
                    manager.edit_memory(mid, content)
                elif action == 'delete':
                    manager.delete_memory(mid)
                else:
                    raise ValueError('Invalid action or empty memory')
            except (ValueError, UnicodeError, KeyError) as exc:
                self.send_error(400, str(exc))
                return
            self.send_response(303)
            self.send_header('Location', '/')
            self.end_headers()

    return Handler


def main():
    parser = argparse.ArgumentParser(description='Manage MNEMO memories on this computer')
    parser.add_argument('--db', default='mnemo.db', help='SQLite database path')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    # Explicitly added memories should not be discarded by the automatic gate.
    manager = MemoryManager(db_path=args.db, vector_backend='numpy', enable_gate=False)
    server = HTTPServer(('127.0.0.1', args.port), make_handler(manager, secrets.token_urlsafe(32)))
    print(f'Open http://127.0.0.1:{server.server_port}/ (Ctrl+C to stop)')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
