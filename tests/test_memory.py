import tempfile
import unittest
from pathlib import Path

import httpx
from starlette.testclient import TestClient
from test_agent_core import CATALOG, reply

from daphnis import History, Operations
from daphnis.app import Application
from daphnis.web.bridge import Bridge
from daphnis.web.redaction import Redactor as WebRedactor
from daphnis.web.server import create_app


class MemoryWebTests(unittest.TestCase):
    def test_web_memory_commands_and_shared_state(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        ws_a = root / "ws_a"
        ws_b = root / "ws_b"
        ws_a.mkdir()
        ws_b.mkdir()
        assets = root / "assets"
        assets.mkdir()
        (assets / "index.html").write_text("<!doctype html>")
        token = "web-token-123"
        secret = "sk-websecret999999"

        async def open_bridge():
            app = Application(
                workspace=ws_a,
                provider="deepseek",
                model_id="model-a",
                catalog=CATALOG,
                history=History(root / "sessions"),
                interactive=True,
                connections={
                    "deepseek": {
                        "base_url": "https://model.test",
                        "api_key": secret,
                        "transport": httpx.MockTransport(lambda req: httpx.Response(200, json=reply("ok"))),
                    },
                },
            )
            return Bridge(Operations(app), WebRedactor([secret]))

        web_app = create_app(open_bridge, token=token, port=8765, assets=assets)
        headers = {
            "Host": "127.0.0.1:8765",
            "Origin": "http://127.0.0.1:8765",
            "Authorization": f"Bearer {token}",
        }
        ws_headers = {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"}

        def cmd(client: TestClient, action: str, session_id: str, **fields):
            res = client.post("/api/command", headers=headers, json={"action": action, "session_id": session_id, **fields})
            self.assertEqual(res.status_code, 200, res.text)
            return res.json()

        client = self.enterContext(TestClient(web_app, base_url="http://127.0.0.1:8765"))
        with client.websocket_connect("/api/events", headers=ws_headers) as sock_a:
            sock_a.send_text(token)
            initial = sock_a.receive_json()
            session_a = initial["session_id"]
            self.assertEqual(initial["state"]["memories"], [])

            cmd(client, "project_create", session_a, name="Project B", workspace=str(ws_b))
            frame = sock_a.receive_json()
            project_b = (frame.get("state") or frame["shared"])["projects"][0]["id"]
            session_b = cmd(client, "project_open", session_a, project_id=project_b)["session_id"]

            with client.websocket_connect(f"/api/events?session_id={session_b}", headers=ws_headers) as sock_b:
                sock_b.send_text(token)
                self.assertEqual(sock_b.receive_json()["state"]["memories"], [])

                # Global memory appears in both workspaces; secret is redacted.
                cmd(
                    client, "memory_save", session_a,
                    id=None, scope="global", title="全局风格", content=f"简洁中文 {secret}", tags=["style"],
                )
                update_b = sock_b.receive_json()
                shared_b = update_b.get("state") or update_b["shared"]
                self.assertEqual(len(shared_b["memories"]), 1)
                self.assertNotIn(secret, shared_b["memories"][0]["content"])

            # Project memory in ws_a is isolated from ws_b, can be edited and deleted.
            cmd(
                client, "memory_save", session_a,
                id=None, scope="project", title="构建步骤", content="先跑 npm run build", tags=["web"],
            )
            with client.websocket_connect(f"/api/events?session_id={session_a}", headers=ws_headers) as check_a:
                check_a.send_text(token)
                mems_a = check_a.receive_json()["state"]["memories"]
            self.assertEqual({item["scope"] for item in mems_a}, {"project", "global"})
            proj_entry = next(item for item in mems_a if item["scope"] == "project")

            with client.websocket_connect(f"/api/events?session_id={session_b}", headers=ws_headers) as check_b2:
                check_b2.send_text(token)
                self.assertEqual([item["scope"] for item in check_b2.receive_json()["state"]["memories"]], ["global"])

            # Update in place & delete.
            cmd(
                client, "memory_save", session_a,
                id=proj_entry["id"], scope="project", title="构建步骤", content="已更新构建说明", tags=["web", "ci"],
            )
            with client.websocket_connect(f"/api/events?session_id={session_a}", headers=ws_headers) as edited:
                edited.send_text(token)
                items = edited.receive_json()["state"]["memories"]
                updated = next(item for item in items if item["id"] == proj_entry["id"])
                self.assertEqual(updated["content"], "已更新构建说明")
            cmd(client, "memory_remove", session_a, id=proj_entry["id"], scope="project")
            with client.websocket_connect(f"/api/events?session_id={session_a}", headers=ws_headers) as check_a2:
                check_a2.send_text(token)
                self.assertEqual([item["scope"] for item in check_a2.receive_json()["state"]["memories"]], ["global"])
