import unittest

from fastapi.testclient import TestClient

from main import app
from rag_core import RagSession


class FakeOllamaClient:
    def embed(self, model, input):
        return {"embeddings": [[1.0, 0.0] for _ in input]}

    def chat(self, model, messages, options=None):
        return {"message": {"content": "The notes contain useful information. [1]"}}


class AppFlowTests(unittest.TestCase):
    def test_upload_query_remove_and_reset_flow(self):
        with TestClient(app) as client:
            app.state.rag = RagSession(ollama_client=FakeOllamaClient())
            upload = client.post(
                "/api/upload",
                files=[("files", ("notes.txt", b"Useful session-only notes.", "text/plain"))],
            )
            self.assertEqual(upload.status_code, 200)
            file_info = upload.json()["results"][0]
            self.assertEqual(file_info["status"], "ok")
            file_id = file_info["id"]

            answer = client.post("/api/chat", json={"question": "What do the notes say?"})
            self.assertEqual(answer.status_code, 200)
            self.assertEqual(answer.json()["sources"][0]["name"], "notes.txt")

            removed = client.delete(f"/api/files/{file_id}")
            self.assertEqual(removed.status_code, 200)
            self.assertEqual(client.get("/api/status").json()["chunk_count"], 0)

            app.state.rag.add_file("again.txt", b"Another temporary note.")
            self.assertEqual(client.post("/api/reset").status_code, 200)
            self.assertEqual(client.get("/api/status").json()["file_count"], 0)


if __name__ == "__main__":
    unittest.main()
