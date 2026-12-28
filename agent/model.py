"""Client for the local vLLM server (smoke_test/mac_serve.sh)."""

import httpx2

from evaluator.contract import answer_schema, note_reading, prompt


class ModelError(Exception):
    """The model server gave no usable reply. `kind` is timeout, unreachable or rejected."""

    def __init__(self, kind, detail=""):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind


class ModelClient:
    def __init__(self, server="http://127.0.0.1:8000", model="fraud-agent", timeout_s=120,
                 max_tokens=512, transport=None, record_facts=True):
        self._model, self._max_tokens = model, max_tokens
        # trust_env is off so that a proxy setting cannot send case data off this machine.
        self._http = httpx2.AsyncClient(base_url=server, timeout=timeout_s, transport=transport, trust_env=False)
        self.system_prompt, self._tools = prompt(record_facts)
        self._schema = answer_schema()
        self._reading_prompt, self._reading_schema = note_reading()

    async def complete(self, messages: list[dict], final: bool) -> dict:
        """The assistant message. `final` forbids tools and forces the recommendation format."""
        body = {"model": self._model, "messages": messages, "tools": self._tools, "temperature": 0,
                "max_tokens": self._max_tokens, "tool_choice": "none" if final else "auto",
                # The prompt says one tool at a time. If the model asks for more, vLLM keeps the first.
                "parallel_tool_calls": False}
        if final:
            body["response_format"] = self._format("recommendation", self._schema)
        return await self._chat(body)

    async def read_note(self, text: str) -> str | None:
        """What one note says, asked in a new conversation that holds nothing about the case."""
        body = {"model": self._model, "temperature": 0, "max_tokens": self._max_tokens,
                "messages": [{"role": "system", "content": self._reading_prompt}, {"role": "user", "content": text}],
                "response_format": self._format("note_reading", self._reading_schema)}
        return (await self._chat(body)).get("content")

    @staticmethod
    def _format(name, schema):
        return {"type": "json_schema", "json_schema": {"name": name, "schema": schema}}

    async def _chat(self, body):
        try:
            return (await self._post("/v1/chat/completions", body))["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise ModelError("rejected", "reply is not a chat completion") from e

    async def _post(self, path, body):
        """Post, with one retry if the server drops the connection or returns a 5xx."""
        for last in (False, True):
            try:
                reply = await self._http.post(path, json=body)
            except httpx2.TimeoutException as e:
                raise ModelError("timeout", type(e).__name__) from e
            except httpx2.TransportError as e:
                if last:
                    raise ModelError("unreachable", type(e).__name__) from e
                continue
            if reply.status_code >= 500 and not last:
                continue
            if reply.is_error:
                raise ModelError("rejected", f"HTTP {reply.status_code} {reply.text[:300]}")
            return reply.json()

    async def served_model(self) -> str:
        """The path of the model that the server loaded."""
        try:
            reply = await self._http.get("/v1/models", timeout=5)
            reply.raise_for_status()
            entry = next(m for m in reply.json()["data"] if m["id"] == self._model)
        except (httpx2.HTTPError, ValueError, KeyError, StopIteration) as e:
            raise ModelError("unreachable", type(e).__name__) from e
        return entry.get("root") or entry["id"]

    async def close(self):
        await self._http.aclose()
