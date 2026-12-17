"""A curator report uses the task fallback after its provider rejects the request."""
import json

import httpx
import pytest

from agent.curator import run_curator_review
from tools.skill_usage import mark_agent_created


@pytest.mark.parametrize("task_fallback", [True, False])
def test_curator_401_only_uses_a_task_fallback_for_a_pinned_provider(tmp_path, monkeypatch, task_fallback):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")
    skill = tmp_path / "skills" / "example"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: example\ndescription: Example\n---\n", encoding="utf-8")
    mark_agent_created("example")
    fallback_key = "    fallback_chain:" if task_fallback else "fallback_providers:"
    (tmp_path / "config.yaml").write_text(
        "auxiliary:\n"
        "  curator:\n"
        "    provider: custom\n"
        "    model: primary-test-model\n"
        "    api_key: fixture-api-key\n"
        "    base_url: https://primary.example/v1\n"
        f"{fallback_key}\n"
        "      - provider: custom\n"
        "        model: backup-test-model\n"
        "        api_key: fixture-api-key\n"
        "        base_url: https://backup.example/v1\n",
        encoding="utf-8",
    )

    contacted = set()

    def respond(self, request, **kwargs):
        if request.method == "GET":
            return httpx.Response(200, request=request, json={"data": []})
        contacted.add(request.url.host)
        if request.url.host == "primary.example":
            return httpx.Response(401, request=request, json={
                "error": {"message": "Invalid API key", "type": "invalid_request_error"},
            })
        assert request.url.host == "backup.example"
        assert json.loads(request.content)["model"] == "backup-test-model"
        chunk = {
            "id": "chatcmpl-fixture", "created": 1, "object": "chat.completion.chunk",
            "model": "backup-test-model",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "delta": {"role": "assistant", "content": "No changes from the backup."}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 8, "total_tokens": 58},
        }
        return httpx.Response(200, request=request, headers={"Content-Type": "text/event-stream"},
                              text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

    monkeypatch.setattr(httpx.Client, "send", respond)
    notices = []
    run_curator_review(synchronous=True, dry_run=True, consolidate=True, on_summary=notices.append)
    if task_fallback:
        assert notices == ["curator: dry-run auto: no changes; llm: No changes from the backup."]
        assert contacted == {"primary.example", "backup.example"}
    else:
        assert contacted == {"primary.example"}
