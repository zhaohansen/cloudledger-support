# tests/test_chat.py
# 覆盖：无证据不编造、引用来自实际检索、会话不跨用户读取。

from __future__ import annotations

from tests.helpers import auth, token_for


async def _new_session(client, token: str) -> str:
    response = await client.post("/api/chat/sessions", headers=auth(token), json={"title": "测试会话"})
    assert response.status_code == 200
    return response.json()["id"]


async def test_reopen_confirmed_draft_shows_ticket(client):
    token = await token_for("customer_a")
    sid = await _new_session(client, token)
    url = f"/api/chat/sessions/{sid}/messages"
    response = await client.post(url, headers=auth(token), json={
        "content": "转人工，v2.2 报销附件上传失败，提示文件过大，已尝试重传",
    })
    draft = response.json()["draft"]
    confirmed = await client.post("/api/tickets/confirm", headers=auth(token), json={
        "draft_id": draft["id"], "expected_version": draft["version"],
    })
    ticket = confirmed.json()["ticket"]
    for suffix in ("", "?limit=30"):
        items = (await client.get(url + suffix, headers=auth(token))).json()["items"]
        assert items[-1]["meta"]["draft"] is None
        assert items[-1]["meta"]["ticket"]["ticket_no"] == ticket["ticket_no"]


async def test_no_evidence_does_not_fabricate(client):
    """14. 资料中没有依据时明确说明，不返回编造引用。"""
    token = await token_for("customer_a")
    session_id = await _new_session(client, token)

    response = await client.post(
        f"/api/chat/sessions/{session_id}/messages",
        headers=auth(token),
        json={"content": "量子纠缠通信设备的校准步骤是什么？"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer_mode"] == "no_evidence"
    assert body["citations"] == []
    assert "没有找到" in body["reply"]


async def test_citations_come_from_retrieved_documents(client):
    """15. 回答引用来自本次检索结果，编号连续且能对应资料与章节。"""
    token = await token_for("customer_a")
    session_id = await _new_session(client, token)

    response = await client.post(
        f"/api/chat/sessions/{session_id}/messages",
        headers=auth(token),
        json={"content": "v2.2 报销单保存草稿后为什么部门可用预算被冻结？", "product_version": "v2.2"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    citations = body["citations"]
    assert citations, "应命中 v2.2 预算控制相关资料"
    assert body["answer_mode"] in ("extractive", "llm")

    for index, citation in enumerate(citations, start=1):
        assert citation["index"] == index
        assert citation["document_id"]
        assert citation["title"]
        assert citation["snippet"]
        # 指定 v2.2 时只应引用 v2.2 或全版本资料
        assert citation["product_version"] in ("v2.2", "all")

    titles = " ".join(citation["title"] for citation in citations)
    assert "预算" in titles or "v2.2" in titles


async def test_chat_sessions_are_isolated_between_users(client):
    """16. 会话按用户隔离，其他用户读取返回 404。"""
    token_a = await token_for("customer_a")
    token_b = await token_for("customer_b")
    session_id = await _new_session(client, token_a)

    own = await client.get(f"/api/chat/sessions/{session_id}/messages", headers=auth(token_a))
    assert own.status_code == 200

    other = await client.get(f"/api/chat/sessions/{session_id}/messages", headers=auth(token_b))
    assert other.status_code == 404


async def test_old_tenant_session_hidden_after_tenant_change(client):
    from dataclasses import replace

    from app.db import AsyncSessionLocal
    from app.services.chat import get_session, list_sessions
    from fastapi import HTTPException
    import pytest
    from tests.helpers import ctx_for

    user = await ctx_for("customer_a")
    session_id = await _new_session(client, await token_for(user.username))
    other_tenant = await ctx_for("customer_b")
    moved_user = replace(user, tenant_id=other_tenant.tenant_id)
    assert moved_user.tenant_id != user.tenant_id
    async with AsyncSessionLocal() as db:
        sessions = await list_sessions(db, moved_user)
        assert session_id not in [session.id for session in sessions]
        with pytest.raises(HTTPException) as exc:
            await get_session(db, moved_user, session_id)
        assert exc.value.status_code == 404


async def test_chat_pagination_and_idempotent_message(client):
    token = await token_for("customer_a")
    session_id = await _new_session(client, token)
    url = f"/api/chat/sessions/{session_id}/messages"
    headers = {**auth(token), "Idempotency-Key": "pagination-turn"}
    first = await client.post(url, headers=headers, json={"content": "你好"})
    replay = await client.post(url, headers=headers, json={"content": "你好"})
    conflict = await client.post(url, headers=headers, json={"content": "谢谢"})
    assert first.status_code == replay.status_code == 200, (first.text, replay.text)
    assert first.json() == replay.json()
    trace = first.json()["trace"]
    assert [s["node"] for s in trace] == ["load_context", "classify", "smalltalk"]
    assert all(set(s) == {"node", "ms"} and s["ms"] >= 0 for s in trace)
    assert conflict.status_code == 409

    first_page = (await client.get(url, headers=auth(token), params={"limit": 1})).json()
    assert [message["role"] for message in first_page["items"]] == ["assistant"]
    assert first_page["items"][0]["meta"]["trace"] == trace
    older_page = (await client.get(
        url, headers=auth(token), params={"limit": 1, "before": first_page["next_before"]}
    )).json()
    assert [message["role"] for message in older_page["items"]] == ["user"]
    assert older_page["next_before"] is None


async def test_streamed_turn_can_be_replayed_without_duplicate_messages(client):
    token = await token_for("customer_a")
    session_id = await _new_session(client, token)
    base = f"/api/chat/sessions/{session_id}"
    headers = {**auth(token), "Idempotency-Key": "stream-test"}
    payload = {"content": "你好"}
    first = await client.post(f"{base}/stream", headers=headers, json=payload)
    replay = await client.post(f"{base}/stream", headers=headers, json=payload)
    assert first.status_code == replay.status_code == 200, (first.text, replay.text)
    assert '"type": "saved"' in first.text and '"type": "saved"' in replay.text
    history = await client.get(f"{base}/messages", headers=auth(token))
    assert [message["role"] for message in history.json()["items"]] == ["user", "assistant"]


async def test_stream_key_distinguishes_search_mode(client):
    token = await token_for("customer_a")
    sid = await _new_session(client, token)
    url = f"/api/chat/sessions/{sid}/stream"
    headers = {**auth(token), "Idempotency-Key": "search-mode"}
    payload = {"content": "差旅费怎么报销？"}
    first = await client.post(url, headers=headers, json=payload)
    assert first.status_code == 200 and '"type": "saved"' in first.text
    changed = await client.post(url, headers=headers, json={**payload, "use_web_search": True})
    assert changed.status_code == 409


async def test_interrupted_answer_does_not_claim_saved_before_commit(client, monkeypatch):
    from app.services import chat

    async def broken_stream(*args, **kwargs):
        yield {"type": "token", "content": "部分内容"}
        raise RuntimeError("stream interrupted")

    async def fail_save(*args, **kwargs):
        raise RuntimeError("write failed")

    token = await token_for("customer_a")
    sid = await _new_session(client, token)
    monkeypatch.setattr(chat.qa_service, "stream_answer", broken_stream)
    monkeypatch.setattr(chat, "_persist_assistant", fail_save)
    response = await client.post(f"/api/chat/sessions/{sid}/stream", headers=auth(token),
                                 json={"content": "差旅费怎么报销？"})
    assert "stream_exception" in response.text and "internal_error" in response.text
    assert "已保存" not in response.text and '"type": "saved"' not in response.text


async def test_delete_session_owner_only(client):
    """用户可删除自己的会话，他人尝试删除返回 404。"""
    token_a = await token_for("customer_a")
    token_b = await token_for("customer_b")
    session_id = await _new_session(client, token_a)

    other = await client.delete(f"/api/chat/sessions/{session_id}", headers=auth(token_b))
    assert other.status_code == 404

    ok = await client.delete(f"/api/chat/sessions/{session_id}", headers=auth(token_a))
    assert ok.status_code == 200
    assert ok.json()["deleted"] is True

    after = await client.get(f"/api/chat/sessions/{session_id}/messages", headers=auth(token_a))
    assert after.status_code == 404


async def test_chat_pagination_with_frozen_clock(client, monkeypatch):
    from app.services import chat

    instant = chat.utcnow()
    monkeypatch.setattr(chat, "utcnow", lambda: instant)
    token = await token_for("customer_a")
    session_id = await _new_session(client, token)
    url = f"/api/chat/sessions/{session_id}/messages"
    for content in ("你好", "谢谢"):
        response = await client.post(url, headers=auth(token), json={"content": content})
        assert response.status_code == 200
    items = (await client.get(url, headers=auth(token), params={"limit": 4})).json()["items"]
    assert [item["role"] for item in items] == ["user", "assistant"] * 2
    times = [item["created_at"] for item in items]
    assert times == sorted(set(times))


def test_hash_query_expansion_requires_business_context():
    from app.services.retrieval import _expand_hash_query

    assert "OCR" in _expand_hash_query("手机扫描发票")
    assert "银行退票" in _expand_hash_query("转账被退回")
    for query in ("手机拍照", "车票怎么退回", "预算额度不够"):
        assert _expand_hash_query(query) == query
