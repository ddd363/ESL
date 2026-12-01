"""Exercise the unpacked transcript extension against native Open WebUI and a mock model."""

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import shutil
from threading import Thread
from time import time
from uuid import NAMESPACE_URL, uuid4, uuid5

import httpx
from playwright.sync_api import expect, sync_playwright

from verify_browser import (
    BASE_MODEL, MODEL, RUN_ROOT, SIGNUP, MockProvider, assert_linear, calls,
    dismiss_changelog, free_port, native_history, request, webui,
)


def transcript_id(chat_id, bucket):
    return str(uuid5(NAMESPACE_URL, f"esl-option3:{chat_id}:transcript:{bucket}"))


def timestamp(seconds):
    minutes, remainder = divmod(seconds, 60)
    return f"{minutes:02d}:{remainder:02d}"


def transcript(bucket, teacher, student):
    start = bucket * 30
    return (
        f"[Lesson transcript {timestamp(start)}.000–{timestamp(start + 30)}.000]\n\n"
        f"[{timestamp(start + 1)}.125–{timestamp(start + 3)}.875] Teacher: {teacher}\n\n"
        f"[{timestamp(start + 6)}.240–{timestamp(start + 9)}.830] Student: {student}"
    )


def message(role, content, parent, *, mid=None, revision=None):
    node = {"id": mid or str(uuid4()), "role": role, "content": content,
            "parentId": parent, "childrenIds": [], "timestamp": int(time())}
    node.update({"model": MODEL, "done": True} if role == "assistant" else {"models": [MODEL]})
    if revision is not None:
        node["meta"] = {"esl_revision": revision}
    return node


def write(api, chat, head, *nodes, notify=True):
    patch = {"currentId": head, "messages": {node["id"]: node for node in nodes}}
    request(api, "POST", f"/api/v1/chats/{chat}", json={"chat": {"history": patch}})
    if notify:
        request(api, "POST", f"/api/v1/chats/{chat}/messages/{head}/event",
                json={"type": "chat:messages", "data": patch})


def screenshot(page, name):
    page.screenshot(path=RUN_ROOT / name, animations="disabled")


def main():
    provider = ThreadingHTTPServer(("127.0.0.1", 0), MockProvider)
    Thread(target=provider.serve_forever, daemon=True).start()
    port = free_port()
    extension = RUN_ROOT / "extension"
    shutil.copytree(Path(__file__).parent / "transcript_view", extension)
    manifest = extension / "manifest.json"
    manifest.write_text(manifest.read_text().replace(":8091/", f":{port}/"))
    print(f"Screenshots and logs: {RUN_ROOT}", flush=True)
    try:
        with webui(port, f"http://127.0.0.1:{provider.server_port}/v1") as origin, \
                httpx.Client(base_url=origin, timeout=15) as api, sync_playwright() as p:
            auth = request(api, "POST", "/api/v1/auths/signup", json={**SIGNUP, "name": "Lesson Teacher"})
            api.headers["Authorization"] = f"Bearer {auth['token']}"
            request(api, "POST", "/api/v1/models/create", json={
                "id": MODEL, "base_model_id": BASE_MODEL, "name": "ESL Live Lesson", "meta": {},
                "params": {"stream_response": True},
            })
            chat = request(api, "POST", "/api/v1/chats/new", json={"chat": {
                "title": "Travel stories", "models": [MODEL], "history": {"currentId": None, "messages": {}},
            }})["id"]
            nodes = []

            def seed(role, content, mid=None):
                node = message(role, content, nodes[-1]["id"] if nodes else None,
                               mid=mid, revision=1 if mid else None)
                if nodes:
                    nodes[-1]["childrenIds"] = [node["id"]]
                nodes.append(node)
                return node

            seed("user", transcript(0, "Where did you go last weekend?", "I went to a market by the river."), transcript_id(chat, 0))
            seed("user", transcript(1, "What did you do there?", "I bought a book and met a friend."), transcript_id(chat, 1))
            question = seed("user", "What is one gentle correction I can offer?")
            reply = seed("assistant", "Model the phrase **went to the market** and let the student finish the story.")
            seed("user", transcript(2, "How did you get there?", "We took the bus, then we walked over the bridge."), transcript_id(chat, 2))
            original = transcript(3, "What happened when you arrived?", "I bought a pear [uncertain] from a small shop.")
            last = seed("user", original, transcript_id(chat, 3))
            write(api, chat, last["id"], *nodes, notify=False)

            browser_options = {"headless": True, "channel": "chromium"}
            screen = {"width": 1210, "height": 890}

            def open_chat(context):
                context.add_init_script(f"localStorage.setItem('token', {json.dumps(auth['token'])})")
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(f"{origin}/c/{chat}", wait_until="domcontentloaded")
                expect(page.locator("#chat-input")).to_be_visible(timeout=15000)
                dismiss_changelog(page)
                return page

            with p.chromium.launch(**browser_options) as browser:
                plain = open_chat(browser.new_context(viewport=screen, color_scheme="light"))
                expect(plain.locator(f"#message-{last['id']}")).to_be_visible()
                screenshot(plain, "before.png")

            with p.chromium.launch_persistent_context(
                RUN_ROOT / "chrome-profile", **browser_options, viewport=screen, color_scheme="light",
                args=[f"--disable-extensions-except={extension}", f"--load-extension={extension}"],
            ) as context:
                page = open_chat(context)
                blocks = page.locator(".esl-transcript-block")
                live = page.locator(".esl-transcript-block[data-current]")
                expect(blocks).to_have_count(2, timeout=15000)
                expect(live.locator(".esl-transcript-turn")).to_have_count(4)
                expect(blocks.first).to_have_js_property("open", False)
                expect(live).to_have_js_property("open", True)
                expect(live.locator("time").first).to_have_text("01:01")
                expect(live.locator("time").first).to_have_attribute("title", "01:01.125–01:03.875")
                assert live.locator('[data-speaker="student"]').first.evaluate(
                    "e => parseInt(getComputedStyle(e).fontWeight)"
                ) > live.locator('[data-speaker="teacher"]').first.evaluate(
                    "e => parseInt(getComputedStyle(e).fontWeight)"
                )
                expect(page.locator(f"#message-{question['id']}")).to_be_visible()
                expect(page.locator(f"#message-{reply['id']}")).to_be_visible()
                expect(page.locator(f"#message-{last['id']}")).to_be_hidden()
                screenshot(page, "after.png")
                blocks.first.locator("summary").click()
                expect(blocks.first).to_have_js_property("open", True)
                expect(blocks.first.get_by_text("I went to a market", exact=False)).to_be_visible()
                blocks.first.locator("summary").click()
                expect(blocks.first).to_have_js_property("open", False)

                frames = []
                # Reload once so the listener attaches before Socket.IO opens.
                page.on("websocket", lambda ws: ws.on("framereceived", lambda frame: frames.append(str(frame))))
                page.reload(wait_until="domcontentloaded")
                live.get_by_text("pear [uncertain]", exact=False).wait_for()
                composer = page.locator("#chat-input")
                composer.fill("Could you suggest a short practice question?")
                expect(composer).to_be_focused()
                caret = page.evaluate("getSelection().anchorOffset")
                history = native_history(api, chat)

                def append_bucket(bucket, content):
                    state = native_history(api, chat)
                    parent = state["messages"][state["currentId"]]
                    node = message("user", content, parent["id"], mid=transcript_id(chat, bucket), revision=1)
                    parent["childrenIds"] = [node["id"]]
                    write(api, chat, node["id"], parent, node)
                    return node

                added = append_bucket(4, transcript(4, "What did the shopkeeper say?", "She said the shop was closing soon."))
                expect(live.get_by_text("She said the shop was closing soon.", exact=False)).to_be_visible()
                expect(blocks).to_have_count(2)
                expect(composer).to_be_focused()
                assert page.evaluate("getSelection().anchorOffset") == caret
                assert any("chat:messages" in frame and added["id"] in frame for frame in frames)
                assert not calls
                current_history = native_history(api, chat)
                revised = current_history["messages"][last["id"]]
                assert history["messages"][last["id"]]["content"] == original
                revised.update(content=original.replace("pear [uncertain]", "pair of shoes"), meta={"esl_revision": 2})
                write(api, chat, added["id"], revised)
                expect(live.get_by_text("pair of shoes", exact=False)).to_be_visible()
                expect(live.get_by_text("pear [uncertain]", exact=False)).to_have_count(0)

                scroller = page.locator("#messages-container")
                long_talk = " ".join(["We checked the map and asked someone at the station."] * 110)
                append_bucket(5, transcript(5, "How did you find your way?", long_talk))
                expect(live.get_by_text("How did you find your way?", exact=False)).to_have_count(1)
                page.wait_for_function("""() => {const e=document.querySelector('#messages-container');
                    return e.scrollHeight - e.scrollTop - e.clientHeight < 40} """)
                scroller.evaluate("e => {e.scrollTop = 60;}")
                page.wait_for_function("document.querySelector('#messages-container').scrollTop <= 80")
                expect(live.locator("summary")).to_be_hidden()
                append_bucket(6, transcript(6, "Who helped you?", "New speech arrived while reading."))
                expect(live.get_by_text("New speech arrived while reading.", exact=False)).to_have_count(1)
                assert scroller.evaluate("e => e.scrollTop") < 150, "Live updates jumped to the bottom while reading."

                page.locator("#send-message-button").click()
                expect(page.get_by_text("MOCK-ANSWER-1", exact=False)).to_be_visible(timeout=15000)
                expect(live).to_have_count(0)
                assert len(calls) == 1
                outbound = json.dumps(calls[0]["messages"], ensure_ascii=False)
                assert "[01:31.125–01:33.875]" in outbound and "pair of shoes" in outbound
                assert "New speech arrived while reading." in outbound and "pear [uncertain]" not in outbound
                append_bucket(7, transcript(7, "What would you do next time?", "New transcript after the question."))
                expect(live.get_by_text("New transcript after the question.", exact=False)).to_be_visible()
                expect(blocks).to_have_count(3)
                expected = native_history(api, chat)
                assert_linear(expected)
                page.reload(wait_until="domcontentloaded")
                expect(live.get_by_text("New transcript after the question.", exact=False)).to_be_visible()
                assert native_history(api, chat) == expected
                assert len(calls) == 1
                print("PASS grouping, collapse, speaker emphasis, live revision, exact model context, scrolling, draft focus and saved history", flush=True)
    finally:
        provider.shutdown()
        provider.server_close()


if __name__ == "__main__":
    main()
