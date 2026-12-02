import json
import re
from pathlib import Path
from urllib.parse import urlparse

from playwright.async_api import async_playwright, expect

from studio_test_kit.auth import seed_init_script

MODEL = "unsloth/Qwen3-0.6B-GGUF"
STORAGE_KEY = "unsloth_chat_pills_by_model"


async def drive(
    session,
    out_dir: Path,
    label: str,
    engine: str = "chromium",
    mock_api: bool = False,
):
    status = {
        "active_model": MODEL,
        "model_identifier": MODEL,
        "is_gguf": True,
        "is_vision": False,
        "supports_tools": True,
        "loading": [],
        "loaded": [MODEL],
        "serving": [MODEL],
    }
    responses = {
        "/api/auth/status": {
            "initialized": True,
            "requires_password_change": False,
            "login_mode": "single",
            "full_access": True,
        },
        "/api/health": {
            "status": "healthy",
            "device_type": "cpu",
            "version": "2026.11.1",
            "chat_only": True,
        },
        "/api/chat/settings": {"settings": {}},
        "/api/chat/threads": {"threads": [], "has_more": False},
        "/api/chat/projects": {"projects": []},
        "/api/chat/pins": {"pins": []},
        "/api/models/list": {"models": [], "default_models": []},
        "/api/models/loras": {"loras": [], "outputs_dir": "/out"},
        "/api/settings/pinned-models": {"pinned": []},
        "/api/inference/status": status,
    }

    async def fixture(route):
        body = responses.get(urlparse(route.request.url).path)
        await route.fulfill(status = 404 if body is None else 200, json = body or {})

    async with async_playwright() as pw:
        browser = await getattr(pw, engine).launch()
        try:
            page = await browser.new_page(viewport = {"width": 1100, "height": 780})
            remembered_pills = json.dumps({MODEL: {"toolsEnabled": False}})
            await page.add_init_script(
                seed_init_script(session, [])
                + f"""
                if (!sessionStorage.getItem({json.dumps(STORAGE_KEY)})) {{
                    localStorage.setItem({json.dumps(STORAGE_KEY)}, {json.dumps(remembered_pills)});
                    sessionStorage.setItem({json.dumps(STORAGE_KEY)}, "seeded");
                }}
                """
            )
            if mock_api:
                await page.route("**/api/**", fixture)
                page.on("pageerror", lambda error: print(engine, str(error), flush = True))
            else:
                await page.route(
                    "**/api/inference/status**", lambda route: route.fulfill(json = status)
                )
            await page.goto(f"{session.base_url}/chat")
            plus = page.get_by_role("button", name = "Tools and attachments", exact = True)
            search = page.get_by_role("menuitem", name = "Web search", exact = True)
            model_name = page.get_by_text(re.compile(r"Qwen3[- ]0\.6B")).first
            await expect(model_name).to_be_visible(timeout = 30_000)
            await plus.click()
            await expect(search).to_be_enabled()
            await expect(search).not_to_have_class(re.compile(r"\btext-primary\b"))
            await page.keyboard.press("Escape")
            await page.get_by_role("button", name = "Settings", exact = True).click()
            await page.get_by_role("button", name = "Reset preferences", exact = True).click()
            async with page.expect_event("domcontentloaded"):
                await page.get_by_role("button", name = "Reset and reload", exact = True).click()
            remembered = await page.evaluate("(key) => localStorage.getItem(key)", STORAGE_KEY)
            active = label.upper() == "AFTER"
            assert (remembered is None) == active, (label, remembered)
            await expect(model_name).to_be_visible(timeout = 30_000)
            await plus.click()
            await expect(search).to_be_enabled()
            highlighted = re.compile(r"\btext-primary\b")
            if active:
                await expect(search).to_have_class(highlighted)
            else:
                await expect(search).not_to_have_class(highlighted)
            shot = out_dir / f"{label.lower()}_search.png"
            await page.get_by_role("menu").filter(has = search).screenshot(path = str(shot))
            return [shot], {
                "search_enabled": active,
                "remembered_override_present": remembered is not None,
            }
        except Exception:
            if mock_api:
                await page.screenshot(path = str(out_dir / f"{label.lower()}_failure.png"))
                print(page.url, (await page.locator("body").inner_text())[:1000], flush = True)
            raise
        finally:
            await browser.close()
