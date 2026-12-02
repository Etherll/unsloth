import json

from studio_test_kit.auth import StudioAuth, seed_init_script
from studio_test_kit.ui import open_chat


async def drive(session, out_dir, label):
    head = label == "AFTER"
    seed = seed_init_script(
        StudioAuth(session.access_token, session.refresh_token, session.base_url),
        [],
        extra_local_storage = {"theme": "system", "palette": "standard"},
    )
    shots, facts = [], {}
    snapshot = """() => ({
      background: getComputedStyle(document.documentElement).getPropertyValue("--background").trim(),
      meta: document.querySelector('meta[name="theme-color"]')?.content ?? null,
    })"""
    async with open_chat(session.base_url, init_scripts = [seed], viewport = (390, 840)) as chat:
        page = chat.page
        manifest = await page.evaluate("async () => (await fetch('/manifest.webmanifest')).json()")
        assert manifest["display"] == "standalone"
        facts["manifest_theme_color"] = manifest.get("theme_color")
        assert facts["manifest_theme_color"] == (None if head else "#fefefd")
        await page.emulate_media(color_scheme = "dark")
        for name, scheme, palette, background in (
            ("standard_dark", "dark", "standard", "#181818"),
            ("blueberry_dark", "dark", "blueberry", "#141726"),
            ("blueberry_light", "light", "blueberry", "#f6f7fc"),
            ("standard_light", "light", "standard", "#fefefd"),
        ):
            await page.emulate_media(color_scheme = scheme)
            await page.evaluate(
                """(palette) => {
                  localStorage.setItem("palette", palette);
                  dispatchEvent(new StorageEvent("storage", {key: "palette", newValue: palette}));
                }""",
                palette,
            )
            expected = {"background": background, "meta": background if head else None}
            await page.wait_for_function(
                f"(expected) => JSON.stringify(({snapshot})()) === JSON.stringify(expected)",
                arg = expected,
            )
            facts[name] = await page.evaluate(snapshot)
            if name == "standard_dark":
                shot = out_dir / "studio-dark.png"
                await page.screenshot(path = shot, animations = "disabled")
                shots.append(shot)
    print(json.dumps(facts))
    return shots, facts
