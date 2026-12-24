"""Run after installing Playwright and Chromium with the app running."""

import json
import os

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM"))
    page = browser.new_page()
    page.goto("http://127.0.0.1:" + os.getenv("PORT", "8080") + "/")
    page.wait_for_selector("article")
    for field, limit in [("#source", 16000), ("#draft", 4000)]:
        page.fill(field, "")
        page.keyboard.insert_text("a" * limit + "Z")
        assert page.input_value(field).endswith("Z")
        page.click("#run")
        assert f"exceeds {limit} characters" in page.inner_text("#report")
        page.fill(field, "Example.")
    page.select_option("#mode", index=1)
    page.fill(
        "#source",
        "The Apollo 11 mission landed on the Moon in 1969. Neil Armstrong was the first person to walk on the Moon.",
    )
    page.fill("#draft", "In which year did Apollo 11 land on the Moon?")
    page.click("#run")
    page.wait_for_selector("#save", timeout=150000)
    page.locator("summary").first.click()
    page.locator("details select").first.select_option(label="Approve")
    with page.expect_download() as info:
        page.click("#save")
    result = json.loads(info.value.path().read_text())
    print(json.dumps(result, indent=2))
    assert result["reviewed_answer"] == result["answer"]
    assert result["short_answer"] == "1969"
    assert result["rows"][0]["verdict"] == "Supported"
    page.set_viewport_size(dict(width=375, height=800))
    assert page.evaluate("document.body.scrollWidth<=375")
    browser.close()
