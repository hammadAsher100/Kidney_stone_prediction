"""Smoke test for the eight demonstration slices at desktop and mobile widths."""
from pathlib import Path
from playwright.sync_api import sync_playwright, expect


def main():
    with sync_playwright() as pw:
        builds = sorted((Path.home()/"AppData/Local/ms-playwright").glob("chromium-*/chrome-win*/chrome.exe"))
        browser = pw.chromium.launch(executable_path=builds[-1] if builds else None)
        page = browser.new_page()
        page.goto("http://127.0.0.1:8594/examples")
        expect.set_options(timeout=30000)
        images = page.locator('[data-testid="stImage"] img')
        expect(images).to_have_count(8)
        for name in ("Normal","Cyst","Tumor","Stone"):
            for i in (1,2):
                expect(page.get_by_text(f"{name} · {i}",exact=True)).to_be_visible()
        for mode,caption in [("Reference","reference pixels"),("Prediction","predicted pixels")]:
            page.get_by_text(mode,exact=True).first.click()
            expect(page.get_by_text(caption,exact=False)).to_have_count(8)
            expect(images).to_have_count(8)
        page.set_viewport_size({"width":390,"height":844})
        expect(images).to_have_count(8)
        expect(page.locator('[data-testid="stException"]')).to_have_count(0)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        browser.close()
        print("Eight cases, three modes and mobile layout passed")


if __name__=="__main__":
    main()
