"""Exercise the offline reader on a synthetic frame. Never submit a CT review."""
import base64
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from playwright.sync_api import sync_playwright,expect
from reference_review import validate_case


def main():
    raw = io.BytesIO()
    Image.new("L",(256,256),60).save(raw,format="JPEG")
    frame = dict(width=256,height=256,sha256="synthetic",id="R001",
                 src="data:image/jpeg;base64,"+base64.b64encode(raw.getvalue()).decode())
    html = Path(__file__).with_name("reference_reader.html").read_text(encoding="utf8")
    with TemporaryDirectory() as d, sync_playwright() as pw:
        root = Path(d)
        path = root/"test.html"
        path.write_text(html.replace("__FRAMES__",json.dumps([frame])),encoding="utf8")
        builds = sorted((Path.home()/"AppData/Local/ms-playwright").glob("chromium-*/chrome-win*/chrome.exe"))
        browser = pw.chromium.launch(executable_path=builds[-1] if builds else None)
        page = browser.new_page()
        page.set_default_timeout(10000)
        errors = []
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto(path.as_uri())
        page.select_option("#zoom","1")
        page.select_option("#status","present")
        def click(x,y):
            page.locator("#ct").click(position=dict(x=x,y=y))
        click(90,100)
        page.click("#box")
        click(30,30)
        click(180,170)
        page.click("#polygon")
        for p in [(40,40),(160,40),(160,150),(40,150)]:
            click(*p)
        page.click("#hide")
        page.click("#hide")
        with page.expect_download() as saved:
            page.click("#save")
        saved.value.save_as(root/"draft.json")
        page.reload()
        page.set_input_files("#file",root/"draft.json")
        expect(page.locator("#status")).to_have_value("present")
        page.click("#submit")
        expect(page.locator("#message")).to_contain_text("Complete")
        page.fill("#reviewer","synthetic test")
        page.fill("#role","software test")
        page.fill("#date","2026-01-01")
        page.check("#independent")
        page.select_option("#zoom","1")
        page.click("#point")
        click(90,100)
        page.click("#submit")
        expect(page.locator("#message")).to_contain_text("duplicate center")
        page.click("#undo")
        page.click("#point")
        click(210,210)
        with page.expect_download() as multiple:
            page.click("#submit")
        multi = json.loads(multiple.value.path().read_bytes())["cases"]["R001"]
        assert len(multi["lesions"])==2 and validate_case(multi,frame) is None
        page.click("#remove")
        assert not page.evaluate("simpleBoundary([[0,0],[6,6],[6,0],[0,6]])")
        with page.expect_download() as final:
            page.click("#submit")
        obj = json.loads(final.value.path().read_bytes())
        item = obj["cases"]["R001"]
        assert obj["final"] and item["lesions"][0]["point"]==[90,100]
        assert item["lesions"][0]["box"]==[30,30,180,170]
        assert validate_case(item,frame).sum()==121*111
        assert not errors,errors
        browser.close()
    print("Offline reader native geometry, resume and export passed")


if __name__=="__main__":
    main()
