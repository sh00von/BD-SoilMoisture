"""Offline Mermaid -> SVG + 300-DPI PNG + Vector PDF + Editable Excalidraw renderer."""
from __future__ import annotations
import base64
import http.server
import pathlib
import socketserver
import sys
import threading
from playwright.sync_api import sync_playwright

BUNDLE = pathlib.Path(
    r"C:\Users\Shovon\.gemini\antigravity-cli\skills\gstack\lib\diagram-render\dist\diagram-render.html"
)


def render(mmd_path: pathlib.Path, png_width: int = 2400) -> None:
    src_b64 = base64.b64encode(mmd_path.read_bytes()).decode("ascii")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(BUNDLE.parent), **kw)
        def log_message(self, *a):
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1200})
        page.goto(f"http://127.0.0.1:{port}/{BUNDLE.name}")
        page.wait_for_selector("#done", timeout=15000)

        svg = page.evaluate(
            f"""async () => {{
                const src = decodeURIComponent(escape(atob('{src_b64}')));
                window.__svg = await window.__renderMermaid('diagram-1', src);
                return window.__svg;
            }}"""
        )
        png_b64 = page.evaluate(f"async () => await window.__rasterize(window.__svg, {png_width})")
        excal = page.evaluate(
            f"""async () => {{
                const src = decodeURIComponent(escape(atob('{src_b64}')));
                return await window.__mermaidToExcalidraw(src);
            }}"""
        )

        # Render vector PDF sized tightly to SVG bounding box
        page2 = browser.new_page(viewport={"width": 1800, "height": 1400})
        page2.set_content(f"<html><body style='margin:0;padding:10px;background:white;'>{svg}</body></html>")
        bbox = page2.locator("svg").bounding_box()
        w_in = max(4.0, (bbox["width"] + 24) / 96.0)
        h_in = max(3.0, (bbox["height"] + 24) / 96.0)
        page2.pdf(
            path=str(mmd_path.with_suffix(".pdf")),
            width=f"{w_in:.2f}in",
            height=f"{h_in:.2f}in",
            print_background=True,
            margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
        )
        browser.close()
    srv.shutdown()

    out = mmd_path.with_suffix("")
    out.with_suffix(".svg").write_text(svg, encoding="utf-8")
    raw_png = base64.b64decode(png_b64.split(",", 1)[1] if "," in png_b64 else png_b64)
    out.with_suffix(".png").write_bytes(raw_png)
    out.with_suffix(".excalidraw").write_text(excal if isinstance(excal, str) else str(excal), encoding="utf-8")
    print(f"OK {mmd_path.stem}: SVG={len(svg)}B, PNG={len(raw_png)}B, PDF={out.with_suffix('.pdf').stat().st_size}B, EXCAL={len(str(excal))}B ({w_in:.1f}x{h_in:.1f} in)")


if __name__ == "__main__":
    target = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(
        r"D:\Paper\BD-SoilMoisture\figures\Fig01_Methodology_Workflow.mmd"
    )
    render(target)
