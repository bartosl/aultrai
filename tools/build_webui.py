"""Bundle web/ into src/server/webui_html.h (one self-contained index.html).

The engine serves kIndexHtml at "/" so the app's "Open chat" entry always
gets the current standalone UI, same-origin (no CORS, no second web server).

Run from build.bat or manually:
    python tools/build_webui.py
"""
import base64
import io
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
WEB = ROOT / "web"

html = (WEB / "index.html").read_text(encoding="utf-8")
css = (WEB / "style.css").read_text(encoding="utf-8")
js = (WEB / "app.js").read_text(encoding="utf-8")
ws = (WEB / "ws_sandbox.js").read_text(encoding="utf-8")
ext = (WEB / "ext.js").read_text(encoding="utf-8")
panel = (WEB / "ws_panel.js").read_text(encoding="utf-8")
hl = (WEB / "highlight.js").read_text(encoding="utf-8")
svg = (WEB / "logo.svg").read_bytes()

logo = "data:image/svg+xml;base64," + base64.b64encode(svg).decode("ascii")
fc_logo = "data:image/png;base64," + base64.b64encode(
    (WEB / "forcecode.png").read_bytes()
).decode("ascii")

html = re.sub(
    r'<link rel="stylesheet" href="style\.css[^"]*">',
    lambda m: "<style>\n" + css + "\n</style>",
    html,
)
html = re.sub(
    r'<script src="highlight\.js[^"]*"></script>',
    lambda m: "<script>\n" + hl + "\n</script>",
    html,
)
html = re.sub(
    r'<script src="ws_sandbox\.js[^"]*"></script>',
    lambda m: "<script>\n" + ws + "\n</script>",
    html,
)
html = re.sub(
    r'<script src="app\.js[^"]*"></script>',
    lambda m: "<script>\n" + js + "\n</script>",
    html,
)
html = re.sub(
    r'<script src="ext\.js[^"]*"></script>',
    lambda m: "<script>\n" + ext + "\n</script>",
    html,
)
html = re.sub(
    r'<script src="ws_panel\.js[^"]*"></script>',
    lambda m: "<script>\n" + panel + "\n</script>",
    html,
)
html = html.replace("logo.svg", logo)
html = html.replace("forcecode.png", fc_logo)
html = html.replace('<html lang="sk">', '<html lang="en">')

if ")HTML\"" in html:
    raise SystemExit("web bundle contains the raw-string terminator )HTML\"")
if "</script>" in js:
    raise SystemExit("app.js contains </script>, which would close the inline tag")
if "</script>" in ws:
    raise SystemExit("ws_sandbox.js contains </script>, which would close the inline tag")
if "</script>" in hl:
    raise SystemExit("highlight.js contains </script>, which would close the inline tag")
if "</script>" in ext:
    raise SystemExit("ext.js contains </script>, which would close the inline tag")
if "</script>" in panel:
    raise SystemExit("ws_panel.js contains </script>, which would close the inline tag")


def chunks(text: str, size: int = 12000):
    """MSVC caps a single string literal (~64 KiB); split on newline boundaries."""
    out = []
    i = 0
    while i < len(text):
        j = min(len(text), i + size)
        if j < len(text):
            k = text.rfind("\n", i, j)
            if k > i:
                j = k + 1
        out.append(text[i:j])
        i = j
    return out


body = "\n".join('R"HTML(' + part + ')HTML"' for part in chunks(html))
out = (
    "#pragma once\n"
    "namespace aul {\n\n"
    "const char* kIndexHtml =\n" + body + ";\n\n"
    "} // namespace aul\n"
)

dest = ROOT / "src" / "server" / "webui_html.h"
dest.write_text(out, encoding="utf-8", newline="\n")
print(f"[webui] {dest} ({len(out)} bytes)")
