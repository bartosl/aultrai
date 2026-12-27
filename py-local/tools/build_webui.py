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

_here = pathlib.Path(__file__).resolve()
ROOT = next((p for p in _here.parents if (p / "web" / "index.html").is_file()), _here.parents[1])
WEB = ROOT / "web"

html = (WEB / "index.html").read_text(encoding="utf-8")
css = (WEB / "style.css").read_text(encoding="utf-8")
js = (WEB / "app.js").read_text(encoding="utf-8")
ws = (WEB / "ws_sandbox.js").read_text(encoding="utf-8")
agent = (WEB / "agent_loop.js").read_text(encoding="utf-8")
ext = (WEB / "ext.js").read_text(encoding="utf-8")
panel = (WEB / "ws_panel.js").read_text(encoding="utf-8")
hl = (WEB / "highlight.js").read_text(encoding="utf-8")
svg = (WEB / "logo.svg").read_bytes()

logo = "data:image/svg+xml;base64," + base64.b64encode(svg).decode("ascii")
lockup = "data:image/webp;base64," + base64.b64encode(
    (WEB / "imgs" / "logo-lockup.webp").read_bytes()
).decode("ascii")
mark = "data:image/webp;base64," + base64.b64encode(
    (WEB / "imgs" / "logo-mark.webp").read_bytes()
).decode("ascii")
bg = "data:image/webp;base64," + base64.b64encode(
    (WEB / "imgs" / "bg-ambient.webp").read_bytes()
).decode("ascii")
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
    r'<script src="agent_loop\.js[^"]*"></script>',
    lambda m: "<script>\n" + agent + "\n</script>",
    html,
)
sched = (WEB / "schedules.js").read_text(encoding="utf-8")
html = re.sub(
    r'<script src="schedules\.js[^"]*"></script>',
    lambda m: "<script>\n" + sched + "\n</script>",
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

# Inline local assets: the engine serves one self-contained index.html at "/",
# so relative references like logo.svg would 404 in the bundled UI.
html = html.replace("logo.svg", logo)
html = html.replace("imgs/logo-lockup.webp", lockup)
html = html.replace("imgs/logo-mark.webp", mark)
html = html.replace("imgs/bg-ambient.webp", bg)
html = html.replace("forcecode.png", fc_logo)

# Embed catalog JSON as a raw string constant (chunked for MSVC 64 KiB limit)
cat_json = (WEB / "mcp-catalog.json").read_text(encoding="utf-8")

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


# The HW X-Ray inspector is a separate document loaded in an iframe. It is
# embedded as well so the single-exe release works without a web/ folder.
inspector = (WEB / "aultrai_3d_silicon_hardware_x_ray_inspector.html").read_text(encoding="utf-8")

body = "\n".join('R"HTML(' + part + ')HTML"' for part in chunks(html))
insp_body = "\n".join('R"HTML(' + part + ')HTML"' for part in chunks(inspector))
cat_body = "\n".join('R"JSON(' + part + ')JSON"' for part in chunks(cat_json))

# Vendored web assets (Three.js for the HW X-Ray inspector): path -> source.
# Served from web/ when it exists, from this table in the single-exe release.
vendor_root = WEB / "vendor"
asset_files = []
if vendor_root.is_dir():
    asset_files += sorted(p for p in vendor_root.rglob("*") if p.is_file())
asset_files.append(WEB / "aultrai_hnl_3d_splash_screen.html")
asset_entries = []
for f in asset_files:
    if not f.is_file():
        continue
    rel = f.relative_to(WEB).as_posix()
    text = f.read_text(encoding="utf-8")
    data = "\n".join('R"ASSET(' + part + ')ASSET"' for part in chunks(text))
    asset_entries.append('    {"' + rel + '",\n' + data + '},')
assets = (
    "struct EmbeddedAsset { const char* path; const char* data; };\n"
    "const EmbeddedAsset kEmbeddedAssets[] = {\n" + "\n".join(asset_entries) + "\n};\n"
    "const int kEmbeddedAssetsCount = " + str(len(asset_entries)) + ";\n"
)

out = (
    "#pragma once\n"
    "namespace aul {\n\n"
    "const char* kIndexHtml =\n" + body + ";\n\n"
    "const char* kInspectorHtml =\n" + insp_body + ";\n\n"
    "const char* kMcpCatalogJson =\n" + cat_body + ";\n\n"
    + assets +
    "\n} // namespace aul\n"
)

dest = ROOT / "src" / "server" / "webui_html.h"
dest.write_text(out, encoding="utf-8", newline="\n")
print(f"[webui] {dest} ({len(out)} bytes)")