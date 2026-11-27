"""Build the self-contained simulator page: engine + trained weights + main figure inlined."""
import base64
import json
import sys

data_path, fig_path, out_path = sys.argv[1:4]
fig2_path = sys.argv[4] if len(sys.argv) > 4 else None
d = json.load(open(data_path))
d.pop("reference", None)  # parity episodes are for tests only
html = open("template.html").read()
html = html.replace("/*__ENGINE__*/", open("engine.js").read())
html = html.replace("/*__DATA__*/", json.dumps(d, separators=(",", ":")))
html = html.replace("__FIG__", "data:image/png;base64," + base64.b64encode(open(fig_path, "rb").read()).decode())
if fig2_path:
    html = html.replace("__FIG2__", "data:image/png;base64," + base64.b64encode(open(fig2_path, "rb").read()).decode())
open(out_path, "w").write(html)
print(out_path, len(html) // 1024, "KB")
