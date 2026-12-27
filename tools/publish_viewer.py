"""Copy each clip's self-contained 3D viewer (tools.ball3d_viewer) into web/, to host on Vercel.

    python -m tools.publish_viewer                  # every clip in output/ with a ball3d_view.html
    python -m tools.publish_viewer holdout1 test46   # just these

ball3d_view.html has its data baked in (tools.ball3d_viewer) and only loads three.js from a CDN,
so it needs no server, API, or storage bucket - just static hosting. Deploy: cd web && vercel --prod
(first run prompts login/link; after that, re-run this + vercel --prod to publish new clips).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from core.common import paths

WEB = Path(__file__).resolve().parent.parent / "web"


def _index_html(stems: list[str]) -> str:
    """Same HUD look as ball3d_viewer.html's own page (dark surface, hairlines, Fira Sans/Code,
    cyan accent) so the landing page doesn't jar against the viewers it links to."""
    rows = "\n".join(f'      <li><a href="{s}.html">{s}</a></li>' for s in stems)
    return f"""<title>VolleyVision</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Fira+Code:wght@500;600&family=Fira+Sans:wght@400;500;600;700&display=swap">
<style>
:root {{
  --bg: #05080f; --panel: #0b1220; --ink: #e2e8f0; --muted: #8b9bb4;
  --rule: #1c2a40; --accent: #22d3ee;
  --body: "Fira Sans", "Segoe UI", system-ui, sans-serif;
  --num: "Fira Code", ui-monospace, "SF Mono", monospace;
  color-scheme: dark;
}}
html, body {{ background: var(--bg); color: var(--ink); }}
body {{ font-family: var(--body); font-size: 15px; margin: 0; padding: 22px 16px 40px; }}
.wrap {{ max-width: 760px; margin: 0 auto; display: grid; gap: 16px; }}
header {{ border-bottom: 1px solid var(--rule); padding-bottom: 12px; }}
h1 {{ font: 600 1.35rem/1.2 var(--num); letter-spacing: .02em; margin: 0; text-transform: uppercase; }}
h1::before {{ content: ""; display: inline-block; width: 8px; height: 8px; background: var(--accent); margin-right: 10px; vertical-align: 2px; }}
.sub {{ color: var(--muted); font: 500 .8rem/1.6 var(--num); letter-spacing: .04em; text-transform: uppercase; }}
ul {{ list-style: none; margin: 0; padding: 0; border: 1px solid var(--rule); border-radius: 4px; overflow: hidden; background: var(--panel); }}
li + li {{ border-top: 1px solid var(--rule); }}
a {{ display: block; padding: 12px 16px; color: var(--ink); text-decoration: none; font: 500 .95rem/1.4 var(--num); }}
a:hover {{ background: #0f1a2c; color: var(--accent); }}
</style>
<div class="wrap">
  <header>
    <h1>VolleyVision</h1>
    <div class="sub">{len(stems)} clip{"" if len(stems) == 1 else "s"}</div>
  </header>
  <ul>
{rows}
  </ul>
</div>
"""


def main():
    WEB.mkdir(exist_ok=True)
    stems = sys.argv[1:] or sorted(p.parent.name for p in Path(paths.OUTPUT).glob("*/ball3d_view.html"))
    for stem in stems:
        src = Path(paths.OUTPUT) / stem / "ball3d_view.html"
        if not src.exists():
            print(f"skip {stem}: no output/{stem}/ball3d_view.html yet (python -m main <video> first)")
            continue
        shutil.copy(src, WEB / f"{stem}.html")
        print(f"{stem}.html")
    have = sorted(p.stem for p in WEB.glob("*.html") if p.stem != "index")
    (WEB / "index.html").write_text(_index_html(have))
    print(f"\n{len(have)} viewer(s) in web/. Deploy: cd web && vercel --prod")


if __name__ == "__main__":
    main()
