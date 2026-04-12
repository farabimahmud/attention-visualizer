"""Build script for Netlify: generates a fully static site.

Produces a dist/ directory containing:
  - index.html (with static asset paths)
  - static/app.js, static/styles.css
  - api/attention/<variant>.json (pre-computed step data)
  - docs/ (screenshots for README)
  - _redirects (Netlify rewrite rules)
"""

import json
import os
import shutil

from visualizers import (
    BidirectionalSelfAttention,
    CausalSelfAttention,
    CrossAttention,
    DeepSeekMLA,
    DeltaNet,
    FlashAttention,
    GroupedQueryAttention,
    MultiHeadAttention,
    MultiQueryAttention,
    WindowedAttention,
)

VISUALIZERS = {
    "self_bidirectional": BidirectionalSelfAttention,
    "self_causal": CausalSelfAttention,
    "cross": CrossAttention,
    "multi_head": MultiHeadAttention,
    "windowed": WindowedAttention,
    "multi_query": MultiQueryAttention,
    "grouped_query": GroupedQueryAttention,
    "flash_attention": FlashAttention,
    "deepseek_mla": DeepSeekMLA,
    "delta_net": DeltaNet,
}

DIST = "dist"


def main():
    # Clean previous build
    if os.path.exists(DIST):
        shutil.rmtree(DIST)

    # Copy static assets
    shutil.copytree("static", os.path.join(DIST, "static"))

    # Copy docs (README screenshots)
    if os.path.exists("docs"):
        shutil.copytree("docs", os.path.join(DIST, "docs"))

    # Generate API JSON files
    api_dir = os.path.join(DIST, "api", "attention")
    os.makedirs(api_dir, exist_ok=True)

    for variant, cls in VISUALIZERS.items():
        vis = cls()
        data = {"steps": vis.generate_steps()}
        with open(os.path.join(api_dir, f"{variant}.json"), "w") as f:
            json.dump(data, f)
        print(f"  ✓ {variant} ({len(data['steps'])} steps)")

    # Generate index.html from template (replace Jinja url_for with static paths)
    with open("templates/index.html", "r") as f:
        html = f.read()

    html = html.replace("{{ url_for('static', filename='styles.css') }}", "static/styles.css")
    html = html.replace("{{ url_for('static', filename='app.js') }}", "static/app.js")

    with open(os.path.join(DIST, "index.html"), "w") as f:
        f.write(html)

    # Netlify _redirects: rewrite /api/attention/<variant> → /api/attention/<variant>.json
    with open(os.path.join(DIST, "_redirects"), "w") as f:
        f.write("/api/attention/:variant  /api/attention/:variant.json  200\n")

    print(f"\n✅ Static site built in {DIST}/ ({len(VISUALIZERS)} variants)")


if __name__ == "__main__":
    main()
