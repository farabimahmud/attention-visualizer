"""Build script: generates a fully static site for GitHub Pages (or any static host).

Produces a dist/ directory containing:
  - index.html (with static asset paths)
  - static/app.js, static/styles.css
  - api/attention/<variant>.json (pre-computed step data)
  - docs/ (screenshots for README)
"""

import json
import os
import shutil

from visualizers.i18n import merge_translations, UI_TRANSLATIONS, CITATIONS
from visualizers.parallelism import generate_parallelisms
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

    # Generate API JSON files (into both dist/ and repo root api/ for branch-based GitHub Pages)
    api_dir = os.path.join(DIST, "api", "attention")
    root_api_dir = os.path.join("api", "attention")
    os.makedirs(api_dir, exist_ok=True)
    os.makedirs(root_api_dir, exist_ok=True)

    for variant, cls in VISUALIZERS.items():
        vis = cls()
        steps = merge_translations(variant, vis.generate_steps())
        parallelisms = generate_parallelisms(variant)
        data = {
            "steps": steps,
            "parallelisms": parallelisms["modes"],
            "parallelism_overview": parallelisms["overview"],
            "parallelism_citations": parallelisms["citations"],
            "ui_bn": UI_TRANSLATIONS,
            "citations": CITATIONS.get(variant, []),
        }
        payload = json.dumps(data)
        with open(os.path.join(api_dir, f"{variant}.json"), "w") as f:
            f.write(payload)
        with open(os.path.join(root_api_dir, f"{variant}.json"), "w") as f:
            f.write(payload)
        par_count = len(parallelisms["modes"])
        print(f"  ✓ {variant} ({len(steps)} steps + {par_count} parallelisms)")

    # Generate index.html from template (replace Jinja url_for with static paths)
    with open("templates/index.html", "r") as f:
        html = f.read()

    html = html.replace("{{ url_for('static', filename='styles.css') }}", "static/styles.css")
    html = html.replace("{{ url_for('static', filename='app.js') }}", "static/app.js")

    with open(os.path.join(DIST, "index.html"), "w") as f:
        f.write(html)
    with open("index.html", "w") as f:
        f.write(html)

    # Disable Jekyll processing on GitHub Pages (prevents README.md fallback)
    with open(os.path.join(DIST, ".nojekyll"), "w") as f:
        f.write("")
    with open(".nojekyll", "w") as f:
        f.write("")

    print(f"\n✅ Static site built in {DIST}/ and repo root ({len(VISUALIZERS)} variants)")


if __name__ == "__main__":
    main()

