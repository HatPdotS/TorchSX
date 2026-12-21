# Configuration file for the Sphinx documentation builder.
#
# Built with MyST Markdown and Furo for Read the Docs.

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# -- Project information -----------------------------------------------------

project = "TorchSX"
copyright = "2026, Hans Peter Seidel"
author = "Hans Peter Seidel"

_init_text = (ROOT / "torchsx" / "__init__.py").read_text(encoding="utf-8")
_m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', _init_text, re.MULTILINE)
release = _m.group(1) if _m else "0.3.0"
version = release

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_parser",
    "sphinx_copybutton",
    "sphinx.ext.mathjax",
]

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}

root_doc = "index"

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
]
myst_heading_anchors = 4
myst_dmath_allow_labels = True

mathjax3_config = {
    "tex": {
        "inlineMath": [["$", "$"], ["\\(", "\\)"]],
        "displayMath": [["$$", "$$"], ["\\[", "\\]"]],
    }
}

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

templates_path = ["_templates"]
exclude_patterns = ["_build", "scripts", "Thumbs.db", ".DS_Store"]

# -- Options for HTML output -------------------------------------------------

html_theme = "furo"
html_title = f"TorchSX {release}"

html_static_path = ["_static", "../assets"]
html_css_files = ["custom.css"]

html_theme_options = {
    "light_logo": "torchsx-banner-light.png",
    "dark_logo": "torchsx-banner-dark.png",
    "sidebar_hide_name": True,
    "navigation_with_keys": True,
    "source_repository": "https://github.com/HatPdotS/TorchSX/",
    "source_branch": "master",
    "source_directory": "docs/",
    "light_css_variables": {
        "color-brand-primary": "#c9260d",
        "color-brand-content": "#c9260d",
    },
    "dark_css_variables": {
        "color-brand-primary": "#f2553a",
        "color-brand-content": "#f2553a",
    },
}
