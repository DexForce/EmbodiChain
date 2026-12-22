# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Keep the tutorial indexes' section boundaries in the book theme sidebar."""

from __future__ import annotations

from functools import partial
from itertools import groupby
from typing import TYPE_CHECKING, Any

from docutils import nodes
from sphinx import addnodes

if TYPE_CHECKING:
    from sphinx.application import Sphinx
    from sphinx.builders import Builder

__all__ = ["setup"]

# Module index -> lesson docname -> heading of its top-level section.
_Groups = dict[str, dict[str, str]]


def _collect(groups: _Groups, app: Sphinx, builder: Builder) -> None:
    """Read the small set of module indexes once, before parallel HTML writes."""
    groups.clear()
    if builder.format != "html":
        return
    for module in app.env.toctree_includes.get("tutorial/index", ()):
        root = app.env.get_doctree(module).next_node(nodes.section)
        if root is None:
            continue
        lessons = {}
        for section in root.children:
            if isinstance(section, nodes.section):
                heading = section[0].astext()
                for tree in section.findall(addnodes.toctree):
                    for lesson in tree["includefiles"]:
                        lessons[lesson] = heading
        if len(set(lessons.values())) > 1:
            groups[module] = lessons


def _sidebar(
    groups: _Groups,
    app: Sphinx,
    pagename: str,
    templatename: str,
    context: dict[str, Any],
    doctree: nodes.document | None,
) -> None:
    """Split the theme's flat lists without changing its links or active branches."""
    generate = context.get("generate_toctree_html")
    if not groups or generate is None:
        return
    pathto = context["pathto"]

    def render(kind: str, startdepth: int = 1, **options: Any) -> Any:
        nav = generate(kind=kind, startdepth=startdepth, **options)
        if kind != "sidebar" or startdepth != 0 or isinstance(nav, str):
            return nav

        # sphinx-book-theme returns a BeautifulSoup tree. Match Sphinx's
        # page-relative URLs, including "#" for the currently selected lesson.
        for module, lessons in groups.items():
            link = nav.find("a", href=pathto(module))
            listing = link.parent.find("ul") if link else None
            if not listing or listing.has_attr("aria-label"):
                continue
            headings = {pathto(doc): title for doc, title in lessons.items()}
            items = listing.find_all("li", recursive=False)

            def heading(item: Any) -> str | None:
                return headings.get(item.a.get("href")) if item.a else None

            # Leave partial trees and unknown theme markup intact.
            if not items or not all(map(heading, items)):
                continue
            for label, children in groupby(items, key=heading):
                caption = nav.new_tag(
                    "span",
                    attrs={"class": "tutorial-group-title", "aria-hidden": "true"},
                )
                caption.string = label
                listing.insert_before(caption)
                section = nav.new_tag("ul", attrs={"aria-label": label})
                listing.insert_before(section)
                for item in children:
                    if "current" in item.get("class", ()):
                        section["class"] = "current"
                    section.append(item.extract())
            listing.decompose()

        return nav

    context["generate_toctree_html"] = render


def setup(app: Sphinx) -> dict[str, bool]:
    """Group lessons after the book theme has prepared its navigation helpers."""
    groups: _Groups = {}
    app.connect("write-started", partial(_collect, groups))
    app.connect("html-page-context", partial(_sidebar, groups), priority=800)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
