"""Check local links in the public guides, including relative section links."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

GUIDES = [Path("README.md"), Path("CONTRIBUTING.md")]
for folder in ("docs", "examples", "experiments", "results"):
    GUIDES.extend(sorted(Path(folder).rglob("*.md")))


def heading_ids(document: Path) -> set[str]:
    headings = re.findall(r"^#{1,6} (.+)$", document.read_text(encoding="utf-8"), re.MULTILINE)
    return {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in headings}


@pytest.mark.parametrize("guide", GUIDES, ids=str)
def test_local_links(guide):
    markdown = guide.read_text(encoding="utf-8")
    for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", markdown):
        url = urlsplit(link)
        if url.scheme or url.netloc:
            continue
        target = guide.parent / unquote(url.path) if url.path else guide
        assert target.exists(), link
        if url.fragment:
            if target.is_dir():
                target = target / "README.md"
            assert unquote(url.fragment) in heading_ids(target), link
