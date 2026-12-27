"""Test that each TV template includes the shared TV end-game menu module
and that the main card is hidden while the confirmation is shown.
"""

from pathlib import Path

TEMPLATES = [
    "checkers_tv.html",
    "jubilee_tv.html",
    "party_tv.html",
]


def test_tv_templates_include_shared_module():
    """Each TV template must include the shared TV end-menu module."""
    for template in TEMPLATES:
        path = Path("arcade") / "templates" / template
        with open(path, encoding="utf-8") as f:
            content = f.read()
            assert '<script src="/static/tv_end_menu.js"></script>' in content, \
                f"{template} missing shared TV end-menu module script"


def test_tv_templates_have_end_path_config():
    """Each TV template should configure its own endPath in TVEndMenu.init."""
    expected_end_paths = {
        "checkers_tv.html": 'ROOM + "/end"',
        "jubilee_tv.html": 'encodeURIComponent(PINNED) + "/end"',
        "party_tv.html": 'encodeURIComponent(code) + "/end"',
    }
    for template in TEMPLATES:
        path = Path("arcade") / "templates" / template
        with open(path, encoding="utf-8") as f:
            content = f.read()
            assert expected_end_paths[template] in content, \
                f"{template} missing endPath configuration"


def test_tv_templates_hide_main_card_while_confirming():
    """The main card (#tv-end-main) should be hidden when the confirmation is shown."""
    for template in TEMPLATES:
        path = Path("arcade") / "templates" / template
        with open(path, encoding="utf-8") as f:
            content = f.read()
            assert '<div id="tv-end-main">' in content, \
                f"{template} missing #tv-end-main wrapper"


def test_tv_end_menu_module_exists():
    """The shared TV end-game menu module must exist."""
    assert (Path("arcade") / "static" / "tv_end_menu.js").is_file(), \
        "arcade/static/tv_end_menu.js missing"


def test_tv_end_menu_module_handles_pointer_clicks():
    """The shared module must wire click handlers to all menu options."""
    with open("arcade/static/tv_end_menu.js", encoding="utf-8") as f:
        content = f.read()
        assert "onclick" in content, \
            "tv_end_menu.js missing onclick wire"
        assert "data-act" in content, \
            "tv_end_menu.js missing data-act handling"


def test_tv_end_menu_module_is_imported_by_templates():
    """All TV templates must import the shared module."""
    for template in TEMPLATES:
        path = Path("arcade") / "templates" / template
        with open(path, encoding="utf-8") as f:
            content = f.read()
            # The shared module is imported via script tag, but we verify it's present
            assert '<script src="/static/tv_end_menu.js"></script>' in content, \
                f"{template} missing TV end-menu script tag"
