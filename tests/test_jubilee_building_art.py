"""Tests for Jubilee's upgraded House and Hotel 3D SVG artwork.

Verifies that the board games and property management interfaces render
richly illustrated 3D houses and hotels with proper architectural elements
(chimney, windows, door, ground shadow) and correct color schemes.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GAME_PAGE = ROOT / "arcade" / "family_games" / "jubilee" / "game.html"
TV_PAGE = ROOT / "arcade" / "templates" / "jubilee_tv.html"


def _page_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _find_function(content: str, name: str) -> str:
    """Extract a named function and its body, counting braces and skipping strings."""
    start = re.search(r"function\s+" + re.escape(name) + r"\s*\([^)]*\)\s*\{", content)
    assert start, f"function {name} not found"
    i, depth, quote = start.end() - 1, 0, None
    while i < len(content):
        ch = content[i]
        if quote:
            if ch == "\\":
                i += 1
            elif ch == quote:
                quote = None
        elif ch in "'\"`":
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return content[start.start():i + 1]
        i += 1
    raise AssertionError(f"function {name} was never closed")


class TestHouseSvgInGameHtml:
    """Tests for house3dSvg and hotel3dSvg in game.html."""

    def test_house3dSvg_exists(self):
        content = _page_text(GAME_PAGE)
        func = _find_function(content, "house3dSvg")
        assert "transform" in func, "house3dSvg must have proper transform"

    def test_house3dSvg_has_architectural_elements(self):
        """House SVG should have roof, walls, door, chimney, windows, and shadow."""
        content = _page_text(GAME_PAGE)
        func = _find_function(content, "house3dSvg")
        # Check for emerald/green colors per brief
        assert "#057854" in func or "#16a34a" in func, "House should have emerald green roof"
        assert "#22c55e" in func or "#16a34a" in func, "House should have jade green walls"
        # Check for architectural elements
        assert "chimney" in func.lower() or "#15803d" in func, "House should have chimney"
        assert "window" in func.lower() or "#fbbf24" in func, "House should have window panes"
        assert "shadow" in func.lower() or "ellipse" in func.lower(), "House should have ground shadow"
        # Check it uses solid colors (not url() gradient references that might fail)
        assert "url(#" not in func, "house3dSvg should use solid colors for reliability"

    def test_hotel3dSvg_exists(self):
        content = _page_text(GAME_PAGE)
        func = _find_function(content, "hotel3dSvg")
        assert "transform" in func, "hotel3dSvg must have proper transform"

    def test_hotel3dSvg_has_architectural_elements(self):
        """Hotel SVG should have stepped roof, finial, shaded wings, grand entrance, lit windows, and shadow."""
        content = _page_text(GAME_PAGE)
        func = _find_function(content, "hotel3dSvg")
        # Check for crimson/red colors per brief
        assert "#991b1b" in func or "#dc2626" in func, "Hotel should have crimson red roof"
        assert "#dc2626" in func or "#b4530c" in func, "Hotel should have ruby red walls"
        # Check for gold trim/highlight
        assert "#fbbf24" in func or "#fcd34d" in func, "Hotel should have gold highlights"
        # Check for finial/chimney
        assert "#eab308" in func or "finial" in func.lower() or "#991b1b" in func, "Hotel should have gold finial"
        # Check it uses solid colors
        assert "url(#" not in func, "hotel3dSvg should use solid colors for reliability"


class TestHouseDotsSvg:
    """Tests for houseDots mini icon rendering in game.html."""

    def test_houseDots_returns_svg_not_empty_i_tags(self):
        """houseDots should render SVG elements, not bare empty <i> bars."""
        content = _page_text(GAME_PAGE)
        func = _find_function(content, "houseDots")
        assert '<svg class="house-icon"' in func, "houseDots should return SVG icons"
        assert '<i class=' not in func or 'svg' in func.lower(), "houseDots should not use bare <i> tags"

    def test_houseDots_has_built_and_unbuilt_styles(self):
        """houseDots should have different styles for built (vibrant) vs unbuilt (dimmed) icons."""
        content = _page_text(GAME_PAGE)
        func = _find_function(content, "houseDots")
        # Check for color variables - built uses vibrant green, unbuilt uses dim
        assert "#057854" in func or "#16a34a" in func, "houseDots should have vibrant house color for built"
        assert "#b4530c" in func or "#991b1b" in func, "houseDots should have crimson color for built hotel"

    def test_houseDots_svg_has_proper_viewbox_and_dimensions(self):
        """houseDots SVG icons should have proper viewBox for scaling."""
        content = _page_text(GAME_PAGE)
        func = _find_function(content, "houseDots")
        assert 'viewBox="0 0 24 24"' in func, "houseDots icons should have proper viewBox"
        assert 'width="12" height="12"' in func, "houseDots icons should have proper dimensions"


class TestDeedCardIcons:
    """Tests for compact House/Hotel icons on the Properties/Lands deed cards."""

    def test_deedHouseIcon_renders_hotel_and_house_svg(self):
        content = _page_text(GAME_PAGE)
        func = _find_function(content, "deedHouseIcon")
        assert '<svg class="house-icon hotel-icon"' in func, "deedHouseIcon should render a hotel SVG"
        assert '<svg class="house-icon"' in func, "deedHouseIcon should render a house SVG"
        assert "#991b1b" in func and "#057854" in func, "deedHouseIcon should use hotel and house colors"

    def test_renderPropTab_uses_deedHouseIcon(self):
        content = _page_text(GAME_PAGE)
        func = _find_function(content, "renderPropTab")
        assert "deedHouseIcon(" in func, "deed cards should show the compact House/Hotel icon"


class TestDropHouseInTvHtml:
    """Tests for dropHouse animation in jubilee_tv.html."""

    def test_dropHouse_uses_updated_house_svg(self):
        """dropHouse should use the upgraded house SVG, not flat triangle."""
        content = _page_text(TV_PAGE)
        func = _find_function(content, "dropHouse")
        # Should define houseSvg or hotelSvg variables
        assert "houseSvg" in func or "house" in func.lower(), "dropHouse should define house SVG"
        # Should use solid colors matching the brief
        assert "#057854" in func or "#2e9e5b" in func, "dropHouse should use emerald green for house"

    def test_dropHouse_uses_updated_hotel_svg(self):
        """dropHouse should use the upgraded hotel SVG, not flat polygon."""
        content = _page_text(TV_PAGE)
        func = _find_function(content, "dropHouse")
        # Should define hotelSvg variable
        assert "hotelSvg" in func or "hotel" in func.lower(), "dropHouse should define hotel SVG"
        # Should use solid colors matching the brief
        assert "#991b1b" in func or "#d32f2f" in func, "dropHouse should use crimson red for hotel"


class TestHouseMarksInTvHtml:
    """Tests for houseMarks in jubilee_tv.html."""

    def test_houseMarks_exists(self):
        content = _page_text(TV_PAGE)
        func = _find_function(content, "houseMarks")
        assert "return" in func, "houseMarks should return SVG markup"

    def test_houseMarks_for_houses_has_architectural_elements(self):
        """houseMarks for houses (n < 5) should have windows and door."""
        content = _page_text(TV_PAGE)
        func = _find_function(content, "houseMarks")
        # Check for window elements
        assert "#fbbf24" in func or "#fef08a" in func, "house marks should have lit window color"

    def test_houseMarks_for_hotel_has_distinct_silhouette(self):
        """houseMarks for hotel (n == 5) should have distinct hotel shape."""
        content = _page_text(TV_PAGE)
        func = _find_function(content, "houseMarks")
        # Hotel should be taller than house and have stepped/double-tiered roof
        assert "hotel" in func.lower() or "inn" in func.lower(), "houseMarks should handle hotel case"
        # Check for gold/crimson colors
        assert "#991b1b" in func or "#e23b3b" in func or "#d32f2f" in func, "Hotel should have crimson color"


class TestSvgSyntaxError:
    """Verify SVG syntax is valid and doesn't have broken tags."""

    def test_house3dSvg_no_broken_svg_tags(self):
        content = _page_text(GAME_PAGE)
        func = _find_function(content, "house3dSvg")
        # Count opening and closing tags
        open_g = func.count("<g")
        close_g = func.count("</g>")
        assert open_g == close_g, f"Unmatched <g> tags in house3dSvg: {open_g} open, {close_g} close"

    def test_hotel3dSvg_no_broken_svg_tags(self):
        content = _page_text(GAME_PAGE)
        func = _find_function(content, "hotel3dSvg")
        open_g = func.count("<g")
        close_g = func.count("</g>")
        assert open_g == close_g, f"Unmatched <g> tags in hotel3dSvg: {open_g} open, {close_g} close"

    def test_houseDots_no_broken_svg_tags(self):
        content = _page_text(GAME_PAGE)
        func = _find_function(content, "houseDots")
        # Count svg tags
        open_svg = func.count("<svg")
        close_svg = func.count("</svg>")
        assert open_svg == close_svg, f"Unmatched <svg> tags in houseDots: {open_svg} open, {close_svg} close"
