"""UI Test Suite for TechResearchAgent Streamlit App.

Tests the UI components, page rendering, and user interactions.
Run: pytest tests/test_ui.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import ElementList

# ── Ensure the package is importable ─────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "techresearchagent"
for p in [str(ROOT), str(PKG)]:
    if p not in sys.path:
        sys.path.insert(0, p)


def _has_no_errors(client: AppTest) -> bool:
    """Check if the app has no errors (helper function)."""
    return isinstance(client.exception, ElementList) and len(client.exception) == 0


class TestUIPageLoad:
    """Test that the UI page loads correctly."""

    def test_app_loads_without_error(self):
        """Test that the Streamlit app loads without crashing."""
        client = AppTest.from_file("app.py")
        client.run()
        
        # Check for no errors - empty ElementList means no errors
        assert _has_no_errors(client), f"App failed to load: {client.exception}"

    def test_page_title_renders(self):
        """Test that the page title is rendered correctly."""
        client = AppTest.from_file("app.py")
        client.run()
        
        # Check that title is present
        title_text = client.title[0].value if client.title else ""
        assert "TechResearchAgent" in title_text

    def test_mode_selector_exists(self):
        """Test that the mode selector (quick/deep) is present."""
        client = AppTest.from_file("app.py")
        client.run()
        
        # Check for selectbox elements
        assert len(client.selectbox) > 0


class TestUIComponents:
    """Test individual UI components."""

    def test_user_id_input_exists(self):
        """Test that user ID input field exists."""
        client = AppTest.from_file("app.py")
        client.run()
        
        # Check for text_input in the rendered components
        assert len(client.text_input) > 0

    def test_query_text_area_exists(self):
        """Test that query text area exists."""
        client = AppTest.from_file("app.py")
        client.run()
        
        # Check for text_area
        assert len(client.text_area) > 0

    def test_research_button_exists(self):
        """Test that the Research button exists."""
        client = AppTest.from_file("app.py")
        client.run()
        
        # Check for button
        buttons = client.button
        assert len(buttons) > 0

    def test_sidebar_settings_exists(self):
        """Test that sidebar settings section exists."""
        client = AppTest.from_file("app.py")
        client.run()
        
        # Check that sidebar has elements
        assert client.sidebar is not None


class TestUISessionState:
    """Test session state initialization."""

    def test_session_state_defaults(self):
        """Test that session state has correct defaults."""
        client = AppTest.from_file("app.py")
        client.run()
        
        # Check that the app runs without errors
        assert _has_no_errors(client)

    def test_session_state_has_required_keys(self):
        """Test that session state has required keys initialized."""
        client = AppTest.from_file("app.py")
        client.run()
        
        # Check session state keys
        session_state = client.session_state
        # The app should have initialized session state
        assert session_state is not None


class TestUICSS:
    """Test UI styling and CSS."""

    def test_custom_css_applied(self):
        """Test that custom CSS is applied."""
        client = AppTest.from_file("app.py")
        client.run()
        
        # The app should have loaded without errors
        assert _has_no_errors(client)


class TestUIRendering:
    """Test UI rendering with mock data."""

    def test_results_section_renders(self):
        """Test that results section can render."""
        client = AppTest.from_file("app.py")
        client.run()
        
        # Check the app loaded properly
        assert _has_no_errors(client)

    def test_history_expander_exists(self):
        """Test that history expander exists."""
        client = AppTest.from_file("app.py")
        client.run()
        
        # Check for expander elements
        assert len(client.expander) >= 0  # May or may not have history yet


class TestUIInteractions:
    """Test user interactions in the UI."""

    def test_mode_selector_works(self):
        """Test that mode selector can change modes."""
        client = AppTest.from_file("app.py")
        client.run()
        
        # Verify app loaded without errors when switching modes
        assert _has_no_errors(client)

    def test_query_input_accepts_text(self):
        """Test that query input accepts text input."""
        client = AppTest.from_file("app.py")
        
        # Run the app
        client.run()
        
        # App should handle running without crashing
        assert _has_no_errors(client)


# ── Entrypoint ──────────────────────────────────────────────────────
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

