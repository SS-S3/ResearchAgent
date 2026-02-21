"""Tool modules for TechResearchAgent (ingestion, retrieval, memory, visualization).

This package is sometimes imported as ``tools`` (the test suite adds the
``techresearchagent`` path to ``sys.path``) and other times as
``techresearchagent.tools`` (when the app is run normally).  To keep the
module object unified, we register both names in ``sys.modules``.
"""

import sys

_mod = sys.modules.get(__name__)
if _mod is not None:
    # alias both forms to the same object
    sys.modules.setdefault("tools", _mod)
    sys.modules.setdefault("techresearchagent.tools", _mod)
