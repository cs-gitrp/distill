"""The tour that a stranger takes first has to work, from the first request to the deletion."""

import re
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "try_it.py"


def test_the_whole_tour_on_the_real_server():
    done = subprocess.run(
        [sys.executable, str(TOOL), "--story"], capture_output=True, text=True, encoding="utf-8", timeout=600
    )
    said = done.stdout
    assert done.returncode == 0, done.stderr[-2000:]
    assert "The app's own key: 401. The approver's key with another exam's card: 409." in said
    assert [int(s) for s in re.findall(r"^ +(\d+)% of the people", said, re.M)] == [1, 5, 25, 50, 100]
    assert "Why: answers " in said and "200 answered by the big model, 0 wrong" in said
    assert re.search(r"Records of user7 removed: [1-9]\d*\. Asked once more: 0\.", said)
