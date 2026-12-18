"""Assemble the interview dashboard: template.html + data.json (build_data.py) -> index.html.
    python3 dashboard/interview/build.py
"""
import os
H = os.path.dirname(os.path.abspath(__file__))
d = open(os.path.join(H, "data.json")).read().replace("<", "\\u003c")
open(os.path.join(H, "index.html"), "w").write(open(os.path.join(H, "template.html")).read().replace("__DATA__", d))
print("wrote index.html", os.path.getsize(os.path.join(H, "index.html")) // 1024, "KB")
