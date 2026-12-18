"""Blind review page for the v3 / v13 disagreements (index.html = template.html + data; src/trends/small_review.py
picks the events). Only the page codes and figures go into the page; the key (era, group, model labels) stays in
/data/wsd01/ak287/trends/small_review/key.csv.

  ~/miniconda3/envs/surface/bin/python dashboard/small_review/build.py
"""
import os, json, base64
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = "/data/wsd01/ak287/trends/small_review"


def main():
    K = pd.read_csv(os.path.join(R, "key.csv"))
    ev = [dict(code=r.page, img="data:image/jpeg;base64," + base64.b64encode(open(os.path.join(R, "fig", r.code + ".jpg"), "rb").read()).decode())
          for r in K.itertuples()]
    h = open(os.path.join(HERE, "template.html")).read().replace("/*__DATA__*/null", json.dumps(ev))
    open(os.path.join(HERE, "index.html"), "w").write(h)
    print(len(ev), "events,", round(len(h) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
