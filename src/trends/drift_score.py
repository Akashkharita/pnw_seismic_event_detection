"""Score the blind labeller-drift review (dashboard/drift_review) against the hidden key.

  python src/trends/drift_score.py <dir with answers/E01.json ...>
Out: data/trends/drift_review.txt / .json, /data/wsd01/ak287/trends/drift_review/scored.csv
"""
import os, sys, json, glob
import pandas as pd

R = "/data/wsd01/ak287/trends/drift_review"
TR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "trends")


def main(d):
    A = []
    for f in glob.glob(os.path.join(d, "answers", "*.json")):
        x = json.load(open(f)); x = x.get("data", x)
        A.append(dict(page=os.path.basename(f)[:-5], answer=x.get("answer"), note=x.get("note", "")))
    K = pd.read_csv(os.path.join(R, "key.csv")).merge(pd.DataFrame(A), on="page", how="left")
    K["model"] = K.label.where(K.label == "su", "eq/px")
    K.to_csv(os.path.join(R, "scored.csv"), index=False)
    T, out = [f"{K.answer.notna().sum()} of {len(K)} answered; answers: {K.answer.value_counts().to_dict()}"], {}
    T.append("\nper era and model label: counts of your answers")
    for (era, m), g in K.groupby(["era", "model"]):
        c = g.answer.value_counts().to_dict(); n = int(g.answer.isin(["su", "eq", "noise"]).sum())
        su = int((g.answer == "su").sum())
        out.setdefault(era, {})[m] = dict(n=len(g), counts=c, decided=n, su=su, su_share=round(su / n, 2) if n else None)
        T.append(f"  {era} model {m:5s} n={len(g)}: {c} -> su share of decided {out[era][m]['su_share']}")
    T.append("\nnotes:")
    T += [f"  {r.page} ({r.era}, model {r.label}, you {r.answer}): {r.note}" for r in K.itertuples() if isinstance(r.note, str) and r.note.strip()]
    open(os.path.join(TR, "drift_review.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "drift_review.json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    main(sys.argv[1])
