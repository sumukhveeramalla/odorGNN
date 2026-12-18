"""Download the datasets used here into data/ (not redistributed with this repo; check each source's licence).

- curated_GS_LF_merged_4983.csv: GoodScents + Leffingwell merged and cleaned by the OpenPOM
  reimplementation of Lee et al. (2023); SMILES have stereo removed.
- pyrfume-data goodscents/*: raw GoodScents with PubChem isomeric SMILES (used for the chirality study).
- pyrfume-data keller_2016/*: Keller et al. 2016 ratings (the DREAM challenge data).
"""
import os
import urllib.request

OUT = os.path.join(os.path.dirname(__file__), "..", "data")
FILES = {
    "curated_GS_LF_merged_4983.csv": "https://raw.githubusercontent.com/BioMachineLearning/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv",
}
PYRFUME = "https://raw.githubusercontent.com/pyrfume/pyrfume-data/main/"
for src in ["goodscents/molecules.csv", "goodscents/stimuli.csv", "goodscents/behavior.csv",
            "keller_2016/molecules.csv", "keller_2016/stimuli.csv", "keller_2016/behavior.csv"]:
    FILES["raw/" + src.replace("keller_2016", "keller").replace("/", "_")] = PYRFUME + src

for name, url in FILES.items():
    path = os.path.join(OUT, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        continue
    print("downloading", name)
    urllib.request.urlretrieve(url, path)
print("done ->", os.path.abspath(OUT))
