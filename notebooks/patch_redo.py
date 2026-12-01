import json, re
p = "run_all.ipynb"
nb = json.load(open(p))
cells, n = [], 0
for c in nb["cells"]:
    s = "".join(c["source"])
    if "from google.colab import runtime" in s:
        n += 1; continue
    s2 = s.replace("from google.colab import drive\ndrive.mount('/content/drive')\n", "")
    s2 = s2.replace('ROOT = "/content/drive/MyDrive/Jenifer code 2026"', 'ROOT = "/workspace/molfrag"')
    s2 = re.sub(r'CSVS = \{"BBBP".*?\}\n', 'CSVS = {}\n', s2)
    s2 = re.sub(r'    from google\.colab import userdata\n    try:\n.*?\n    except Exception as e:\n.*?\n',
                '    os.environ["HF_TOKEN"] = open("/workspace/molfrag-interp/notebooks/hf_token.txt").read().strip()\n', s2, flags=re.S)
    s2 = s2.replace('tmp = f"/content/export_{stamp}"', 'tmp = f"/tmp/export_{stamp}"')
    s2 = re.sub(r'MODES *= *\[[^\]]*\]', 'MODES      = ["strip", "ions"]', s2)
    s2 = re.sub(r'DATASETS *= *\[[^\]]*\]', 'DATASETS   = ["BBBP", "BACE", "ESOL", "CLINTOX"]', s2)
    s2 = re.sub(r'RUN_QA *= *True', 'RUN_QA     = False', s2)
    if s2 != s:
        n += 1
        L = s2.split("\n"); c["source"] = [l + "\n" for l in L[:-1]] + [L[-1]]
    cells.append(c)
nb["cells"] = cells
json.dump(nb, open(p, "w"), indent=1)
print(f"patched {n} cells")
