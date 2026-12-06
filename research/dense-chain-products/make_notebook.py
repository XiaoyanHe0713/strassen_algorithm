"""Bundle the exact experiment sources into a self-contained Colab notebook."""
import hashlib
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
names = ["chain_cases.py", "chain_algorithm.py", "accurate.py", "routes.py", "run_study.py"]
confirmation = "--confirm" in sys.argv
cap_audit = "--caps" in sys.argv
no_cap = "--no-cap" in sys.argv
tree_audit = "--trees" in sys.argv
if confirmation:
    names = ["chain_cases.py","chain_algorithm.py","accurate.py","smart_chain.py",
             "safe_chain.py","confirm_cases.py","confirm_gpu.py","confirm_design.md"]
if cap_audit:
    names = ["chain_cases.py","chain_algorithm.py","accurate.py","smart_chain.py",
             "safe_chain.py","confirm_cases.py","cap_audit.py"]
if no_cap:
    names = ["chain_cases.py","chain_algorithm.py","accurate.py","smart_chain.py",
             "safe_chain.py","confirm_cases.py","two_sided.py","direct_retry.py","no_cap_gpu.py"]
if tree_audit:
    names = ["chain_cases.py","chain_algorithm.py","accurate.py","smart_chain.py",
             "safe_chain.py","confirm_cases.py","tree_audit.py"]
sources = {name:(here/name).read_text(encoding="utf-8") for name in names}
manifest = {name:hashlib.sha256(code.encode()).hexdigest() for name,code in sources.items()}
setup = ["from pathlib import Path", "import hashlib, json, os, subprocess, sys",
         "from google.colab import files", "root=Path('/content/chain-gpu-study')", "root.mkdir(exist_ok=True)"]
for name,code in sources.items():
    setup.append(f"(root/{name!r}).write_bytes({code!r}.encode())")
setup.append(f"manifest={manifest!r}")
setup.append("assert all(hashlib.sha256((root/n).read_bytes()).hexdigest()==h for n,h in manifest.items())")
run = """subprocess.run([sys.executable,'-u','run_study.py','--rounds','3','--output','dense-chain-study.json'], cwd=root, check=True)
path=root/'dense-chain-study.json'
record=json.loads(path.read_text())
record['source_sha256']=manifest
path.write_text(json.dumps(record,indent=1,allow_nan=False))
print(record['device'],len(record['trials']),flush=True)
files.download(str(path))"""
if confirmation:
    run=run.replace("run_study.py","confirm_gpu.py").replace("'--rounds','3'","'--rounds','5'").replace("dense-chain-study.json","dense-chain-confirmation.json")
if cap_audit:
    run=run.replace("'run_study.py','--rounds','3','--output','dense-chain-study.json'","'cap_audit.py'").replace("dense-chain-study.json","dense-chain-cap-audit.json")
if no_cap:
    run=run.replace("'run_study.py','--rounds','3','--output','dense-chain-study.json'","'no_cap_gpu.py'").replace("dense-chain-study.json","dense-chain-no-cap.json")
if tree_audit:
    run=run.replace("'run_study.py','--rounds','3','--output','dense-chain-study.json'","'tree_audit.py'").replace("dense-chain-study.json","dense-chain-tree-audit.json")
cells=[dict(cell_type="markdown",metadata={},id="intro",source=["# Accuracy-controlled dense matrix chains on a GPU\n","Run all cells to generate and export paired measurements."])]
for i,code in enumerate(("\n".join(setup),run)):
    compile(code,f"cell{i}","exec")
    cells.append(dict(cell_type="code",metadata={},id=f"study-{i}",execution_count=None,outputs=[],source=code.splitlines(True)))
notebook=dict(cells=cells,metadata={"accelerator":"GPU","colab":{"name":"GPU dense-chain study"},"kernelspec":{"name":"python3","display_name":"Python 3"}},nbformat=4,nbformat_minor=5)
filename = "cap-check.ipynb" if cap_audit else ("gpu-confirm.ipynb" if confirmation else "gpu-study.ipynb")
if no_cap:
    filename = "gpu-no-cap.ipynb"
if tree_audit:
    filename = "gpu-trees.ipynb"
(here/filename).write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding="utf-8")
