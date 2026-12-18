"""Download public CSVs and require the frozen content digests."""
import subprocess
from .forecast_data import REAL,DEST,digest
import json

def main():
    items=json.loads((DEST/"manifests/real_sources.json").read_text())
    REAL.mkdir(exist_ok=True,parents=True)
    for item in items:
        path=REAL/(item["dataset"]+".csv")
        if not path.exists():
            temp=path.with_suffix(".part")
            subprocess.run(["curl","-fsSL","--retry","3",item["url"],"-o",str(temp)],check=True)
            assert digest(temp)==item["file_sha256"]
            temp.rename(path)
        assert digest(path)==item["file_sha256"],path
        print(item["dataset"],"verified")

if __name__=="__main__":
    main()
