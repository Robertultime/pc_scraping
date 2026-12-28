import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from pc_scraping import db, scoring, webapp


def _offer(i, price, **extra):
    return {"Name": f"Asus Test {i}", "Price": price, "Seller": "Shop", "PC_url": f"https://shop.example/{i}",
            "CPU": "Intel Core i5-13420H", "GPU": "Nvidia RTX 5060", "RAM": "16 Go", "Memory": "512 Go (SSD)",
            "Screen": None, "Res": None, "OS": None, "Wifi": None, "Img_url": None, **extra}


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "test.sqlite"
    db.save_laptops(pd.DataFrame([_offer(1, 1000), _offer(2, 500)]), "s", "2026-01-01", path)
    db.save_laptops(pd.DataFrame([_offer(1, 1000), _offer(2, 500)]), "s", "2026-01-05", path)
    db.save_laptops(pd.DataFrame([_offer(1, 800), _offer(2, 500, Name="</script><b>x")]), "s", "2026-01-06", path)
    return path


def test_export_has_price_changes_and_drops(path):
    data = webapp.export_data(path)
    first, second = sorted(data["laptops"], key=lambda l: l["id"])
    assert data["updated"] == "2026-01-06"
    assert first["history"] == [["2026-01-01", 1000], ["2026-01-06", 800]]
    assert first["drop"] == {"high": 1000, "on": "2026-01-06", "prev": "2026-01-05"}
    assert "history" not in second and "drop" not in second
    assert second["since"] == "2026-01-01"
    assert first["ram"] == 16 and len(first["notes"]) == len(scoring.DEFAULT_WEIGHTS)


def test_another_shop_at_the_same_price_is_not_a_change(path):
    db.save_laptops(pd.DataFrame([_offer(1, 800), _offer(2, 500, Seller="Other")]), "s", "2026-01-07", path)
    second = max(webapp.export_data(path)["laptops"], key=lambda l: l["id"])
    assert "history" not in second and second["since"] == "2026-01-01" and second["seller"] == "Other"


def test_build_writes_one_self_contained_page(path, tmp_path):
    page = webapp.build(tmp_path / "site", path).read_text(encoding="utf-8")
    assert 'src="logic.js"' not in page
    raw = page.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    names = [l["name"] for l in json.loads(raw)["laptops"]]
    assert "</script><b>x" in names  # a hostile name stays data


def test_empty_database_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError):
        webapp.export_data(tmp_path / "empty.sqlite")


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
@pytest.mark.parametrize("n", [3, 400])
def test_browser_scores_match_python(n):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.random((n, len(scoring.DEFAULT_WEIGHTS))), columns=list(scoring.DEFAULT_WEIGHTS))
    df["Price"] = rng.choice([399, 499, 799.99, 999, 1499, 2500, 4000], n) + rng.integers(0, 3, n)
    expected = scoring.final_score(df)
    laptops = [{"price": p, "notes": row} for p, row in zip(df["Price"], df[list(scoring.DEFAULT_WEIGHTS)].values.tolist())]
    script = ("const L=require(process.argv[1]);const d=JSON.parse(require('fs').readFileSync(0));"
              "L.rate(d.laptops,L.KEYS.map(k=>d.weights[k]));"
              "console.log(JSON.stringify([L.KEYS,d.laptops.map(l=>[l.score,l.value])]))")
    out = subprocess.run(["node", "-e", script, str(webapp.WEB_DIR / "logic.js")], capture_output=True, text=True, check=True,
                         input=json.dumps({"laptops": laptops, "weights": scoring.DEFAULT_WEIGHTS})).stdout
    keys, result = json.loads(out)
    assert keys == list(scoring.DEFAULT_WEIGHTS)
    np.testing.assert_allclose(result, expected[["Note_Finale", "Note_diff"]].to_numpy(), atol=1e-9)
