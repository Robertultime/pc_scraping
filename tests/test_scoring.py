import numpy as np
import pandas as pd

from pc_scraping import scoring


def _laptop(name, price, cpu, gpu, ram="16 Go DDR5 - 5600 MHz", mem="512 Go (SSD)"):
    return {"Name": name, "Price": price, "CPU": cpu, "GPU": gpu, "RAM": ram, "Memory": mem,
            "Res": "Résolution Full HD 1920 x 1080 pixels", "Screen": 'Écran 15.6" LCD - IPS 144 Hz',
            "OS": "Windows 11", "Wifi": "Wi-Fi 6", "Seller": "Shop", "PC_url": f"https://x/{name}", "Img_url": None}


CPU = pd.DataFrame({"Name": ["Intel Core i5-13420H", "AMD Ryzen 7 7840HS"], "Note": [20000, 29000]})
GPU = pd.DataFrame({"Name": ["GeForce RTX 4060 Laptop GPU", "GeForce RTX 4090 Laptop GPU", "Intel Graphics"],
                    "Note": [16000, 30000, 2500]})
CPU_ST = pd.DataFrame({"Name": ["Intel Core i5-13420H", "AMD Ryzen 7 7840HS"], "Note": [3500, 3900]})
# Notebookcheck knows the integrated GPU that PassMark does not.
NBC_GPU = pd.DataFrame({"Name": ["NVIDIA GeForce RTX 4060 Laptop GPU", "NVIDIA GeForce RTX 4090 Laptop GPU", "Mystery GPU 9000"],
                        "Note": [10500, 20000, 3000]})
BENCHES = {"passmark_cpu": CPU, "passmark_gpu": GPU, "passmark_cpu_single": CPU_ST}


def _scored(**kw):
    laptops = pd.DataFrame([
        _laptop("cheap-igpu", 500, "Intel Core i5-13420H (8 coeurs x 4.60 GHz)", "Intel Intel Graphics"),
        _laptop("mid-4060", 1000, "Intel Core i5-13420H (8 coeurs x 4.60 GHz)", "Nvidia GeForce RTX 4060 (Mobile) (8 Go)"),
        _laptop("mid-4060-amd", 1100, "AMD Ryzen 7 7840HS (8 coeurs x 5.10 GHz)", "Nvidia GeForce RTX 4060 (Mobile) (8 Go)"),
        _laptop("top-4090", 3500, "AMD Ryzen 7 7840HS (8 coeurs x 5.10 GHz)", "Nvidia GeForce RTX 4090 (Mobile) (16 Go)"),
        _laptop("unknown-gpu", 900, "AMD Ryzen 7 7840HS (8 coeurs x 5.10 GHz)", "Mystery GPU 9000"),
        _laptop("dup-offer", 1200, "Intel Core i5-13420H (8 coeurs x 4.60 GHz)", "Nvidia GeForce RTX 4060 (Mobile) (8 Go)"),
    ])
    laptops.loc[5, "PC_url"] = "https://x/mid-4060"  # same model, more expensive shop
    benches = {**BENCHES, **kw.pop("benches", {})}
    return scoring.score(laptops, benches, **kw)


def test_keeps_unmatched_laptops_with_lower_confidence():
    df = _scored()
    row = df.set_index("Name").loc["unknown-gpu"]
    assert row["Confidence"] == 0.5
    assert np.isfinite(row["Note_Finale"])


def test_duplicate_offers_keep_cheapest():
    df = _scored()
    assert (df["PC_url"] == "https://x/mid-4060").sum() == 1
    assert df.set_index("PC_url").loc["https://x/mid-4060", "Price"] == 1000


def test_scores_are_bounded_and_ordered():
    df = _scored().set_index("Name")
    for col in scoring.DEFAULT_WEIGHTS:
        assert df[col].between(0, 1).all(), col
    assert df.loc["top-4090", "Note_GPU"] > df.loc["mid-4060", "Note_GPU"] > df.loc["cheap-igpu", "Note_GPU"]
    assert df.loc["mid-4060-amd", "Note_CPU_ST"] > df.loc["mid-4060", "Note_CPU_ST"]


def test_weights_change_the_ranking():
    gpu_only = _scored(weights={"Note_GPU": 1}).set_index("Name")["Note_Finale"]
    assert gpu_only["top-4090"] == gpu_only.max()


def test_log_scale_resists_outliers():
    values = pd.Series([1000, 2000, 4000, 8000, 1_000_000])
    scaled = scoring.log_scale(values, 0.0, 0.75)
    assert scaled.iloc[3] == 1.0 and scaled.iloc[4] == 1.0  # the outlier is clipped
    assert 0 < scaled.iloc[1] < scaled.iloc[2] < 1


def test_expected_score_is_non_decreasing():
    rng = np.random.default_rng(0)
    price = pd.Series(rng.uniform(300, 3000, 300))
    score = pd.Series(np.log(price) / 10 + rng.normal(0, 0.05, 300))
    expected = scoring.expected_score(price, score).to_numpy()[np.argsort(price.to_numpy())]
    assert (np.diff(expected) >= -1e-12).all()


def test_best_deals_respects_price_and_confidence():
    df = _scored()
    best = scoring.best_deals(df, max_price=1500, min_confidence=1.0, top=None)
    assert (best["Price"] <= 1500).all()
    assert "unknown-gpu" not in best["Name"].tolist()
    assert best["Note_diff"].is_monotonic_decreasing


def test_second_source_fills_gaps():
    df = _scored(benches={"nbc_gpu_timespy": NBC_GPU}).set_index("Name")
    assert df.loc["unknown-gpu", "Confidence"] == 1.0
    assert df.loc["unknown-gpu", "GPU_match_nbc"] == "Mystery GPU 9000"
    # both sources agree on the order, so the order is kept
    assert df.loc["top-4090", "Note_GPU"] > df.loc["mid-4060", "Note_GPU"]


def test_fill_missing_gpu():
    df = pd.DataFrame({
        "Name": ["Asus V16 Core 7 240H 32 Go RTX 5060", "Dell 15 i5-1334U", "HP 15 i5-1334U", "MacBook Air M5", "Old"],
        "CPU": ["Core 7 240H", "Intel Core i5-1334U (10 coeurs x 4.6 GHz)", "Intel Core i5-1334U", "Apple M5 Pro", "Core Ultra 7 255HX"],
        "GPU": [None, "Intel Iris Xe Graphics (80 EU)", None, None, "Intel GMA X3000"],
    })
    out = scoring.fill_missing_gpu(df)["GPU"].tolist()
    assert out[0] == "RTX 5060"  # from the name
    assert out[2] == "Intel Iris Xe Graphics (80 EU)"  # same CPU elsewhere
    assert out[3] == "Apple M5 Pro GPU"
    assert out[4] is None or pd.isna(out[4])  # bogus value dropped, nothing to infer it from


def test_suspicious_price_is_flagged_and_left_out():
    rows = [_laptop(f"normal-{i}", 1000 + 10 * i, "AMD Ryzen 7 7840HS (8 coeurs x 5.10 GHz)",
                    "Nvidia GeForce RTX 4060 (Mobile) (8 Go)") for i in range(6)]
    rows.append(_laptop("too-cheap", 125, "AMD Ryzen 7 7840HS (8 coeurs x 5.10 GHz)", "Nvidia GeForce RTX 4060 (Mobile) (8 Go)"))
    df = scoring.score(pd.DataFrame(rows), BENCHES).set_index("Name")
    assert df.loc["too-cheap", "Suspicious_price"]
    assert not df.loc["normal-0", "Suspicious_price"]
    best = scoring.best_deals(df.reset_index(), top=None)
    assert "too-cheap" not in best["Name"].tolist()
    assert "too-cheap" in scoring.best_deals(df.reset_index(), top=None, include_suspicious=True)["Name"].tolist()
