from app import scoring as S

PROFILE = {"height_cm": 172, "shoulder_cm": 42, "chest_cm": 96, "waist_cm": 84, "hip_cm": 98, "torso_cm": 52, "inseam_cm": 78}
SIZES = [
    {"size": "S", "stock": 5, "chart": {"shoulder": 40, "chest": 90, "waist": 78, "length": 62}},
    {"size": "M", "stock": 5, "chart": {"shoulder": 42, "chest": 96, "waist": 84, "length": 65}},
    {"size": "L", "stock": 5, "chart": {"shoulder": 44, "chest": 102, "waist": 90, "length": 68}},
]


def test_exact_size_scores_best_and_recommended():
    r = S.recommend_size(PROFILE, SIZES, "shirt")
    assert r["recommended"] == "M"
    by = {x["size"]: x["fit"] for x in r["sizes"]}
    assert by["M"] > 0.9 > by["L"] > by["S"] or by["M"] > by["S"]
    assert by["M"] >= by["L"] and by["M"] >= by["S"]


def test_too_small_is_penalised_more_than_too_big():
    small = S.fit_score(PROFILE, SIZES[0]["chart"], "shirt")["score"]       # garment smaller than body
    big = S.fit_score(PROFILE, SIZES[2]["chart"], "shirt")["score"]         # garment bigger than body
    assert big > small


def test_elasticity_and_relaxed_fit_forgive():
    chart = SIZES[0]["chart"]
    rigid = S.fit_score(PROFILE, chart, "shirt", "regular", 0.0)["score"]
    stretchy = S.fit_score(PROFILE, chart, "shirt", "regular", 1.0)["score"]
    assert stretchy > rigid
    big = SIZES[2]["chart"]
    assert S.fit_score(PROFILE, big, "shirt", "relaxed")["score"] > S.fit_score(PROFILE, big, "shirt", "slim")["score"]


def test_out_of_stock_size_not_recommended_and_missing_data():
    sizes = [dict(s) for s in SIZES]; sizes[1]["stock"] = 0
    assert S.recommend_size(PROFILE, sizes, "shirt")["recommended"] in ("S", "L")
    assert S.recommend_size({}, SIZES, "shirt")["recommended"] is None
    assert S.fit_score({}, SIZES[0]["chart"], "shirt")["score"] is None


def test_bottom_uses_waist_hip_length():
    chart = {"waist": 84, "hip": 98, "length": 81}
    r = S.fit_score(PROFILE, chart, "jeans")
    assert r["score"] > 0.9 and set(r["details"]) == {"waist", "hip", "length"}


def test_style_vectors_and_occasion_ranking():
    suit = S.style_vector("blazer", "#1b2a49", "wool", ["formal"])
    hoodie = S.style_vector("hoodie", "#888888", "fleece", ["casual"])
    saree = S.style_vector("saree", "#c0392b", "silk", ["festive"])
    assert S.style_score(suit, "work") > S.style_score(hoodie, "work")
    assert S.style_score(hoodie, "casual") > S.style_score(suit, "casual")
    assert S.style_score(saree, "wedding") > S.style_score(hoodie, "wedding")
    assert S.style_score(suit, None) is None and S.style_score(suit, "bogus") is None


def test_total_weights():
    assert S.total_score(1.0, 0.0) == 0.55 and S.total_score(0.0, 1.0) == 0.45
    assert S.total_score(0.8, None) == 0.8 and S.total_score(None, 0.7) == 0.7 and S.total_score(None, None) is None
