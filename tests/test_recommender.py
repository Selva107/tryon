from PIL import Image

from app import recommender as R


def G(i, cat, color, name=None):
    return {"id": i, "name": name or f"{cat}{i}", "category": cat, "color": color, "image_url": f"/img/{i}"}


def test_color_basics():
    assert R.is_neutral("#111111") and R.is_neutral("#f0f0f0") and not R.is_neutral("#c0392b")
    assert R.color_name("#c0392b") == "red"
    assert R.color_name("#1b2a49") == "navy"


def test_harmony_prefers_neutral_and_complement_over_clash():
    blue = "#2255cc"
    assert R.harmony(blue, "#f5f5f5")[0] > R.harmony(blue, "#cc2255")[0]          # white beats a clashing pink
    assert R.harmony(blue, "#cc8822")[0] > R.harmony(blue, "#cc2255")[0]          # complement beats the clash


def test_top_gets_bottoms_and_ranked_by_colour():
    worn = [G(1, "shirt", "#2255cc")]
    cat = [G(2, "jeans", "#f5f5f5"), G(3, "trousers", "#cc2255"), G(4, "tshirt", "#ffffff"), G(5, "shorts", "#cc8822")]
    r = R.recommend(worn, cat)
    ids = [g["id"] for g in r["garments"]]
    assert 4 not in ids and 5 not in ids      # another top / shorts are not a smart-casual completion
    assert ids == [2, 3]                      # white jeans beat the clashing pink trousers
    assert r["shoes"] and r["accessories"] and r["palette"] and r["tips"]


def test_bottom_gets_tops_and_full_outfit_gets_layers():
    r = R.recommend([G(1, "jeans", "#4a6fa5")], [G(2, "shirt", "#ffffff"), G(3, "jeans", "#000000"), G(4, "jacket", "#111111")])
    assert [g["id"] for g in r["garments"]] == [2]
    r = R.recommend([G(1, "shirt", "#ffffff"), G(2, "trousers", "#111111")], [G(3, "blazer", "#1b2a49"), G(4, "shirt", "#fff")])
    assert [g["id"] for g in r["garments"]] == [3]


def test_occasion_changes_shoes_and_ethnic_gets_traditional_items():
    saree = [G(1, "saree", "#c0392b")]
    r = R.recommend(saree, [])
    assert any("jutti" in s["name"].lower() or "heels" in s["name"].lower() for s in r["shoes"])
    assert any("jhumka" in a["name"].lower() for a in r["accessories"])
    casual = R.recommend([G(1, "tshirt", "#ffffff")], [], "casual")
    assert any("sneaker" in s["name"].lower() for s in casual["shoes"])
    formal = R.recommend([G(1, "shirt", "#ffffff")], [], "work")
    assert any("oxford" in s["name"].lower() or "loafer" in s["name"].lower() for s in formal["shoes"])


def test_dominant_color_ignores_transparent_background():
    img = Image.new("RGBA", (60, 60), (0, 0, 0, 0))
    for x in range(10, 50):
        for y in range(10, 50):
            img.putpixel((x, y), (30, 60, 160, 255))
    h = R.dominant_color(img)
    r, g, b = int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)
    assert b > r and b > g
