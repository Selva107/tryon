import numpy as np

from app import parsing as P


def synthetic():
    """A 400x800 'person': torso + sleeves labelled as upper-clothes/arms, trousers, face."""
    h, w = 800, 400
    lab = np.zeros((h, w), np.uint8)
    lab[60:140, 170:230] = P.FACE; lab[40:70, 165:235] = P.HAIR
    lab[150:420, 140:260] = P.UPPER
    lab[150:420, 110:140] = P.LARM; lab[150:420, 260:290] = P.RARM          # long sleeves down the sides
    lab[420:700, 150:250] = P.PANTS; lab[700:760, 150:250] = P.LSHOE
    kp = [[0, 0, 0.0]] * 18
    kp = [list(x) for x in kp]
    def s(i, x, y): kp[i] = [x, y, 0.95]
    s(0, 200, 100); s(1, 200, 160); s(2, 140, 160); s(3, 125, 290); s(4, 125, 420); s(5, 260, 160); s(6, 275, 290); s(7, 275, 420)
    s(8, 165, 420); s(9, 165, 560); s(10, 165, 700); s(11, 235, 420); s(12, 235, 560); s(13, 235, 700)
    return lab, {"keypoints": kp, "names": P.OP_NAMES}


def test_upper_mask_covers_top_and_sleeves_but_keeps_face_legs_hands():
    lab, pose = synthetic()
    m = P.agnostic_mask(lab, pose, "upper")
    assert m[300, 200] == 255                      # torso
    assert m[300, 125] == 255 and m[300, 275] == 255   # sleeves -> will be regenerated (bare arm)
    assert m[100, 200] == 0                        # face kept
    assert m[560, 200] == 0                        # trousers kept
    assert m[730, 200] == 0                        # shoes kept
    assert m[425, 125] == 0                        # hand beyond the wrist kept


def test_lower_mask_keeps_top():
    lab, pose = synthetic()
    m = P.agnostic_mask(lab, pose, "lower")
    assert m[560, 200] == 255 and m[300, 200] == 0 and m[100, 200] == 0


def test_overall_covers_both_and_pose_render():
    lab, pose = synthetic()
    m = P.agnostic_mask(lab, pose, "overall")
    assert m[300, 200] == 255 and m[560, 200] == 255 and m[100, 200] == 0
    img = P.render_pose(pose, (400, 800))
    assert np.asarray(img).sum() > 0
    assert P.agnostic_image(P.colorize(lab), m).size == (400, 800)


def test_mask_without_pose_still_works():
    lab, _ = synthetic()
    assert P.agnostic_mask(lab, None, "upper")[300, 200] == 255
