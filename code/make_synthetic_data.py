"""Write the synthetic demo data to data/. No real data are used."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

SEED = 2024
OUT = Path(__file__).resolve().parent.parent / "data"
N = 148
SIZE, SS = 256, 2  # image size (px), supersampling

SUBJECT_TYPES = ["own_face_portrait", "other_real_person", "celebrity_or_public_figure",
                 "anime_or_game_character", "logo_or_symbol", "pet_or_animal",
                 "landscape_or_object", "meme_or_text", "abstract_or_pattern", "other"]
PERSON_TYPES = ["own_face_portrait", "other_real_person", "celebrity_or_public_figure"]

# lowest score of CTQ bands 2, 3 and 4
BANDS = {"emoabuse": (9, 13, 16), "physabuse": (8, 10, 13), "sexabuse": (6, 8, 13),
         "emoneg": (10, 15, 18), "physneg": (8, 10, 13)}
BAND_PROB = [0.70, 0.20, 0.06, 0.04]
N_NOT_ADMINISTERED = 2  # CTQ coded 0
N_OTHER_GENDER = 2      # gender code 5
N_CORRECTIONS = 5       # corrected subject-type labels
RATER2_FLIP = 0.12      # rater disagreement rate

rng = np.random.default_rng(SEED)


def rgb(*c):
    return tuple(int(v) for v in c)


def rand_col(lo=40, hi=230):
    return rgb(*rng.integers(lo, hi, 3))


def canvas(bg):
    img = Image.new("RGB", (SIZE * SS, SIZE * SS), bg)
    return img, ImageDraw.Draw(img)


def s(v):
    return int(v * SS)


def gradient(d, top, bottom, y0=0, y1=SIZE):
    for y in range(y0, y1):
        t = (y - y0) / max(1, y1 - y0 - 1)
        d.rectangle([0, s(y), s(SIZE), s(y + 1)], fill=rgb(*(np.array(top) * (1 - t) + np.array(bottom) * t)))


def hexagon(cx, cy, r):
    a = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 7)[:-1]
    return [(s(cx + r * np.cos(t)), s(cy + r * np.sin(t))) for t in a]


def draw_landscape(d):
    gradient(d, rand_col(120, 200), rand_col(200, 250), 0, 150)
    d.ellipse([s(150), s(30), s(190), s(70)], fill=rgb(240, 180, 40))
    d.polygon([(0, s(150)), (s(60), s(70)), (s(110), s(120)), (s(160), s(80)), (s(SIZE), s(150))], fill=rand_col(90, 150))
    d.polygon([(0, s(150)), (s(40), s(110)), (s(95), s(150)), (s(150), s(105)), (s(SIZE), s(150))], fill=rand_col(60, 120))
    d.rectangle([0, s(150), s(SIZE), s(SIZE)], fill=rgb(120, 170, 110))
    d.polygon([(s(118), s(150)), (s(150), s(SIZE)), (s(100), s(SIZE)), (s(112), s(150))], fill=rgb(90, 170, 230))


def draw_abstract(d, variant):
    if variant == 0:
        d.ellipse([s(40), s(40), s(216), s(216)], fill=rgb(30, 30, 34))
    elif variant == 1:
        c1, c2 = rand_col(), rand_col()
        for k in range(0, SIZE, 32):
            d.rectangle([s(k), 0, s(k + 16), s(SIZE)], fill=c1)
            d.rectangle([s(k + 16), 0, s(k + 32), s(SIZE)], fill=c2)
    elif variant == 2:
        for _ in range(26):
            x, y, r = rng.integers(0, SIZE), rng.integers(0, SIZE), rng.integers(8, 34)
            d.ellipse([s(x - r), s(y - r), s(x + r), s(y + r)], fill=rand_col())
    else:
        for i in range(6):
            for j in range(6):
                d.rectangle([s(i * 42 + 2), s(j * 42 + 2), s(i * 42 + 40), s(j * 42 + 40)], fill=rand_col())


def draw_pet(d):
    fur = rand_col(90, 220)
    d.polygon([(s(60), s(100)), (s(70), s(30)), (s(110), s(75))], fill=fur)
    d.polygon([(s(196), s(100)), (s(186), s(30)), (s(146), s(75))], fill=fur)
    d.ellipse([s(48), s(60), s(208), s(210)], fill=fur)
    for x in (98, 158):
        d.ellipse([s(x - 13), s(115), s(x + 13), s(141)], fill=rgb(240, 235, 170))
        d.ellipse([s(x - 4), s(117), s(x + 4), s(139)], fill=rgb(20, 20, 20))
    d.polygon([(s(118), s(158)), (s(138), s(158)), (s(128), s(170))], fill=rgb(220, 140, 140))
    for dy in (-6, 6):
        d.line([(s(100), s(165 + dy)), (s(40), s(160 + 3 * dy))], fill=rgb(40, 40, 40), width=s(2))
        d.line([(s(156), s(165 + dy)), (s(216), s(160 + 3 * dy))], fill=rgb(40, 40, 40), width=s(2))


def draw_logo(d):
    c1, c2 = rand_col(20, 200), rand_col(150, 250)
    d.polygon(hexagon(128, 128, 96), fill=c1)
    d.polygon(hexagon(128, 128, 68), outline=rgb(255, 255, 255), width=s(4))
    d.polygon([(s(88), s(150)), (s(128), s(105)), (s(168), s(150)), (s(168), s(168)), (s(128), s(123)), (s(88), s(168))], fill=c2)


def draw_meme(d):
    d.rectangle([s(10), s(10), s(246), s(246)], fill=rand_col(150, 250))
    d.ellipse([s(70), s(70), s(186), s(186)], fill=rand_col())
    font = ImageFont.load_default(size=s(26))
    for y, txt in ((16, "SAMPLE"), (210, "TEXT")):
        d.text((s(128), s(y)), txt, fill=rgb(255, 255, 255), font=font, anchor="mt", stroke_width=s(2), stroke_fill=rgb(0, 0, 0))


def draw_other(d):
    for _ in range(5):
        pts = [(s(rng.integers(20, 236)), s(rng.integers(20, 236))) for _ in range(4)]
        d.polygon(pts, fill=rand_col())


def draw_person(d, face_code, celebrity=False):
    skin = [rgb(240, 200, 170), rgb(220, 170, 135), rgb(180, 125, 95), rgb(120, 80, 60), rgb(250, 220, 195)][rng.integers(0, 5)]
    hair = [rgb(40, 30, 25), rgb(90, 60, 40), rgb(190, 150, 80), rgb(150, 70, 40), rgb(20, 20, 20)][rng.integers(0, 5)]
    shirt = rand_col(30, 220)
    if rng.random() < 0.5:  # long hair
        d.rounded_rectangle([s(66), s(52), s(190), s(170)], radius=s(30), fill=hair)
    d.pieslice([s(20), s(150), s(236), s(330)], 180, 360, fill=shirt)
    d.rectangle([s(112), s(150), s(144), s(178)], fill=skin)
    d.ellipse([s(78), s(50), s(178), s(160)], fill=skin)
    if face_code == "B" and rng.random() < 0.4:  # seen from behind
        d.ellipse([s(76), s(46), s(180), s(158)], fill=hair)
        return
    d.pieslice([s(74), s(40), s(182), s(130)], 180, 360, fill=hair)
    if face_code == "B":  # phone covers face
        d.rounded_rectangle([s(98), s(72), s(158), s(176)], radius=s(8), fill=rgb(40, 44, 52))
        d.ellipse([s(104), s(78), s(112), s(86)], fill=rgb(110, 122, 137))
        d.rounded_rectangle([s(150), s(110), s(176), s(150)], radius=s(8), fill=skin)
        return
    for x in (106, 150):
        d.ellipse([s(x - 5), s(100), s(x + 5), s(110)], fill=rgb(30, 30, 30))
    d.arc([s(106), s(110), s(150), s(142)], 20, 160, fill=rgb(60, 30, 30), width=s(3))
    if celebrity:
        d.rectangle([s(96), s(97), s(160), s(111)], fill=rgb(15, 15, 15))


def draw_anime(d):
    skin, hair, eye = rgb(250, 225, 205), rand_col(60, 255), rand_col(60, 255)
    d.pieslice([s(20), s(160), s(236), s(340)], 180, 360, fill=rand_col(30, 220))
    d.polygon([(s(60), s(120)), (s(70), s(20)), (s(110), s(60)), (s(128), s(10)), (s(146), s(60)), (s(186), s(20)), (s(196), s(120))], fill=hair)
    d.ellipse([s(76), s(60), s(180), s(180)], fill=skin)
    d.polygon([(s(76), s(100)), (s(128), s(56)), (s(180), s(100)), (s(160), s(80)), (s(96), s(80))], fill=hair)
    for x in (104, 152):
        d.ellipse([s(x - 14), s(104), s(x + 14), s(146)], fill=rgb(255, 255, 255))
        d.ellipse([s(x - 9), s(110), s(x + 9), s(142)], fill=eye)
        d.ellipse([s(x - 3), s(116), s(x + 3), s(122)], fill=rgb(255, 255, 255))
    d.line([(s(120), s(160)), (s(136), s(160))], fill=rgb(120, 60, 60), width=s(3))


def make_image(subject, face_code):
    variant = int(rng.integers(0, 4))
    bg = rgb(60, 60, 66) if (subject == "abstract_or_pattern" and variant == 0) else rand_col(150, 245)
    img, d = canvas(bg)
    if subject == "landscape_or_object":
        draw_landscape(d)
    elif subject == "abstract_or_pattern":
        draw_abstract(d, variant)
    elif subject == "pet_or_animal":
        draw_pet(d)
    elif subject == "logo_or_symbol":
        draw_logo(d)
    elif subject == "meme_or_text":
        draw_meme(d)
    elif subject == "other":
        draw_other(d)
    elif subject == "anime_or_game_character":
        draw_anime(d)
    else:
        draw_person(d, face_code, celebrity=subject == "celebrity_or_public_figure")
    # line texture
    for _ in range(rng.poisson(10)):
        x0, y0 = rng.integers(0, SIZE, 2)
        x1, y1 = x0 + rng.integers(-60, 60), y0 + rng.integers(-60, 60)
        d.line([(s(x0), s(y0)), (s(x1), s(y1))], fill=rand_col(0, 255), width=SS)
    return img.resize((SIZE, SIZE), Image.LANCZOS)


# random IDs
alphabet = np.array(list("abcdefghijklmnopqrstuvwxyz0123456789"))
ids = set()
while len(ids) < N:
    ids.add("id_" + "".join(rng.choice(alphabet, 8)))
ids = sorted(ids)
ids = [ids[i] for i in rng.permutation(N)]

# participant table: independent draws
q = pd.DataFrame({"ID": ids})
for name, (b2, b3, b4) in BANDS.items():
    lows, highs = [5, b2, b3, b4], [b2 - 1, b3 - 1, b4 - 1, 25]
    band = rng.choice(4, N, p=BAND_PROB)
    q[name] = [int(rng.integers(lows[b], highs[b] + 1)) for b in band]
    q[name + "_cat"] = band + 1
q["ctq_overall_maltreatment"] = (q[[n + "_cat" for n in BANDS]] >= 3).any(axis=1).astype(int)

not_admin = rng.choice(N, N_NOT_ADMINISTERED, replace=False)
q.loc[not_admin, list(BANDS) + [n + "_cat" for n in BANDS] + ["ctq_overall_maltreatment"]] = 0

q["gender_1m2f"] = rng.choice([1, 2], N)
q.loc[rng.choice(N, N_OTHER_GENDER, replace=False), "gender_1m2f"] = 5
q["age"] = rng.integers(13, 19, N)
q["mfq_depression_score"] = rng.integers(0, 27, N)

# subject type; face code follows from the drawing
while True:
    subject = rng.choice(SUBJECT_TYPES, N)
    if all((subject == t).sum() >= 3 for t in SUBJECT_TYPES):
        break
face = np.where(np.isin(subject, PERSON_TYPES), rng.choice(["A", "B"], N),
                np.where(np.isin(subject, ["anime_or_game_character", "pet_or_animal"]), "C", "B"))

# wrong automated labels, corrected on review
wrong = rng.choice(N, N_CORRECTIONS, replace=False)
auto = subject.copy()
for i in wrong:
    auto[i] = rng.choice([t for t in SUBJECT_TYPES if t != subject[i]])

# images and automated flags
(OUT / "images").mkdir(parents=True, exist_ok=True)
tone, visible = [], []
for i, pid in enumerate(ids):
    img = make_image(subject[i], face[i])
    img.save(OUT / "images" / f"{pid}.png", optimize=True)
    g = np.asarray(img.convert("L"), float).mean()
    sat = np.asarray(img.convert("HSV"))[..., 1].mean()
    tone.append("monochrome" if sat < 25 else "dark" if g < 85 else "bright" if g > 170 else "neutral")
    shows_face = face[i] in ("A", "C")
    visible.append(bool(shows_face if rng.random() < 0.85 else not shows_face))

# automated and corrected descriptions
DESC = {
    "landscape_or_object": "a flat landscape with hills, a sun and a river",
    "abstract_or_pattern": "an abstract pattern of coloured shapes",
    "pet_or_animal": "a cartoon cat or dog face on a plain background",
    "logo_or_symbol": "a hexagonal badge with a chevron symbol",
    "meme_or_text": "an image with a short caption in capital letters",
    "other": "a collection of overlapping coloured polygons",
    "own_face_portrait": "a head-and-shoulders cartoon portrait of one person",
    "other_real_person": "a cartoon figure of a person, not the account holder",
    "celebrity_or_public_figure": "a cartoon figure wearing dark sunglasses",
    "anime_or_game_character": "a drawn character with large eyes and spiky hair",
}
manual = []
for i in range(N):
    text = DESC[subject[i]]
    if subject[i] == "abstract_or_pattern" and rng.random() < 0.3:
        text = "a minimalist pattern in two colours"
    manual.append(text)
auto_desc = [m if rng.random() < 0.3 else DESC[auto[i]] for i, m in enumerate(manual)]

# rater 2 differs from rater 1 at random
flip = rng.random(N) < RATER2_FLIP
rater2 = face.copy()
rater2[flip] = [rng.choice([c for c in "ABC" if c != face[i]]) for i in np.where(flip)[0]]

corrected = np.full(N, None, dtype=object)
corrected[wrong] = subject[wrong]
coding = pd.DataFrame({"ID": ids, "description_auto": auto_desc, "description_manual": manual,
                       "subject_type_corrected": corrected,
                       "face_code_rater1": face, "face_code_rater2": rater2})

# stand-ins for the model outputs
captions = {pid: dict(subject_type=str(auto[i]), visible_face=visible[i], dominant_tone=tone[i],
                      description=auto_desc[i]) for i, pid in enumerate(ids)}
order = rng.permutation(N)
dinov2 = rng.normal(0, 1, (N, 768)).astype("float32")[order]
siglip = rng.normal(0, 1, (N, 1152)).astype("float32")[order]

(OUT / "cache").mkdir(exist_ok=True)
q.to_csv(OUT / "participants.csv", index=False)
coding.to_csv(OUT / "image_coding.csv", index=False)
json.dump(captions, open(OUT / "cache" / "captions.json", "w"), indent=1)
np.savez(OUT / "cache" / "embeddings.npz", dinov2=dinov2, siglip=siglip, ids=np.array(ids)[order])

t = pd.read_csv(OUT / "participants.csv")
ok = t[~t.ID.isin([ids[i] for i in not_admin])]
assert t.ID.is_unique and len(t) == N
assert ok[list(BANDS)].ge(5).all().all() and t[list(BANDS)].le(25).all().all()
assert ok[[n + "_cat" for n in BANDS]].isin([1, 2, 3, 4]).all().all()
assert t.ctq_overall_maltreatment.isin([0, 1]).all() and 0 < t.ctq_overall_maltreatment.mean() < 1
assert t.mfq_depression_score.between(0, 26).all() and t.age.between(13, 18).all()
assert t.gender_1m2f.isin([1, 2, 5]).all() and (t.gender_1m2f == 5).sum() == N_OTHER_GENDER
assert (t.emoabuse == 0).sum() == N_NOT_ADMINISTERED
print(f"wrote {N} synthetic participants to {OUT}; maltreatment flag set for {int(t.ctq_overall_maltreatment.sum())}")
