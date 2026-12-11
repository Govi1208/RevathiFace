"""Matching points on the ten views, used to guide every in-between warp.

Points were read from 2x enlargements of each view (the same coordinates as
colors.py). A point is left out of a view where it is hidden; a pair of views
only uses the points both of them have. "HAIR" points are in view pixels.
"""
import numpy as np

FACE = [
    # 0
    "eyeLo=88,252 eyeLi=122,272 irisL=108,265 eyeRi=175,262 eyeRo=245,268 irisR=190,266 bindi=120,237 nose=108,378 "
    "stud=122,347 mouthL=95,425 mouthR=180,438 lip=125,408 chin=140,540 jawL=92,470 forehead=200,80 earRtop=485,242 "
    "earRlobe=440,390 ringR=443,466 neckL=255,600 baseL=260,665 neckR=505,600 baseR=560,660 collarL=150,735 "
    "collar=260,885 collarR=500,775 collarML=145,820 collarMR=390,855",
    # 1
    "eyeLo=110,252 eyeLi=160,272 irisL=127,266 eyeRi=232,265 eyeRo=302,264 irisR=255,265 bindi=167,235 nose=172,378 "
    "stud=183,346 mouthL=132,432 mouthR=242,437 lip=175,410 chin=172,540 jawL=100,420 forehead=220,80 earRtop=530,238 "
    "earRlobe=482,385 ringR=490,462 neckL=255,600 baseL=258,665 neckR=500,600 baseR=575,665 collarL=150,735 "
    "collar=265,885 collarR=500,780 collarML=150,825 collarMR=400,860",
    # 2
    "eyeLo=130,252 eyeLi=188,275 irisL=150,265 eyeRi=265,266 eyeRo=350,265 irisR=295,267 bindi=200,237 nose=208,380 "
    "stud=221,348 mouthL=165,433 mouthR=276,436 lip=205,411 chin=205,542 jawL=125,400 forehead=240,80 earRtop=560,235 "
    "earRlobe=505,385 ringR=515,462 neckL=268,600 baseL=260,665 neckR=500,600 baseR=575,680 collarL=150,728 "
    "collar=285,888 collarR=560,765 collarML=170,820 collarMR=450,840",
    # 3
    "eyeLo=160,262 eyeLi=240,282 irisL=200,267 eyeRi=335,270 eyeRo=415,265 irisR=370,268 bindi=272,241 nose=275,385 "
    "stud=270,352 mouthL=220,438 mouthR=352,440 lip=270,420 chin=275,550 jawL=130,400 jawR=510,400 forehead=275,80 "
    "earRtop=575,240 earRlobe=530,385 ringR=535,458 neckL=238,600 baseL=225,665 neckR=490,600 baseR=540,675 "
    "collarL=115,720 collar=290,890 collarR=620,730 collarML=170,830 collarMR=530,825",
    # 4
    "eyeLo=218,272 eyeLi=310,285 irisL=265,270 eyeRi=402,285 eyeRo=495,272 irisR=443,270 bindi=352,244 nose=353,385 "
    "stud=386,354 mouthL=282,442 mouthR=432,442 lip=355,422 chin=355,550 jawL=180,400 jawR=530,400 forehead=355,72 "
    "earRtop=590,260 earRlobe=555,385 ringR=558,455 earLtop=120,260 earLlobe=165,385 ringL=165,455 neckL=235,600 "
    "baseL=215,670 neckR=480,600 baseR=540,665 collarL=90,700 collar=355,890 collarR=630,700 collarML=170,815 collarMR=550,815",
    # 5
    "eyeLo=275,258 eyeLi=365,274 irisL=329,260 eyeRi=458,272 eyeRo=535,255 irisR=505,260 bindi=420,232 nose=420,378 "
    "stud=387,345 mouthL=340,436 mouthR=482,432 lip=412,415 chin=400,545 jawL=180,400 jawR=555,360 forehead=395,70 "
    "earLtop=130,225 earLlobe=180,372 ringL=175,445 neckL=240,600 baseL=190,665 neckR=465,600 baseR=520,665 "
    "collarL=60,690 collar=355,885 collarR=625,680 collarML=150,805 collarMR=560,810",
    # 6
    "eyeLo=330,258 eyeLi=418,270 irisL=381,257 eyeRi=500,268 eyeRo=565,250 irisR=544,256 bindi=474,227 nose=465,372 "
    "stud=446,340 mouthL=395,430 mouthR=522,428 lip=462,410 chin=455,540 jawL=215,400 jawR=570,360 forehead=440,60 "
    "earLtop=150,222 earLlobe=198,372 ringL=190,445 neckL=235,600 baseL=185,665 neckR=490,600 baseR=545,668 "
    "collarL=60,690 collar=370,885 collarR=610,685 collarML=155,800 collarMR=580,790",
    # 7
    "eyeLo=385,255 eyeLi=470,270 irisL=433,253 eyeRi=535,265 eyeRo=595,240 irisR=572,253 bindi=524,225 nose=520,370 "
    "stud=501,335 mouthL=448,428 mouthR=565,410 lip=515,402 chin=510,535 jawL=235,400 jawR=560,350 forehead=445,68 "
    "earLtop=170,222 earLlobe=218,370 ringL=212,445 neckL=240,600 baseL=180,665 neckR=450,600 baseR=520,670 "
    "collarL=60,690 collar=370,885 collarR=575,690 collarML=180,790 collarMR=575,805",
    # 8
    "eyeLo=455,262 eyeLi=520,270 irisL=498,255 eyeRi=580,262 eyeRo=607,237 irisR=592,253 bindi=575,222 nose=585,362 "
    "stud=566,333 mouthL=515,425 mouthR=595,430 lip=575,402 chin=545,530 jawL=275,400 forehead=520,68 earLtop=220,225 "
    "earLlobe=265,368 ringL=258,450 neckL=250,600 baseL=165,665 neckR=450,600 baseR=480,665 collarL=100,692 "
    "collar=440,870 collarR=530,700 collarML=240,765 collarMR=550,790",
    # 9
    "eyeLo=513,262 eyeLi=556,272 irisL=550,258 bindi=603,205 nose=625,362 stud=613,333 mouthL=568,430 lip=618,398 "
    "chin=575,528 forehead=525,70 earLtop=268,232 earLlobe=318,378 ringL=318,458 neckL=255,600 baseL=170,665 "
    "neckR=440,600 baseR=420,680 collarL=100,695 collar=440,868 collarR=430,690 collarML=255,765 collarMR=520,800",
]

# Outline of the hair: top, then left and right sides at heights 100, 200, 330.
HAIR = [
    "top=205,14 L1=82,100 R1=348,100 R2=365,200 R3=378,330",
    "top=200,14 L1=75,100 R1=335,100 R2=358,200 R3=378,330",
    "top=195,12 L1=72,100 R1=340,100 R2=355,200 R3=378,330",
    "top=215,13 L1=88,100 L2=75,200 L3=65,340 R1=350,100 R2=348,200 R3=378,340",
    "top=215,13 L1=92,100 L2=75,200 L3=62,340 R1=338,100 R2=355,200 R3=375,340",
    "top=225,12 L1=88,100 L2=72,200 L3=60,340 R1=350,100 R2=358,200 R3=375,340",
    "top=200,12 L1=80,100 L2=68,200 L3=58,340 R1=325,100 R2=350,200 R3=350,340",
    "top=210,10 L1=80,100 L2=65,200 L3=58,340 R1=320,100 R2=335,200 R3=335,340",
    "top=220,12 L1=82,100 L2=62,200 L3=58,340 R1=325,100 R2=345,200",
    "top=215,12 L1=80,100 L2=62,200 L3=58,340 R1=320,100 R2=335,200",
]


def points_of(index):
    def read(text):
        return {name: np.float32([float(v) for v in value.split(",")])
                for name, value in (item.split("=") for item in text.split())}

    face = {name: point / 2 + (40, 60) for name, point in read(FACE[index]).items()}
    return {**face, **read(HAIR[index])}


def matched(first, second):
    a, b = points_of(first), points_of(second)
    names = [name for name in a if name in b]
    return np.float32([a[n] for n in names]), np.float32([b[n] for n in names])
