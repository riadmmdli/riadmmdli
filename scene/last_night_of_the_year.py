import math, random, numpy as np
from PIL import Image

N = 240   # frames per loop

def fireworks():
    W, H, UP, TOTAL = 360, 400, 3, 720
    TAU = 2*np.pi
    rs = np.random.RandomState(21)
    def C(r, g, b):
        return np.array([r, g, b], np.float32)/255
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    BAY = np.tile(np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32)/16 - 0.47, (H//4, W//4))
    def noise(sc, seed, oct_=3):
        r = np.random.RandomState(seed)
        out = np.zeros((H, W), np.float32)
        for o in range(oct_):
            s_ = max(2, int(sc/2**o))
            g = r.rand(H//s_ + 3, W//s_ + 3).astype(np.float32)
            out += np.asarray(Image.fromarray(g).resize((W + 2*s_, H + 2*s_), Image.BICUBIC))[s_:s_ + H, s_:s_ + W]*0.5**o
        return out/out.max()
    PT, FLR = 312, 338
    # ────────── the sky, and a city that goes on without him ──────────
    g = np.clip(Y/250.0, 0, 1)[..., None]
    A = C(8, 11, 28)*(1 - g) + C(34, 38, 74)*g + C(70, 42, 58)*np.exp(-((Y - 268)/30.0)**2)[..., None]
    I = Image.fromarray((A.clip(0, 1)*255).astype(np.uint8))
    dr = ImageDraw.Draw(I)
    MI = Image.new("L", (W, H), 0)
    dm = ImageDraw.Draw(MI)
    STARS = [(rs.randint(2, W - 2), rs.randint(2, 200), rs.uniform(0, TAU), rs.uniform(0.35, 1.0)) for _ in range(70)]
    FLK = []
    def block(x0, x1, top, col, wc, sx, sy, ww, wh, p, bot=H):
        dr.rectangle((x0, top, x1, bot), fill=col)
        dm.rectangle((x0, top, x1, bot), fill=255)
        dr.line([(x0, top), (x0, bot)], fill=tuple(int(v*0.8) for v in col))
        for yy in range(top + 3, min(bot, PT + 8) - wh, sy):
            for xx in range(x0 + 2, x1 - ww, sx):
                if rs.rand() < p:
                    c = wc[rs.choice(len(wc), p=(0.62, 0.2, 0.18))]
                    if rs.rand() < 0.06 and ww > 1 and 0 <= xx < W:
                        FLK.append((xx, yy, ww, wh, c, rs.uniform(0, TAU)))
                    else:
                        dr.rectangle((xx, yy, xx + ww - 1, yy + wh - 1), fill=c)
    x = -6
    while x < W:
        # far: almost the colour of the haze
        w_ = rs.randint(9, 22)
        top = 232 + rs.randint(-22, 10)
        block(x, x + w_, top, (36, 40, 74), ((104, 92, 90), (84, 92, 120), (70, 62, 66)), 3, 4, 1, 1, 0.16)
        x += w_ + rs.randint(0, 3)
    block(138, 148, 198, (30, 34, 64), ((120, 104, 90), (90, 100, 130), (80, 70, 70)), 3, 5, 1, 1, 0.3)
    dr.line([(143, 198), (143, 188)], fill=(30, 34, 64))
    dm.line([(143, 198), (143, 188)], fill=255)
    WC = ((226, 172, 94), (150, 178, 216), (128, 100, 74))
    x = -10
    while x < W:
        # middle
        w_ = rs.randint(16, 34)
        top = 252 + rs.randint(-30, 12)
        block(x, x + w_, top, (22, 26, 50), WC, 4, 5, 2, 2, 0.3)
        if rs.rand() < 0.35:
            dr.rectangle((x + 4, top - 5, x + 9, top), fill=(22, 26, 50))
            dm.rectangle((x + 4, top - 5, x + 9, top), fill=255)
        if rs.rand() < 0.25:
            dr.line([(x + w_ - 5, top), (x + w_ - 5, top - 9)], fill=(22, 26, 50))
            dm.line([(x + w_ - 5, top), (x + w_ - 5, top - 9)], fill=255)
        x += w_ + rs.randint(-2, 3)
    x = -14
    while x < W:
        # near, mostly under the parapet
        w_ = rs.randint(30, 58)
        top = 288 + rs.randint(-16, 10)
        block(x, x + w_, top, (14, 17, 34), ((236, 182, 100), (160, 186, 222), (132, 100, 72)), 5, 6, 2, 2, 0.26)
        x += w_ + rs.randint(0, 4)
    SKY = np.asarray(MI) == 0
    BG = np.asarray(I).astype(np.float32)/255
    BG = BG + C(86, 58, 50)[None, None]*(0.30*np.exp(-((Y - 316)/34.0)**2))[..., None]
    # ────────── the roof: everything on it is drawn on its own layer ──────────
    F = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(F)
    SN, SN2, SN3 = (236, 242, 252), (250, 252, 255), (176, 190, 222)
    wide = lambda a: np.asarray(Image.fromarray(a[:, :W//3]).resize((W, H), Image.BICUBIC))
    hgt = wide(noise(40, 3, 2)) + 0.25*wide(noise(16, 4, 2))
    per = np.clip((Y - FLR)/(H - FLR), 0, 1)
    gx = np.gradient(hgt, axis=1)
    gy = np.gradient(hgt, axis=0)
    lamb = np.clip(1 - (gx*5 - gy*10)*(0.5 + 2.2*per), 0.55, 1.25)
    fl = (C(*SN3)*(1 - per[..., None]) + C(*SN)*per[..., None])*(lamb*(0.78 + 0.22*hgt/hgt.max()))[..., None]
    warm = np.exp(-(((X - 334)/52.0)**2 + ((Y - 356)/34.0)**2))
    fl = fl*(0.40 + 0.12*per[..., None]) + C(150, 82, 50)*warm[..., None]*0.55
    BG = BG*(0.80 + 0.35*np.exp(-((X - 180)/150.0)**2 - ((Y - 200)/170.0)**2))[..., None]
    # the parapet: a low wall with a lip of snow on top
    lip = PT - 2 - 2.2*noise(12, 7, 2)[0]
    for xx in range(W):
        dr.line([(xx, lip[xx]), (xx, PT + 2)], fill=SN2 + (255,))
    dr.rectangle((0, PT + 3, W, FLR - 1), fill=(30, 29, 48, 255))
    for yy in range(PT + 7, FLR - 2, 7):
        dr.line([(0, yy), (W, yy)], fill=(24, 23, 40, 255))
        for xx in range(-((yy//7) % 2)*8, W, 16):
            dr.line([(xx, yy), (xx, yy + 6)], fill=(24, 23, 40, 255))
    for _ in range(26):
        xx = rs.randint(0, W)
        dr.line([(xx, PT + 3), (xx, PT + 3 + rs.randint(2, 9))], fill=(196, 204, 226, 255))
    # an old vent, half buried
    dr.rectangle((118, 322, 141, 345), fill=(24, 24, 40, 255))
    dr.line([(118, 322), (118, 345)], fill=(52, 52, 78, 255))
    dr.line([(141, 322), (141, 345)], fill=(14, 14, 26, 255))
    dr.ellipse((115, 316, 144, 327), fill=SN + (255,))
    # ────────── a christmas tree that somebody carried up here ──────────
    TX, TT, TB = 70, 156, 352
    tiers = [(TT + (TB - TT)*i/8.0, TT + (TB - TT)*(i + 1.7)/8.0) for i in range(8)]
    TL = []
    for i, (t0, t1) in enumerate(tiers):
        hw = 5 + (t1 - TT)*0.235
        pts = [(TX, t0 - 2)]
        for k in range(9):
            u = k/8.0
            pts.append((TX + hw*(u*2 - 1), t1 + 3*math.sin(u*TAU*2 + i)))
        dr.polygon([pts[0]] + pts[1:], fill=(30, 52, 52, 255))
        dr.polygon([(TX, t0 - 2), (TX + hw*0.15, t1), (TX + hw, t1)], fill=(52, 88, 88, 255))
        for k in range(int(hw*2.0)):
            u = rs.rand()
            sx_ = TX + hw*(u*2 - 1)*0.98
            sy_ = t1 - rs.rand()*3 + 3*math.sin(u*TAU*2 + i) - 1
            dr.rectangle((sx_, sy_, sx_ + rs.randint(1, 3), sy_ + 1), fill=SN + (255,))
        for k in range(int(hw*1.8)):
            yy = t0 + rs.rand()*(t1 - t0)
            ww_ = 5 + (yy - TT)*0.235*(yy - t0 + 4)/(t1 - t0 + 4)
            xx = TX + ww_*(rs.rand()*2 - 1)*0.9
            if rs.rand() < 0.7:
                dr.rectangle((xx, yy, xx + rs.randint(0, 2), yy), fill=SN3 + (255,))
            else:
                TL.append((xx, yy, rs.randint(0, 5), rs.uniform(0, TAU)))
    LIGHT = (C(255, 86, 70), C(255, 206, 96), C(96, 160, 255), C(130, 255, 150), C(255, 120, 220))
    # ────────── the stairwell hut, its door still warm ──────────
    dr.rectangle((300, 244, W, 352), fill=(102, 78, 80, 255))
    for yy in range(248, 352, 4):
        dr.line([(300, yy), (W, yy)], fill=(84, 62, 66, 255))
    dr.line([(300, 244), (300, 352)], fill=(60, 44, 50, 255))
    dr.rectangle((315, 286, 345, 352), fill=(40, 28, 28, 255))
    dr.rectangle((318, 290, 342, 320), fill=(255, 170, 78, 255))
    dr.line([(330, 290), (330, 320)], fill=(120, 70, 40, 255))
    dr.line([(318, 305), (342, 305)], fill=(120, 70, 40, 255))
    dr.rectangle((318, 324, 342, 352), fill=(62, 42, 38, 255))
    eave = 237 + 2.5*noise(8, 11, 2)[1]
    for xx in range(294, W):
        dr.line([(xx, eave[xx]), (xx, 246)], fill=SN2 + (255,))
    for xx in range(296, W, 5):
        dr.line([(xx, 246), (xx, 247 + rs.randint(0, 4))], fill=SN + (255,))
    # the bench they came up here for
    BENCH = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    db = ImageDraw.Draw(BENCH)
    for px in (168, 229, 289):
        db.rectangle((px - 1, 333, px + 1, 371), fill=(44, 34, 36, 255))
    for yy in (335, 343):
        db.rectangle((166, yy, 292, yy + 4), fill=(86, 64, 58, 255))
        db.line([(166, yy - 1), (292, yy - 1)], fill=SN2 + (255,))
    db.rectangle((164, 352, 294, 356), fill=(214, 220, 238, 255))
    db.rectangle((164, 357, 294, 359), fill=(40, 30, 30, 255))
    # ────────── the two of them ──────────
    def person(d, sit):
        u = lambda *v: [int(round(a*UP)) for a in v]
        if sit == 0:
            # red-and-white coat, sitting, back to us
            d.ellipse(u(181, 284, 213, 346), fill=(142, 30, 36, 255))
            d.ellipse(u(192, 287, 214, 344), fill=(176, 174, 186, 255))
            d.rectangle(u(181, 316, 213, 346), fill=(142, 30, 36, 255))
            d.rectangle(u(194, 318, 211, 346), fill=(172, 170, 182, 255))
            d.ellipse(u(188, 266, 206, 288), fill=(44, 30, 30, 255))
            # mustard coat, a beanie, leaning in a little
            d.ellipse(u(247, 284, 281, 346), fill=(128, 92, 40, 255))
            d.rectangle(u(247, 316, 281, 346), fill=(128, 92, 40, 255))
            d.ellipse(u(253, 286, 266, 340), fill=(104, 74, 32, 255))
            d.ellipse(u(255, 266, 273, 288), fill=(50, 36, 30, 255))
            d.chord(u(254, 263, 274, 283), 180, 360, fill=(214, 172, 56, 255))
            d.rectangle(u(254, 272, 274, 276), fill=(226, 190, 80, 255))
        else:
            # lying in the snow, side by side, looking up
            d.ellipse(u(146, 372, 162, 388), fill=(44, 30, 30, 255))
            d.ellipse(u(158, 370, 196, 390), fill=(142, 30, 36, 255))
            d.rectangle(u(170, 372, 190, 380), fill=(172, 170, 182, 255))
            d.polygon(u(192, 375, 228, 377, 230, 386, 192, 389), fill=(34, 34, 56, 255))
            d.ellipse(u(226, 376, 234, 388), fill=(24, 22, 30, 255))
            d.ellipse(u(276, 370, 292, 386), fill=(50, 36, 30, 255))
            d.chord(u(281, 368, 295, 384), 270, 450, fill=(214, 172, 56, 255))
            d.ellipse(u(246, 369, 282, 389), fill=(96, 72, 30, 255))
            d.polygon(u(254, 378, 243, 362, 230, 387, 246, 389), fill=(30, 30, 50, 255))
            d.polygon(u(248, 381, 238, 364, 224, 388, 238, 390), fill=(24, 24, 40, 255))
    P = []
    for s in range(2):
        L_ = Image.new("RGBA", (W*UP, H*UP), (0, 0, 0, 0))
        person(ImageDraw.Draw(L_), s)
        P.append(np.asarray(L_.resize((W, H), Image.LANCZOS)).astype(np.float32)/255)
    # ────────── flatten everything that does not move ──────────
    lay = lambda im: np.asarray(im).astype(np.float32)/255
    FA, BA = lay(F), lay(BENCH)
    BACK = BG*(1 - (Y >= FLR)[..., None]) + fl*(Y >= FLR)[..., None]
    lamp = np.exp(-(((X - 331)/26.0)**2 + ((Y - 272)/20.0)**2))[..., None]
    hut = (X >= 300)[..., None]*(Y >= 247)[..., None]*(Y < 353)[..., None]
    GLOW = hut*lamp*C(170, 110, 86) + C(255, 170, 90)*np.exp(-(((X - 330)/16.0)**2 + ((Y - 305)/14.0)**2))[..., None]*0.35
    LIT = np.where((~SKY) | (Y >= PT - 6), 0.22, 1.0)[..., None]
    st = [(TX + 6.5*math.cos(-TAU/4 + k*TAU/10)*(1 if k % 2 == 0 else 0.42),
           TT - 6 + 6.5*math.sin(-TAU/4 + k*TAU/10)*(1 if k % 2 == 0 else 0.42)) for k in range(10)]
    S_ = Image.new("L", (W*UP, H*UP), 0)
    ImageDraw.Draw(S_).polygon([(a*UP, b*UP) for a, b in st], fill=255)
    STAR = (np.asarray(S_.resize((W, H), Image.LANCZOS)).astype(np.float32)/255)[..., None]
    STARGLOW = np.exp(-(((X - TX)/9.0)**2 + ((Y - TT + 6)/8.0)**2))[..., None]
    # ────────── tonight's show ──────────
    PAL = dict(red=C(255, 64, 54), pink=C(255, 104, 196), violet=C(176, 112, 255), gold=C(255, 194, 84),
               green=C(96, 255, 128), blue=C(84, 146, 255), white=C(236, 236, 255))
    SHOW = [(30, 112, 118, "pink", 40, "peony"), (83, 246, 96, "pink", 36, "peony"),
            (136, 150, 130, "blue", 28, "peony"), (150, 176, 116, "gold", 84, "willow"),
            (167, 240, 108, "white", 38, "peony"), (205, 128, 146, "green", 34, "peony"),
            (225, 248, 124, "violet", 38, "ring"), (258, 200, 132, "white", 28, "peony"),
            (270, 216, 112, "red", 78, "peony"), (289, 146, 96, "pink", 88, "peony"),
            (330, 98, 124, "blue", 40, "peony"), (347, 244, 104, "white", 50, "willow"),
            (366, 236, 136, "violet", 36, "peony"), (390, 180, 132, "green", 40, "ring"),
            (405, 140, 116, "red", 90, "peony"), (409, 72, 90, "red", 22, "peony"),
            (467, 196, 114, "blue", 52, "peony"), (498, 126, 100, "gold", 42, "willow"),
            (513, 232, 126, "violet", 38, "peony"), (529, 140, 140, "pink", 34, "ring"),
            (551, 216, 116, "white", 30, "peony"), (577, 202, 106, "violet", 56, "peony"),
            (601, 82, 116, "green", 40, "willow"), (606, 200, 124, "pink", 30, "ring"),
            (630, 236, 112, "blue", 44, "peony"), (648, 190, 122, "blue", 96, "peony"),
            (693, 166, 114, "gold", 46, "peony"), (707, 66, 100, "red", 40, "peony")]
    BURST = []
    for t0, bx, by, cn, R, kind in SHOW:
        R = R*1.35
        n = int(70 + R*1.7)
        if kind == "ring":
            a = rs.uniform(0, TAU, n)
            v = np.stack([np.cos(a), np.sin(a)*0.8], 1)*rs.uniform(0.9, 1.0, (n, 1))
        else:
            v = rs.normal(0, 1, (n, 3))
            v = (v/np.linalg.norm(v, axis=1, keepdims=True))[:, :2]*rs.uniform(0.75, 1.0, (n, 1))
        life = rs.uniform(56, 96, n)*(0.5 + R/180.0)*(1.3 if kind == "willow" else 1.0)
        BURST.append((t0, bx, by, PAL[cn], R, kind, v, life, rs.uniform(0, TAU, n), rs.randint(-12, 12)))
    def splat(buf, px, py, col, w):
        ok = (px >= 0) & (px < W - 1) & (py >= 0) & (py < H - 1)
        px, py, w = px[ok], py[ok], w[ok]
        x0, y0 = px.astype(int), py.astype(int)
        fx, fy = px - x0, py - y0
        for dx, dy, k in ((0, 0, (1 - fx)*(1 - fy)), (1, 0, fx*(1 - fy)), (0, 1, (1 - fx)*fy), (1, 1, fx*fy)):
            np.add.at(buf, (y0 + dy, x0 + dx), (w*k)[:, None]*col)
    def show(f):
        sky = np.zeros((H, W, 3), np.float32)
        halo = np.zeros((H, W, 3), np.float32)
        for t0, bx, by, col, R, kind, v, life, ph, drift in BURST:
            a = (f - t0) % TOTAL
            if a > TOTAL - 26:
                # still climbing
                k = (a - TOTAL + 26)/26.0
                for j in range(7):
                    kk = max(0.0, k - j*0.018)
                    ry = 262 - (262 - by)*(1 - (1 - kk)**2)
                    rx = bx + drift*(1 - kk)
                    splat(sky, np.array([rx]), np.array([ry]), C(255, 214, 160), np.array([0.9*(1 - j/7.0)]))
                continue
            if a > 200:
                continue
            tau = 2.8 if kind != "willow" else 4.0
            for j in range(0, 24 if kind == "willow" else 18):
                aa = a - j*2.6
                if aa < 0:
                    break
                r = R*(1 - np.exp(-aa/tau))
                px = bx + v[:, 0]*r
                py = by + v[:, 1]*r + 0.011*aa**2*(1.4 if kind == "willow" else 1.0)
                fade = np.clip(1 - aa/life, 0, 1)**1.1
                tw = 0.6 + 0.4*np.sin(ph + aa*1.7)
                w = fade*tw*(1 - j/(25.0 if kind == "willow" else 19.0))**1.6*1.8
                c = col*(0.78 + 0.2*np.exp(-aa/6.0)) + C(255, 255, 255)*(0.06 + 0.4*np.exp(-aa/4.0))
                splat(sky, px, py, c, w)
            hr = 30 + 1.05*R
            peak = (0.02 + 0.0011*R + 0.0012*max(R - 80, 0))*np.exp(-a/40.0) + 0.22*np.exp(-a/3.0)*(R > 80)
            if peak > 0.004:
                d2 = ((X - bx)**2 + (Y - by)**2)/hr**2
                halo += col*(1.05*peak*np.exp(-d2))[..., None]
        return sky, halo
    # ────────── snow, the slow kind ──────────
    FL = []
    for lay_, (n, sz, sp, c) in enumerate(((150, 1, 1, SN3), (90, 1, 2, SN), (40, 2, 3, SN2))):
        for _ in range(n):
            FL.append((rs.uniform(0, W), rs.uniform(0, H + 20), sz, sp, C(*c)*(0.5 + 0.18*lay_), rs.uniform(0, TAU), rs.uniform(1, 5)))
    def snow(img, f):
        for x0, y0, sz, sp, c, ph, am in FL:
            yy = (y0 + f*sp*(H + 20)/TOTAL) % (H + 20) - 10
            xx = (x0 + am*math.sin(TAU*f*2/N + ph)) % W
            yi, xi = int(yy), int(xx)
            img[max(yi, 0):max(yi + sz, 0), xi:xi + sz] = np.maximum(img[max(yi, 0):max(yi + sz, 0), xi:xi + sz], c)
    # ────────── when it all goes sideways for a second ──────────
    def state(f):
        if f < 298 or f >= 720:
            return 0.0
        if f < 322:
            return (f - 298)/24.0
        if f < 706:
            return 1.0
        return 1 - (f - 706)/14.0
    def glitch(f, a, b, p):
        r = np.random.RandomState(1000 + f)
        out = a.copy() if p < 0.5 else b.copy()
        for _ in range(r.randint(6, 14)):
            y0 = r.randint(0, H//4)*4
            y1 = min(H, y0 + 4*r.randint(1, 12))
            src = b if r.rand() < p else a
            out[y0:y1] = np.roll(src[y0:y1], r.randint(-30, 30), axis=1)
        for _ in range(r.randint(1, 3)):
            y0 = r.randint(0, H//4)*4
            x0 = r.randint(-W//2, W//2) if r.rand() < 0.5 else 0
            out[y0:y0 + 4*r.randint(1, 6), max(0, x0):x0 + r.randint(W//2, 2*W)] = C(214, 210, 222)*r.uniform(0.8, 1.05)
        for _ in range(r.randint(2, 7)):
            y0, x0 = r.randint(0, H), r.randint(0, W)
            out[y0:y0 + 2, x0:x0 + r.randint(6, 40)] = (C(255, 60, 70), C(80, 200, 255), C(240, 240, 255))[r.randint(3)]
        return out*(0.78 + 0.12*r.rand())
    # ────────── one frame ──────────
    def frame(f):
        f = f % TOTAL
        sky, halo = show(f)
        img = BACK.copy()
        for sx_, sy_, ph, b in STARS:
            img[sy_, sx_] += C(220, 220, 255)*b*(0.55 + 0.45*math.sin(TAU*f*3/N + ph))
        for xx, yy, ww, wh, c, ph in FLK:
            on = 0.5 + 0.5*math.sin(TAU*f*(2 + int(ph*3) % 4)/N + ph)
            img[yy:yy + wh, xx:xx + ww] = np.array(c, np.float32)/255*(0.25 + 0.75*(on > 0.35))
        img = img + sky*SKY[..., None] + halo*LIT
        img = img*(1 - FA[..., 3:]) + (FA[..., :3] + halo*0.22)*FA[..., 3:] + GLOW
        for xx, yy, k, ph in TL:
            b = 0.55 + 0.45*math.sin(TAU*f*4/N + ph*3)
            xi, yi = int(xx), int(yy)
            img[yi:yi + 2, xi:xi + 2] = LIGHT[k]*b + img[yi:yi + 2, xi:xi + 2]*(1 - b)
        img = img + C(255, 186, 90)*STARGLOW*0.55*(0.85 + 0.15*math.sin(TAU*f*3/N))
        img = img*(1 - STAR) + C(255, 222, 120)*STAR
        p = state(f)
        out = []
        for s in ((0, 1) if 0 < p < 1 else (int(p),)):
            o = img
            if s == 0:
                o = o*(1 - P[0][..., 3:]) + P[0][..., :3]*P[0][..., 3:]
            o = o*(1 - BA[..., 3:]) + BA[..., :3]*BA[..., 3:]
            if s == 1:
                o = o*(1 - P[1][..., 3:]) + P[1][..., :3]*P[1][..., 3:]
            snow(o, f)
            out.append(o)
        if len(out) == 2:
            o = glitch(f, out[0], out[1], p)
        elif 443 <= f < 448:
            o = glitch(f, out[0], out[0], 0)
            if f < 446:
                o[176 + 4*(f - 443):188 + 4*(f - 443)] = C(236, 234, 242)
        else:
            o = out[0]
        o = o + BAY[..., None]*0.012
        return (np.clip(o, 0, 1)*255).astype(np.uint8)
    return frame, TOTAL
