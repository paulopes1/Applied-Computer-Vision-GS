import numpy as np
from PIL import Image
import random
from pathlib import Path

random.seed(42)
np.random.seed(42)

BASE_DIR = Path(__file__).parent.parent / "data"
CLASSES  = ["vegetation", "bare_soil", "water", "built_up"]
IMG_SIZE = 64
N_PER_CLASS = 600
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


def noise(img, sigma=15):
    return np.clip(img + np.random.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def tex(strength=0.4):
    t = np.random.uniform(-35, 35, (6, 6))
    return np.array(Image.fromarray(t.astype(np.float32))
                    .resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)) * strength


def shadow(img, p=0.25):
    if random.random() > p: return img
    x0 = random.randint(0, IMG_SIZE//2)
    w  = random.randint(12, 40)
    out = img.astype(np.float32)
    out[:, x0:x0+w] *= random.uniform(0.35, 0.65)
    return np.clip(out, 0, 255).astype(np.uint8)


def generate_vegetation(idx):
    img = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.float32)
    t = idx % 5
    if t == 0:   r,g,b = ri(30,60),   ri(90,135),  ri(25,55)    # densa saudável
    elif t == 1: r,g,b = ri(100,145), ri(110,145), ri(40,70)    # SECA — quase solo
    elif t == 2: r,g,b = ri(60,100),  ri(85,120),  ri(35,65)    # rala — misto
    elif t == 3: r,g,b = ri(15,40),   ri(50,85),   ri(15,35)    # sombra densa
    else:        r,g,b = ri(80,120),  ri(105,140), ri(50,85)    # pastagem — quase built

    img[:,:,0]=r; img[:,:,1]=g; img[:,:,2]=b

    # manchas de dossel
    for _ in range(random.randint(5,18)):
        cx,cy = ri(4,60), ri(4,60)
        rad   = ri(3,14)
        delta = random.choice([-1,1]) * ri(18,50)
        yy,xx = np.ogrid[:IMG_SIZE,:IMG_SIZE]
        mask  = (xx-cx)**2+(yy-cy)**2 <= rad**2
        img[:,:,1][mask] = np.clip(img[:,:,1][mask]+delta, 15, 200)
        img[:,:,0][mask] = np.clip(img[:,:,0][mask]+delta*0.45, 5, 160)

    for c in range(3): img[:,:,c] = np.clip(img[:,:,c]+tex(0.35), 0, 255)
    return shadow(noise(img.astype(np.uint8), sigma=ri(12,22)), p=0.25)


def generate_bare_soil(idx):
    img = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.float32)
    t = idx % 5
    if t == 0:   r,g,b = ri(150,188), ri(120,158), ri(78,108)   # seco claro
    elif t == 1: r,g,b = ri(75,112),  ri(68,98),   ri(52,82)    # ÚMIDO — quase built
    elif t == 2: r,g,b = ri(150,195), ri(82,118),  ri(52,78)    # avermelhado
    elif t == 3: r,g,b = ri(108,148), ri(108,143), ri(58,88)    # pós-colheita — quase veg
    else:        r,g,b = ri(88,125),  ri(82,115),  ri(60,90)    # arenoso escuro

    img[:,:,0]=r; img[:,:,1]=g; img[:,:,2]=b

    # fissuras
    for _ in range(random.randint(0,8)):
        x0,y0 = ri(0,IMG_SIZE), ri(0,IMG_SIZE)
        ang = random.uniform(0, np.pi); length = ri(8,30)
        for t2 in range(length):
            xi,yi = int(x0+t2*np.cos(ang)), int(y0+t2*np.sin(ang))
            if 0<=xi<IMG_SIZE and 0<=yi<IMG_SIZE:
                img[yi,xi] *= random.uniform(0.40,0.62)

    for c in range(3): img[:,:,c] = np.clip(img[:,:,c]+tex(0.45), 0, 255)
    return shadow(noise(img.astype(np.uint8), sigma=ri(12,24)), p=0.18)


def generate_water(idx):
    img = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.float32)
    t = idx % 5
    if t == 0:   r,g,b = ri(8,35),   ri(55,95),   ri(140,200)  # limpa azul
    elif t == 1: r,g,b = ri(78,118), ri(92,128),  ri(88,128)   # TURVA — quase solo
    elif t == 2: r,g,b = ri(20,55),  ri(88,128),  ri(78,118)   # algas — quase veg
    elif t == 3: r,g,b = ri(88,128), ri(98,138),  ri(118,158)  # reflexo nublado — quase built
    else:        r,g,b = ri(12,45),  ri(65,105),  ri(155,210)  # profunda escura

    img[:,:,0]=r; img[:,:,1]=g; img[:,:,2]=b

    freq = random.uniform(0.8,3.8); amp = random.uniform(4,20)
    for row in range(IMG_SIZE):
        wave = amp*np.sin(2*np.pi*freq*row/IMG_SIZE + random.uniform(0,6.28))
        img[row,:,2] = np.clip(img[row,:,2]+wave, 0, 255)
        img[row,:,1] = np.clip(img[row,:,1]+wave*0.35, 0, 255)

    for _ in range(random.randint(0,5)):
        cx,cy = ri(5,59),ri(5,59); rad=ri(1,5)
        yy,xx = np.ogrid[:IMG_SIZE,:IMG_SIZE]
        img[(xx-cx)**2+(yy-cy)**2<=rad**2] = np.clip(
            img[(xx-cx)**2+(yy-cy)**2<=rad**2]+ri(40,90), 0, 255)

    return shadow(noise(img.astype(np.uint8), sigma=ri(6,16)), p=0.15)


def generate_built_up(idx):
    img = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.float32)
    t = idx % 5
    if t == 0:   base=ri(108,152); img[:,:]=base                  # industrial cinza
    elif t == 1: base=ri(58,92);   img[:,:]=base                  # ASFALTO — quase solo úmido
    elif t == 2: base=ri(158,208); img[:,:]=base                  # telhado claro — quase nuvem
    elif t == 3:                                                   # residencial+veg — quase veg
        base=ri(88,128); img[:,:,0]=base; img[:,:,1]=base+ri(10,32); img[:,:,2]=base-ri(5,22)
    else:        base=ri(128,168); img[:,:]=base                  # concreto médio

    img = np.clip(img + np.random.normal(0,8,(IMG_SIZE,IMG_SIZE,3)), 0, 255)

    # grade urbana
    sp = ri(7,17); rw = ri(1,3)
    rc = float(img[0,0,0]) * random.uniform(0.42,0.62)
    for i in range(0,IMG_SIZE,sp):
        img[max(0,i-rw):i+rw+1,:] = rc
        img[:,max(0,i-rw):i+rw+1] = rc

    for _ in range(ri(4,15)):
        bx,by=ri(1,IMG_SIZE-14),ri(1,IMG_SIZE-14)
        bw,bh=ri(4,14),ri(4,14)
        eh=min(bh,IMG_SIZE-by); ew=min(bw,IMG_SIZE-bx)
        img[by:by+eh,bx:bx+ew] = ri(90,220)+np.random.normal(0,6,(eh,ew,3))

    img = np.clip(img,0,255)
    return shadow(noise(img.astype(np.uint8), sigma=ri(10,22)), p=0.20)


def ri(a,b): return random.randint(a,b)

GENERATORS = {"vegetation":generate_vegetation,"bare_soil":generate_bare_soil,
              "water":generate_water,"built_up":generate_built_up}

def main():
    print("Gerando dataset v3 (overlap espectral severo)...")
    for cls in CLASSES:
        idxs = list(range(N_PER_CLASS)); random.shuffle(idxs)
        n_tr=int(N_PER_CLASS*0.70); n_v=int(N_PER_CLASS*0.15)
        splits_map={"train":idxs[:n_tr],"val":idxs[n_tr:n_tr+n_v],"test":idxs[n_tr+n_v:]}
        for split,sidxs in splits_map.items():
            d=BASE_DIR/split/cls; d.mkdir(parents=True,exist_ok=True)
            for f in d.glob("*.png"): f.unlink()
            for i,idx in enumerate(sidxs):
                Image.fromarray(GENERATORS[cls](idx)).save(d/f"{cls}_{split}_{i:04d}.png")
        print(f"  {cls}: OK")
    print(f"\nTotal: {N_PER_CLASS*len(CLASSES)} imgs | 4 classes | v3 harder")

if __name__=="__main__": main()