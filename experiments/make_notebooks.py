"""Build the self-contained Colab notebooks from the scripts of this repository.

The scripts stay the single source: every notebook carries a copy of the modules it needs in %%writefile cells,
so that it runs on Colab without cloning the repository. Run this file again after changing a script.
"""
import base64, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
md = lambda s: dict(cell_type='markdown', metadata={}, source=s.strip('\n').splitlines(True))
def code(s, hidden=False):
    return dict(cell_type='code', metadata=dict(cellView='form', jupyter=dict(source_hidden=True)) if hidden else {}, execution_count=None, outputs=[], source=s.strip('\n').splitlines(True))

PKG = ['twingsd/' + n for n in ('operators.py', 'twin.py', 'local.py', 'calibration.py', 'fusion.py', 'baselines.py', '__init__.py')]
def embed(*files):
    return [code(f'%%writefile {f}\n' + ((ROOT/f).read_text().strip() or '# paquet Python'), hidden=True) for f in files]

SETUP = '''
# ---- 1. Paramètres et dossiers
import os, sys, json, subprocess
from pathlib import Path
try:
    from google.colab import drive
    drive.mount('/content/drive'); COLAB = True
except ImportError:
    COLAB = False
TRAVAIL = '/content/Seed-Twin-GSD' if COLAB else os.path.abspath('Seed-Twin-GSD')            # code et images (temporaire)
SORTIE  = '/content/drive/MyDrive/Seed-Twin-GSD' if COLAB else os.path.abspath('sorties')    # résultats conservés
@@EXTRA@@
for d in ('twingsd', 'experiments', 'data'): os.makedirs(f'{TRAVAIL}/{d}', exist_ok=True)
os.makedirs(SORTIE, exist_ok=True); os.chdir(TRAVAIL)
sys.path.insert(0, TRAVAIL); os.environ['PYTHONPATH'] = TRAVAIL
def sh(cmd):
    """Lance une commande, affiche sa sortie au fil de l'eau et s'arrête si elle échoue."""
    print('$', cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for l in p.stdout: print(l, end='', flush=True)
    if p.wait(): raise RuntimeError(f'échec ({p.returncode}) : {cmd}')
print('code :', TRAVAIL, '| résultats :', SORTIE)
'''
setup = lambda extra='': code(SETUP.replace('@@EXTRA@@', extra.strip('\n')))
CODE = md('## Code\nLes cellules suivantes écrivent les modules Python. Elles sont repliées : exécutez-les, dépliez-les pour lire ou modifier le code.')

IMAGES = '''
# ---- Images UCMerced et RSSCN7
if not Path('UCM').exists():
    sh('git clone -q --depth 1 https://github.com/Anshika-Goyal14/Satellite-Land-Use-Image-Classifier-.git UCM')   # copie publique, 2 100 images
if not Path('RSSCN7').exists():
    sh('git clone -q --depth 1 https://github.com/palewithout/RSSCN7.git RSSCN7')                                    # dépôt officiel
RACINE = dict(ucm='UCM/UCMerced_LandUse/Images', rss='RSSCN7')
for d, f in (('ucm', 'data/ucmerced_x4.txt'), ('rss', 'data/rsscn7_x4.txt')):
    L = [f'{TRAVAIL}/{RACINE[d]}/{l.strip()}' for l in open(f) if l.strip()]
    absents = [l for l in L if not os.path.exists(l)]
    assert not absents, f'images absentes : {absents[:3]}'
    open(f'{d}.txt', 'w').write('\\n'.join(L) + '\\n'); print(d, len(L), 'images')
'''

def nb01():
    return [md('''
# 1 · Génération : ResShift et SwinIR (×4)

Tire **4 graines par image** avec deux versions de ResShift (B : bicubique, R : dégradations réelles), en pleine résolution et à résolution réduite (protocole de Wald), puis calcule SwinIR.

- **Exécution → Modifier le type d'exécution → GPU**.
- Commencer avec `N = 4`, puis mettre `N = 105` pour refaire le papier.
- Les images déjà faites sont sautées : après une coupure, relancez simplement le notebook.
- Suite : notebook 2.
'''), setup('''
N = 4          # images par jeu : 4 pour essayer, 105 pour le papier (prendre un multiple de 4 pour les essais)
'''), CODE, *embed('twingsd/operators.py', 'twingsd/twin.py', 'twingsd/local.py', 'twingsd/calibration.py', 'twingsd/fusion.py', 'twingsd/baselines.py', 'twingsd/__init__.py',
                   'experiments/__init__.py', 'experiments/common.py', 'experiments/generate_resshift.py', 'experiments/generate_swinir.py', 'data/ucmerced_x4.txt', 'data/rsscn7_x4.txt'),
    md('## Dépendances, images et poids'), code('''
if COLAB: sh('pip install -q timm einops omegaconf loralib loguru')
import torch
print('torch', torch.__version__, '| GPU :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'AUCUN (très lent)')
'''), code(IMAGES), code('''
# ---- Codes officiels et poids publiés, avec contrôle de l'empreinte
import hashlib
for r in ('zsyOAOA/ResShift', 'JingyunLiang/SwinIR'):
    if not Path(r.split('/')[1]).exists(): sh(f'git clone -q --depth 1 https://github.com/{r}.git')
os.makedirs('poids', exist_ok=True)
RS, SW = 'https://github.com/zsyOAOA/ResShift/releases/download/v2.0/', 'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/'
POIDS = {'resshift_bicsrx4_s4.pth': (RS, 'b160efec2440b6ee858230cae5587eb1987e1dc17181e7caf6d2067fc8f656bd'),
         'resshift_realsrx4_s4_v3.pth': (RS, '878da888bbbe10b8b0d4ff179c2de3059fd8a4cf2c705942a77a7f3b23ea1efd'),
         'autoencoder_vq_f4.pth': (RS, 'e967eaa2c380152811c53e312990d6967a8a957c4f7590f19490ec72110b2889'),
         '001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth': (SW, '4e78e33f22c1aa8a773db0cf4a7381bae97c2362c717f155439ebc690cbd9215')}
for f, (url, attendu) in POIDS.items():
    if not Path('poids', f).exists(): sh(f'curl -sSfL -o poids/{f} {url}{f}')
    h = hashlib.sha256()
    with open(f'poids/{f}', 'rb') as d:
        for b in iter(lambda: d.read(1 << 20), b''): h.update(b)
    assert h.hexdigest() == attendu, f'{f} : fichier corrompu, supprimez-le et relancez'
    print('ok', f)
'''), md('## Tirage des échantillons'), code('''
B, R = 'resshift_bicsrx4_s4.pth', 'resshift_realsrx4_s4_v3.pth'
def resshift(jeu, poids, sortie, option=''):
    sh(f'python -W ignore -m experiments.generate_resshift --list {jeu}.txt --resshift ResShift --ckpt poids/{poids} '
       f'--vq poids/autoencoder_vq_f4.pth --out "{SORTIE}/samples/{sortie}" --stop {N} {option}')
for jeu, poids, nom in (('ucm', B, 'ucm_bic'), ('rss', B, 'rss_bic'), ('ucm', R, 'ucm_real')):
    resshift(jeu, poids, nom); resshift(jeu, poids, nom + '_red', '--reduced')
'''), code('''
for jeu in ('ucm', 'rss'):
    sh(f'python -W ignore -m experiments.generate_swinir --list {jeu}.txt --swinir SwinIR --ckpt poids/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth --out "{SORTIE}/samples/{jeu}_swin" --stop {N}')
for d in sorted(Path(SORTIE, 'samples').iterdir()): print(f'{d.name:14s}', len(list(d.glob('*.npy'))), 'images')
'''), md('## Coup d\'œil : deux graines, deux images différentes'), code('''
import numpy as np, matplotlib.pyplot as plt
from experiments.common import read_hr
f = open('ucm.txt').readline().strip(); g = np.load(f'{SORTIE}/samples/ucm_bic/{Path(f).stem}.npy').astype(float)
fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
for a, x, t in zip(ax, (g[0], g[1], np.abs(g[0] - g[1])*4, read_hr(f, 4)), ('graine 1', 'graine 2', 'différence × 4', 'HR')):
    a.imshow(np.clip(x, 0, 255).astype(np.uint8).transpose(1, 2, 0)); a.set_title(t); a.axis('off')
plt.show()
''')]

def nb02():
    return [md('''
# 2 · Évaluation : borne, exposant κ, GSD de confiance et fusion

Reprend les échantillons du notebook 1 et calcule **tous les chiffres du papier**. Pas besoin de GPU.

Les graines 1 et 2 sont les jumelles. La graine 3 sert seulement à mesurer la vérité.
'''), setup(), CODE, *embed(*PKG, 'experiments/__init__.py', 'experiments/common.py', 'experiments/evaluate.py', 'experiments/summarize.py', 'experiments/fusion_eval.py', 'experiments/check_fourier.py', 'data/ucmerced_x4.txt', 'data/rsscn7_x4.txt'),
    md('## Images'), code(IMAGES), md('## Borne, κ et GSD de confiance'), code('''
import numpy as np, pandas as pd
from experiments import evaluate, summarize, fusion_eval
RES = f'{SORTIE}/results'; os.makedirs(RES, exist_ok=True)
CONF = {'ucm_bic': 'UCMerced, ResShift-B', 'rss_bic': 'RSSCN7, ResShift-B', 'ucm_real': 'UCMerced, ResShift-R'}
for c in CONF:
    D = evaluate.main(['--list', f'{c[:3]}.txt', '--samples', f'{SORTIE}/samples/{c}', '--reduced', f'{SORTIE}/samples/{c}_red', '--out', f'{RES}/{c}.npz'])
    print(c, len(D['name']), 'images')
S = summarize.main([f'{RES}/{c}.npz' for c in CONF] + ['--out', f'{RES}/summary.json'])
'''), code('''
T = pd.DataFrame({CONF[c]: {
    'images': s['n'],
    'κ ajusté avec HR': '%.2f [%.2f ; %.2f]' % (s['kappa_hr'], *s['kappa_hr_ci']),
    'κ ajusté sur LR seulement': '%.2f' % s['kappa_wald'],
    'dépassements de la borne (4 graines)': '%.2f %%' % (100*s['bound_violations_all_seeds']),
    'GSD de confiance sans HR : corrélation de rang': '%.2f' % s['gsd']['wald']['spearman'],
    'GSD de confiance sans HR : erreur moyenne': '%.1f %%' % s['gsd']['wald']['mape'],
    'netteté spectrale : corrélation de rang': '%.2f' % s['gsd']['sharpness']['spearman'],
    'écart-type entre graines : corrélation de rang': '%.2f' % s['gsd']['seed_std']['spearman'],
    'GSD mesuré / GSD nominal (médiane)': '%.1f' % s['measured_gsd']['median'],
    'AUC locale, jumelles': '%.2f' % s['local']['auc']['twin'],
    'AUC locale, écart-type entre graines': '%.2f' % s['local']['auc']['seed_std']} for c, s in S.items()})
T
'''), md('## Fusion avec le bicubique et SwinIR'), code('''
for jeu in ('ucm', 'rss'):
    print('\\n' + jeu.upper())
    fusion_eval.main(['--list', f'{jeu}.txt', '--samples', f'{SORTIE}/samples/{jeu}_bic', '--regression', f'{SORTIE}/samples/{jeu}_swin',
                      '--kappa', str(S[f'{jeu}_bic']['kappa_wald']), '--out', f'{RES}/fusion_{jeu}.csv'])
'''), md('## Contrôle : Fourier fenêtré au lieu de la DCT'), code('''
faits = [l for l in open('ucm.txt') if Path(SORTIE, 'samples/ucm_bic', Path(l.strip()).stem + '.npy').exists()]
open('ucm_faits.txt', 'w').writelines(faits)
sh(f'python -m experiments.check_fourier --list ucm_faits.txt --samples "{SORTIE}/samples/ucm_bic" --out "{RES}/check_fourier.json"')
''')]

def nb03():
    return [md('''
# 3 · Figures et tableaux du papier

Dessine les 4 figures (PDF vectoriels) et écrit les 2 tableaux LaTeX, à partir des résultats du notebook 2.

La figure 1 et la figure 3 utilisent des scènes précises : il faut avoir lancé le notebook 1 avec `N = 105`.
'''), setup(), CODE, *embed(*PKG, 'experiments/__init__.py', 'experiments/common.py', 'experiments/summarize.py', 'experiments/figures.py', 'experiments/make_tables.py', 'data/ucmerced_x4.txt', 'data/rsscn7_x4.txt'),
    md('## Images'), code(IMAGES), code('''
import numpy as np
import io
from IPython.display import Image, display
from experiments import figures as F
plt = F.plt; plt.rcParams.update(F.RC)
RES, FIG = f'{SORTIE}/results', f'{SORTIE}/paper/figures'; os.makedirs(FIG, exist_ok=True)
S = json.load(open(f'{RES}/summary.json')); D = {n: dict(np.load(f'{RES}/{n}.npz')) for n in S}
k = S['ucm_bic']['kappa_wald']; chemin = {Path(l.strip()).stem: l.strip() for l in open('ucm.txt')}; ECH = f'{SORTIE}/samples/ucm_bic'
def montrer(fig):
    b = io.BytesIO(); fig.savefig(b, format='png', dpi=200); display(Image(b.getvalue())); plt.close(fig)
for s in ('harbor58', 'airplane54', 'agricultural08'):
    assert Path(ECH, s + '.npy').exists(), f'{s} manque : relancez le notebook 1 avec N = 105'
'''), md('### Figure 1 : principe'), code('''
fig, v = F.fig_concept(chemin['harbor58'], ECH, k, (192, 256, 160, 224), .3, f'{FIG}/fig1_concept.pdf')
json.dump({a: float(b) for a, b in v.items()}, open(f'{RES}/fig1_values.json', 'w')); montrer(fig)
'''), md('### Figure 2 : borne, loi en $R^\\kappa$, GSD de confiance'), code("montrer(F.fig_law(D, S, f'{FIG}/fig2_law.pdf'))"),
    md('### Figure 3 : cartes de GSD de confiance'), code("montrer(F.fig_maps([(chemin[n], ECH, k) for n in ('airplane54', 'harbor58', 'agricultural08')], .3, f'{FIG}/fig3_maps.pdf'))"),
    md('### Figure 4 : détection du détail non fiable'), code("montrer(F.fig_auc(S, f'{FIG}/fig4_auc.pdf'))"),
    md('### Tableaux LaTeX'), code('''
sh(f'python -m experiments.make_tables --results "{RES}" --out "{SORTIE}/paper/tables"')
for t in sorted(Path(SORTIE, 'paper/tables').glob('*.tex')): print('%%', t.name); print(t.read_text())
print('Copiez', f'{SORTIE}/paper', 'dans le dossier du papier (Overleaf).')
''')]

def nb04():
    demo = {n: base64.b64encode((ROOT/'data/demo'/n).read_bytes()).decode() for n in ('harbor58_lr.png', 'harbor58_seed1.png', 'harbor58_seed2.png')}
    return [md('''
# 4 · Démonstration : le GSD de confiance de vos propres images

Donnez **deux images super-résolues à partir du même LR, avec deux graines différentes**. Le notebook renvoie le GSD de confiance et sa carte (GeoTIFF en mètres, géoréférencé si votre image l'est).

Il fonctionne tel quel avec un exemple intégré. Pas besoin de GPU.
'''), setup('''
# Vos fichiers (PNG ou GeoTIFF 8 bits) ; None = exemple intégré
PRODUIT, JUMELLE, LR = None, None, None
SCALE = 4        # facteur d'agrandissement
GSD   = 0.3      # GSD nominal du produit, en mètres
KAPPA = 2.50     # propre au générateur : 2.50 = ResShift-B ; sinon, l'ajuster avec le notebook 5
'''), CODE, *embed(*PKG, 'twingsd/cli.py'), code('exemple = ' + json.dumps(demo) + '''
import base64
if PRODUIT is None:
    for n, b in exemple.items(): open(n, 'wb').write(base64.b64decode(b))
    PRODUIT, JUMELLE, LR = 'harbor58_seed1.png', 'harbor58_seed2.png', 'harbor58_lr.png'
if COLAB: sh('pip install -q rasterio')
''', hidden=True), md('## Résultat'), code('''
from twingsd.cli import main, read
CARTE = f'{SORTIE}/gsd_de_confiance.tif'
r = main(['--product', PRODUIT, '--twin', JUMELLE, '--scale', str(SCALE), '--gsd', str(GSD), '--kappa', str(KAPPA), '--map', CARTE] + (['--lr', LR] if LR else []))
print(f"\\nAffichée à {GSD} m, cette image est fiable jusqu'à {r['trusted_gsd']:.2f} m (LR : {GSD*SCALE:.2f} m).")
'''), code('''
import numpy as np, matplotlib.pyplot as plt
from PIL import Image
a, b = read(PRODUIT)[0], read(JUMELLE)[0]; m = np.asarray(Image.open(CARTE), dtype=float)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for q, x, t in zip(ax, (a, b), ('produit (graine 1)', 'jumelle (graine 2)')): q.imshow(np.clip(x, 0, 255).astype(np.uint8).transpose(1, 2, 0)); q.set_title(t); q.axis('off')
im = ax[2].imshow(m, cmap='viridis_r', vmin=GSD, vmax=GSD*SCALE); ax[2].set_title('GSD de confiance'); ax[2].axis('off')
fig.colorbar(im, ax=ax[2], label='mètres (petit = fiable)'); plt.show()
''')]

def nb05():
    return [md('''
# 5 · StableSR-Turbo : calibration par mosaïque et transfert de κ

Applique la méthode à **StableSR-Turbo**, sur AID et sur les 105 images UCMerced du papier, puis compare trois façons de choisir κ :

1. **Ancienne calibration, sans HR** : chaque image réduite est donnée seule. StableSR l'agrandit jusqu'à 512 pixels, donc beaucoup plus que dans son usage réel.
2. **Calibration par mosaïque, sans HR** : les images réduites sont assemblées dans une image de la taille d'une vraie entrée LR. StableSR travaille alors avec le même agrandissement qu'en usage réel.
3. **Transfert** : κ est ajusté avec HR sur l'autre jeu, puis appliqué ici sans HR.

Prévoir un GPU d'au moins 12 Go. Les images déjà générées sur Drive sont réutilisées.
'''), setup('''
SCALE      = 4                              # 2, 3 ou 4
JEUX       = ['AID', 'UCMerced']            # les deux sont nécessaires pour le transfert
PAR_CLASSE = 2                              # AID : images par classe ; 0 = tout le dossier
N_UCM      = 105                            # UCMerced : 105 = les images du papier ; 8 pour essayer
GRAINES    = [1, 2, 3]                      # au moins trois graines différentes
PROJET     = '/content/drive/MyDrive/Super-Resolution-Project'
HR_AID     = f'{PROJET}/test-AID-dataset/HR'
CKPT       = f'{PROJET}/models/StableSR/stablesr_turbo.ckpt'    # à adapter
VQGAN      = f'{PROJET}/models/StableSR/vqgan_cfw_00011.ckpt'   # à adapter
CAS        = {j: f'{SORTIE}/stablesr_{j}_x{SCALE}' for j in JEUX}
SIZE       = {'AID': 0, 'UCMerced': 255 if SCALE == 3 else 256}  # AID : image entière
for f in (HR_AID, CKPT, VQGAN): assert os.path.exists(f), f'introuvable : {f}'
'''), CODE, *embed(*PKG, 'experiments/__init__.py', 'experiments/common.py', 'experiments/prepare_lr.py', 'experiments/mosaic.py', 'experiments/collect.py', 'experiments/evaluate.py', 'experiments/summarize.py', 'data/ucmerced_x4.txt'),
    md('## Entrées LR et mosaïques'), code('''
from experiments import prepare_lr, mosaic, collect, evaluate, summarize
if not Path('UCM').exists():
    sh('git clone -q --depth 1 https://github.com/Anshika-Goyal14/Satellite-Land-Use-Image-Classifier-.git UCM')   # copie publique, 2 100 images
open('ucm.txt', 'w').write('\\n'.join(f'{TRAVAIL}/UCM/UCMerced_LandUse/Images/{l.strip()}' for l in open('data/ucmerced_x4.txt').readlines()[:N_UCM]))
SOURCE = {'AID': ['--hr', HR_AID, '--per-class', str(PAR_CLASSE)], 'UCMerced': ['--list', 'ucm.txt']}
for j in JEUX:
    prepare_lr.main([*SOURCE[j], '--out', f'{CAS[j]}/in', '--scale', str(SCALE), '--size', str(SIZE[j])])
    mosaic.main(['build', '--input', f'{CAS[j]}/in', '--scale', str(SCALE)])
'''), code('''
# ---- Contrôle visuel : une vraie entrée LR et une mosaïque ont la même taille
import matplotlib.pyplot as plt
from PIL import Image
fig, ax = plt.subplots(1, 2*len(JEUX), figsize=(4*len(JEUX)*1.7, 3.6), squeeze=False)
for k, j in enumerate(JEUX):
    for a, d in zip(ax[0, 2*k:2*k + 2], ('LR', 'LR_mosaic')):
        im = Image.open(sorted(Path(CAS[j], 'in', d).glob('*.png'))[0]); a.imshow(im, interpolation='nearest'); a.axis('off')
        a.set_title(f'{j}, {"entrée LR" if d == "LR" else "mosaïque"}\\n{im.width} px, agrandie ×{max(512/min(im.size), SCALE):.1f}')
plt.show()
'''), md('''
## StableSR-Turbo : installation
StableSR date de 2023 et ne marche pas avec les versions récentes de Python et de PyTorch de Colab. Cette cellule lui crée un environnement séparé (Python 3.10, PyTorch 2.5.1). Colab n'est pas modifié. Compter quelques minutes, une fois par session.
'''), code('''
VENV, PY = f'{TRAVAIL}/env_stablesr', f'{TRAVAIL}/env_stablesr/bin/python'
PAQUETS = ('torch==2.5.1 torchvision==0.20.1 numpy==1.26.4 setuptools==69.5.1 pytorch-lightning==1.9.5 torchmetrics==0.11.4 omegaconf==2.3.0 '
           'einops==0.8.0 open_clip_torch==2.20.0 transformers==4.40.2 huggingface_hub==0.36.2 kornia==0.7.3 opencv-python-headless==4.10.0.84 '
           'scipy==1.13.1 scikit-learn==1.5.2 scikit-image==0.24.0 matplotlib==3.9.2 pillow==10.4.0 tqdm requests pyyaml lmdb ftfy regex')
if not Path(VENV, 'pret').exists():
    if COLAB: sh('pip install -q uv')
    sh(f'uv venv -q --clear --python 3.10 {VENV}')
    sh(f'uv pip install -q --python {PY} {PAQUETS}')
    Path(VENV, 'pret').touch()
for d, url in (('StableSR', 'IceClear/StableSR'), ('CLIP', 'openai/CLIP'), ('taming-transformers', 'CompVis/taming-transformers')):
    if not Path(d).exists(): sh(f'git clone -q --depth 1 https://github.com/{url}.git')
def remplacer(f, a, b):
    t = Path(f).read_text()
    assert a in t or b in t, f'{f} a changé : {a}'
    Path(f).write_text(t.replace(a, b))
# module supprimé de torchvision ; perte d'entraînement inutile ici (évite de télécharger VGG) ; lecture des poids économe en mémoire
remplacer('StableSR/basicsr/data/degradations.py', 'torchvision.transforms.functional_tensor', 'torchvision.transforms.functional')
remplacer('StableSR/configs/autoencoder/autoencoder_kl_64x64x4_resi.yaml', 'ldm.modules.losses.LPIPSWithDiscriminator', 'torch.nn.Identity')
SCRIPT = 'scripts/sr_val_ddpm_text_T_vqganfin_oldcanvas_tile.py'
remplacer(f'StableSR/{SCRIPT}', 'torch.load(ckpt, map_location="cpu")', 'torch.load(ckpt, map_location="cpu", mmap=__import__("zipfile").is_zipfile(ckpt))')
ENV = f'MPLBACKEND=agg PYTHONPATH={TRAVAIL}/StableSR:{TRAVAIL}/CLIP:{TRAVAIL}/taming-transformers'
sh(f'cd StableSR && {ENV} {PY} -W ignore -c "import ldm.models.diffusion.ddpm, ldm.modules.encoders.modules, ldm.modules.diffusionmodules.openaimodel" && echo "StableSR : imports corrects"')
sh(f'{PY} -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else \\'AUCUN GPU : Exécution > Modifier le type\\')"')
'''), md('''
## StableSR-Turbo : génération
Une exécution par graine et par résolution. Les images déjà faites sont sautées : après une coupure, relancez la cellule. La première fois, le modèle de texte OpenCLIP (environ 4 Go) est téléchargé.
'''), code('''
import shutil
os.makedirs('poids', exist_ok=True); LOCAL = {}
for f in (CKPT, VQGAN):                                             # copie locale : bien plus rapide que Drive, relu 6 fois
    LOCAL[f] = f'{TRAVAIL}/poids/{os.path.basename(f)}'
    if not os.path.exists(LOCAL[f]) or os.path.getsize(LOCAL[f]) != os.path.getsize(f): print('copie', f); shutil.copy(f, LOCAL[f])
def generer(cmd):
    \"\"\"Comme sh, mais n'affiche que la progression ; tout le texte est montré si la commande échoue.\"\"\"
    p = subprocess.Popen(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT); tout = []
    for l in p.stdout:
        tout.append(l)
        if l.startswith('Sampling:'): print('\\r' + l.strip(), end='', flush=True)
    print()
    if p.wait(): print(''.join(l[:300] for l in tout if not l.startswith('Sampling'))[-6000:]); raise RuntimeError(f'échec ({p.returncode}) : {cmd}')
for j in JEUX:
    for part in ('LR', 'LR_mosaic'):
        noms = {p.name for p in Path(CAS[j], 'in', part).glob('*.png')}
        for s in GRAINES:
            sortie = Path(CAS[j], f'{part}_seed{s}')
            reste = noms - {p.name for p in sortie.glob('*.png')}
            print(f'{j} | {part} | graine {s} : {len(reste)} images à générer sur {len(noms)}')
            if reste:
                generer(f'cd StableSR && {ENV} {PY} -W ignore {SCRIPT} --config configs/stableSRNew/v2-finetune_text_T_512.yaml '
                   f'--ckpt "{LOCAL[CKPT]}" --vqgan_ckpt "{LOCAL[VQGAN]}" --init-img "{CAS[j]}/in/{part}" --outdir "{sortie}" '
                   f'--ddpm_steps 4 --dec_w 0.5 --seed {s} --n_samples 1 --colorfix_type wavelet --upscale {SCALE}')
'''), md('## Évaluation'), code('''
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore', message='An input array is constant')
NOM = {'AID': 'aid_stablesr', 'UCMerced': 'ucm_stablesr'}; ANCIEN = {}
for j in JEUX:
    c = CAS[j]
    collect.main(['--seeds', *[f'{c}/LR_seed{s}' for s in GRAINES], '--lr', f'{c}/in/LR', '--scale', str(SCALE), '--out', f'{c}/samples'])
    mosaic.main(['split', '--input', f'{c}/in', '--scale', str(SCALE), '--seeds', *[f'{c}/LR_mosaic_seed{s}' for s in GRAINES], '--out', f'{c}/reduced_mosaic'])
    base = ['--list', f'{c}/in/list.txt', '--samples', f'{c}/samples', '--scale', str(SCALE), '--size', str(SIZE[j])]
    evaluate.main([*base, '--reduced', f'{c}/reduced_mosaic', '--out', f'{c}/{NOM[j]}.npz'])
    noms = [Path(l.strip()).stem for l in open(f'{c}/in/list.txt') if l.strip()]
    if all(Path(c, 'reduced', n + '.npy').exists() for n in noms):          # résultats de l'ancienne calibration, s'ils sont là
        ANCIEN[j] = evaluate.main([*base, '--reduced', f'{c}/reduced', '--out', f'{c}/{NOM[j]}_ancien.npz'])
S = summarize.main([f'{CAS[j]}/{NOM[j]}.npz' for j in JEUX] + ['--out', f'{SORTIE}/stablesr_x{SCALE}_summary.json'])
A = {j: summarize.analyse(d) for j, d in ANCIEN.items()}
json.dump({NOM[j]: a for j, a in A.items()}, open(f'{SORTIE}/stablesr_x{SCALE}_ancienne_calibration.json', 'w'), indent=1)
'''), md('## Résultat'), code('''
lignes = []
def ligne(j, methode, hr, kappa, r):
    lignes.append({'jeu': j, 'choix de κ': methode, 'images HR utilisées': hr, 'κ': kappa, 'corrélation de rang': r.get('spearman', np.nan), 'erreur (%)': r['mape'], 'biais (%)': r.get('bias', np.nan)})
for j in JEUX:
    s = S[NOM[j]]; g = s['gsd']
    if j in A: ligne(j, '1. ancienne calibration', 'aucune', A[j]['kappa_wald'], A[j]['gsd']['wald'])
    ligne(j, '2. mosaïque', 'aucune', s['kappa_wald'], g['wald'])
    if 'transfer' in g: ligne(j, "3. transfert", "de l'autre jeu", next(S[NOM[k]]['kappa_hr'] for k in JEUX if k != j), g['transfer'])
    ligne(j, 'référence : κ ajusté ici', 'de ce jeu', s['kappa_hr'], g['hr'])
    ligne(j, 'référence : même valeur médiane partout', 'de ce jeu', np.nan, g['constant_median_hr'])
T = pd.DataFrame(lignes).set_index(['jeu', 'choix de κ']); T.to_csv(f'{SORTIE}/stablesr_x{SCALE}_tableau.csv')
pd.set_option('display.width', 200); print(T.round(2).to_string())
for j in JEUX:
    s = S[NOM[j]]
    print(f"\\n{j} : {s['n']} images | κ mosaïque {s['kappa_wald']:.2f} [{s['kappa_wald_ci'][0]:.2f} ; {s['kappa_wald_ci'][1]:.2f}] | κ avec HR {s['kappa_hr']:.2f} [{s['kappa_hr_ci'][0]:.2f} ; {s['kappa_hr_ci'][1]:.2f}]"
          f"\\n    dépassements de la borne {100*s['bound_violations_all_seeds']:.2f} % | GSD mesuré / nominal (médiane) {s['measured_gsd']['median']:.2f}"
          f" | AUC jumelles {s['local']['auc']['twin']:.2f}, écart-type {s['local']['auc']['seed_std']:.2f}")
'''), code('''
# ---- GSD de confiance contre GSD mesuré, pour chaque choix de κ
fig, ax = plt.subplots(1, len(JEUX), figsize=(5.6*len(JEUX), 5), squeeze=False)
for a, j in zip(ax[0], JEUX):
    d, s = dict(np.load(f'{CAS[j]}/{NOM[j]}.npz')), S[NOM[j]]; R = np.clip(d['R'], 1e-9, 1); m = summarize.gsd(d['F'])
    choix = ([('ancienne calibration', A[j]['kappa_wald'], '#B0B0B0', 's')] if j in A else []) + [('mosaïque', s['kappa_wald'], '#1B4F8A', 'o')]
    if len(JEUX) > 1: choix.append(('transfert', next(S[NOM[k]]['kappa_hr'] for k in JEUX if k != j), '#C8501E', '^'))
    for n, k, c, mk in choix: a.plot(m, summarize.gsd(R**k), mk, color=c, ms=5, alpha=.75, mew=0, label=f'{n} (κ = {k:.2f})')
    a.plot([1, SCALE*1.2], [1, SCALE*1.2], color='k', lw=.8); a.set(title=f'StableSR-Turbo, {j}', xlabel='GSD mesuré avec HR / GSD nominal', ylabel='GSD de confiance / GSD nominal'); a.legend(frameon=False)
fig.tight_layout(); fig.savefig(f'{SORTIE}/stablesr_x{SCALE}_calibration.pdf'); plt.show()
'''), md('''
## Lecture
- **La mosaïque réussit** si son κ est proche du κ ajusté avec HR et si son erreur se rapproche de celle de ResShift (environ 9 à 12 %).
- **Le transfert réussit** si son erreur est proche de la référence « κ ajusté ici ». StableSR agrandit AID ×4 et UCMerced ×8 avant de réduire : κ peut donc différer entre les deux jeux.
- **Même valeur médiane partout** : une méthode qui ne fait pas mieux n'apporte rien sur la valeur du GSD. Regarder alors la corrélation de rang.
- **Dépassements de la borne** : doit rester proche de 0.
''')]

NOTEBOOKS = {'1_Generation_ResShift_SwinIR': (nb01, True), '2_Evaluation_GSD_de_confiance': (nb02, False), '3_Figures_et_tableaux': (nb03, False),
             '4_Demo_vos_images': (nb04, False), '5_StableSR_Turbo_AID_UCMerced': (nb05, True)}
def build(name):
    f, gpu = NOTEBOOKS[name]; cells = f()
    for i, c in enumerate(cells): c['id'] = f'cell-{i}'
    meta = dict(colab=dict(provenance=[]), kernelspec=dict(name='python3', display_name='Python 3'), language_info=dict(name='python'))
    if gpu: meta['accelerator'] = 'GPU'
    return dict(cells=cells, metadata=meta, nbformat=4, nbformat_minor=5)

if __name__ == '__main__':
    (ROOT/'notebooks').mkdir(exist_ok=True)
    for n in NOTEBOOKS:
        p = ROOT/'notebooks'/f'{n}.ipynb'; nb = build(n)
        if p.exists():                                                  # keep the outputs if no cell has changed
            old = json.loads(p.read_text())
            if [c['source'] for c in old['cells']] == [c['source'] for c in nb['cells']]:
                nb = old
        p.write_text(json.dumps(nb, ensure_ascii=False, indent=1)); print(p.name, p.stat().st_size//1024, 'Ko')
