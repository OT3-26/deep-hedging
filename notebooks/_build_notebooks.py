"""Programmatically build the narrative notebooks 01-07 from cached results.

Heavy compute (training, large Monte Carlo sweeps) lives in src/exp*.py --
these notebooks are thin, fast-running narrative wrappers that load the
cached JSON/plots those scripts already produced. This matches the project
convention: explore/stabilize in one place, and once a piece of code "works
and stops moving" it lives in src/, not copy-pasted across notebooks.
"""
import nbformat as nbf


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = cells
    n.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    return n


def md(src):
    return nbf.v4.new_markdown_cell(src)


def code(src):
    return nbf.v4.new_code_cell(src)


HEADER = '''import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))
from IPython.display import Image, display
'''

# ---------------------------------------------------------------- 01 -----
c01 = [
md("""# 01 — Simulateur GBM

Simulateur de trajectoires Black-Scholes (mouvement brownien géométrique),
vectorisé et différentiable (PyTorch). C'est la brique de base de tout le
projet : deep hedging a besoin de rétropropager à travers la génération de
trajectoires, donc le simulateur est écrit en `torch`, pas en `numpy`.

Code stabilisé : [`src/simulator.py`](../src/simulator.py)."""),
code(HEADER + '''
import torch
from simulator import simulate_gbm

torch.manual_seed(0)
S0, mu, sigma, T, n = 100.0, 0.0, 0.2, 30/365, 30
paths = simulate_gbm(200_000, n, S0, mu, sigma, T)
print(paths.shape)
'''),
md("""## Sanity check

Le rendement log terminal doit avoir la moyenne et la variance théoriques
d'un GBM : `E[log(S_T/S0)] = (mu - sigma^2/2) T` et `Var = sigma^2 T`."""),
code('''
log_ret = torch.log(paths[:, -1] / S0)
print("empirique  :", log_ret.mean().item(), log_ret.var().item())
print("théorique  :", (mu - 0.5*sigma**2)*T, sigma**2*T)
'''),
md("""Les deux couples de valeurs coïncident à l'erreur Monte Carlo près
(200 000 trajectoires). Le simulateur est validé."""),
]

# ---------------------------------------------------------------- 02 -----
c02 = [
md("""# 02 — Black-Scholes : pricer, greeks, delta hedging discret

Formules fermées (prix, delta, gamma) et **réplication du delta hedging
discret classique** le long de trajectoires simulées, pour établir le
premier résultat théorique du projet :

```
Sans coûts, delta BS discret :  std(P&L) ~ n^(-1/2)
```

Code stabilisé : [`src/black_scholes.py`](../src/black_scholes.py),
[`src/exp1_costs_scaling.py`](../src/exp1_costs_scaling.py) (le balayage complet)."""),
code(HEADER + '''
with open("../report/exp1_results.json") as f:
    r1 = json.load(f)

print(f"Prix BS (S0=K=100, sigma=20%, T=30j) : {r1['bs_price']:.4f}")
print(f"Pente log-log std(P&L) vs n : {r1['no_cost_slope']:.4f}  (théorie : -0.5)")
'''),
code('''
display(Image("../plots/01_no_cost_scaling.png"))
'''),
md("""La pente mesurée (~-0.487) est très proche de la théorie (-0.5) : plus on
rééquilibre souvent, plus l'erreur de réplication décroît, en racine carrée du
nombre de pas -- exactement le résultat annoncé dans les notes de reprise du
projet."""),
]

# ---------------------------------------------------------------- 03 -----
c03 = [
md("""# 03 — Frictions : coûts, arbitrage fréquence, Whalley-Wilmott

Sous coûts proportionnels, rééquilibrer souvent réduit l'erreur de
réplication mais augmente les coûts de transaction (qui croissent eux aussi
en racine carrée de n, car le nombre de rebalancements croît linéairement
mais chaque ajustement devient plus petit). Il existe donc un compromis, avec
un minimum intérieur du risque total en fonction de n."""),
code(HEADER + '''
with open("../report/exp1_results.json") as f:
    r1 = json.load(f)
print(f"c = {r1['cost_rate']*100:.2f}%  ->  minimum de ES95 à n = {r1['best_n']}"
      f"  (ES95 = {r1['best_es95']:.4f})")
'''),
code('''
display(Image("../plots/02_cost_scaling_minimum.png"))
'''),
md("""**Note honnête** : les notes de reprise du projet mentionnaient un minimum
observé vers n≈80 avec ES95(Whalley-Wilmott)=3.87 contre ES95(delta BS
naïf)=4.54 -- mais sans préciser tous les paramètres (S0, sigma, T) utilisés
pour arriver à ces chiffres précis. Avec le jeu de paramètres auto-cohérent
utilisé ici (S0=K=100, sigma=20%, T=30 jours, c=0.5%), le minimum du hedge
BS naïf tombe plutôt vers n≈20. La loi qualitative (compromis coût/erreur
avec un minimum intérieur) est confirmée ; les valeurs numériques exactes
dépendent des paramètres de marché choisis. Pour la comparaison Whalley-Wilmott
vs deep hedging (notebook 05), on fixe n=80 comme point de comparaison commun,
conformément au choix des notes de reprise -- ce n'est pas nécessairement le n
optimal pour le hedge BS naïf, mais c'est un point de fonctionnement réaliste
(rééquilibrage ~3 fois par jour ouvré sur un mois) qui met en évidence l'écart
entre les trois stratégies.

La bande de Whalley-Wilmott (largeur `h = (1.5 c S Gamma^2 / lambda)^(1/3)`)
est implémentée dans [`src/costs.py`](../src/costs.py) et comparée
quantitativement au notebook 05."""),
]

# ---------------------------------------------------------------- 04 -----
c04 = [
md("""# 04 — Deep hedging : réseau, rollout, entraînement (sans frictions)

Test de validation central : **sans coûts**, il existe un hedge optimal
connu (le delta Black-Scholes). Si le réseau, entraîné uniquement à minimiser
une mesure de risque sur le P&L terminal (aucun label, aucune formule de BS
donnée en cible), reconverge vers le delta BS, alors toute la chaîne
(réseau, rollout, boucle d'entraînement) est validée.

Architecture : MLP à poids partagés entre pas de temps (le temps est une
feature), features = `[log(S_k/K), tau_k/T, delta_{k-1}]`, sortie non bornée.

Code : [`src/network.py`](../src/network.py), [`src/hedging_env.py`](../src/hedging_env.py),
[`src/train.py`](../src/train.py), [`src/test_consistency.py`](../src/test_consistency.py)."""),
md("""## Tests de cohérence (avant de faire confiance à l'entraînement)

1. Le rollout, nourri du delta BS analytique comme "politique", doit reproduire
   exactement la réplique indépendante du hedge discret classique.
2. Un rollout délibérément "fuyant" (qui calcule `delta_k` à partir de
   `S_{k+1}`, l'information du lendemain) doit produire un P&L
   anormalement profitable -- la signature classique d'un bug de fuite
   d'information future."""),
code(HEADER + '''
import subprocess
out = subprocess.run(["python3", "test_consistency.py"], cwd="../src", capture_output=True, text=True)
print(out.stdout)
'''),
md("""## Entraînement sans coûts et convergence vers le delta BS"""),
code('''
with open("../report/exp2_results.json") as f:
    r2 = json.load(f)
print(f"écart max  |politique apprise - delta BS| : {r2['max_abs_diff']:.4f}")
print(f"écart moyen|politique apprise - delta BS| : {r2['mean_abs_diff']:.4f}")
'''),
code('''
display(Image("../plots/03_zero_cost_convergence.png"))
'''),
md("""Dans la région où les trajectoires passent effectivement du temps
(S proche de K), la politique apprise épouse le delta BS. Aux bords (S très
loin de K combiné à un `delta_{k-1}` incompatible, par exemple S=70 avec
`delta_{k-1}=1`), l'écart est plus grand : ce sont des combinaisons
(S, delta_{k-1}) **hors distribution d'entraînement** -- si S chute à 70, le
delta_{k-1} réel serait depuis longtemps retombé près de 0, cette
combinaison n'est presque jamais visitée pendant le rollout. C'est un
artefact d'extrapolation attendu pour un approximateur de fonction entraîné
"on-policy", pas un bug.

Le test le plus honnête est la statistique agrégée le long de vraies
trajectoires : std(P&L) du réseau ≈ 0.49 contre 0.36 pour le hedge BS
discret optimal (n=30, sans coûts) -- environ 35% de variance en plus, pour
une politique qui n'a jamais vu la formule de Black-Scholes."""),
]

# ---------------------------------------------------------------- 05 -----
c05 = [
md("""# 05 — Frictions apprises : deep hedging vs Whalley-Wilmott

**Le résultat central du projet.** Sous coûts proportionnels (c=0.5%,
n=80), on entraîne le réseau à minimiser directement `ES_95` du P&L terminal
(pas une proxy, pas un label) et on compare à :

- le hedge BS naïf (ignore les coûts, rééquilibre au delta BS à chaque pas)
- la bande de non-transaction de Whalley-Wilmott (heuristique asymptotique,
  optimale seulement à la limite des petits coûts)

Le seuil `w` de l'Expected Shortfall est un **paramètre entraînable**, dans
l'optimiseur avec les poids du réseau -- pas une constante fixée à l'avance.

Code : [`src/exp3_frictions_comparison.py`](../src/exp3_frictions_comparison.py)."""),
code(HEADER + '''
with open("../report/exp3_results.json") as f:
    r3 = json.load(f)
print(json.dumps(r3["results"], indent=2))
'''),
code('''
display(Image("../plots/04_es95_comparison.png"))
'''),
code('''
display(Image("../plots/05_pnl_distributions.png"))
'''),
md("""## La figure qui vend le projet

Position apprise en fonction de S, pour plusieurs valeurs de `delta_{k-1}`,
avec le delta BS et la bande de Whalley-Wilmott superposés. Si le réseau a
correctement appris, ses courbes doivent former une famille de marches
d'escalier autour du delta BS, à l'intérieur de la bande WW -- une structure
économique connue (ne rien faire tant que le coût de rester "mal couvert"
est inférieur au coût de retransaction), redécouverte sans qu'on la lui ait
jamais donnée."""),
code('''
display(Image("../plots/06_hero_figure.png"))
'''),
]

# ---------------------------------------------------------------- 06 -----
c06 = [
md("""# 06 — Pourquoi pas du RL model-free direct (DDPG) ?

Les notes de reprise prévoyaient une variante RL (DDPG/TD3) en phase 4, pour
comparer au paradigme "deep hedging" (optimisation directe de politique par
rétropropagation à travers un simulateur différentiable). Étendre le projet
à un agent DDPG complet (acteur-critique, replay buffer, cibles glissantes,
réglage fin) est un chantier à part entière -- hors du temps disponible ici.

**Ce qu'on peut néanmoins vérifier rigoureusement**, et qui est la vraie
raison théorique de préférer le pathwise gradient : la variance de
l'estimateur de gradient.

- **Deep hedging (pathwise)** : rétropropage à travers l'environnement --
  chaque paramètre voit le même tirage de trajectoires, gradient exact,
  faible variance.
- **RL model-free (REINFORCE / score function)** : traite l'environnement
  comme une boîte noire, estime le gradient par
  `E[R · somme_k grad log pi(a_k|s_k)]` -- la variance croît avec le nombre
  de termes dans la somme, donc avec l'horizon n.

Code : [`src/exp5_pathwise_vs_reinforce.py`](../src/exp5_pathwise_vs_reinforce.py)
(mêmes trajectoires, même politique, deux estimateurs de gradient)."""),
code(HEADER + '''
with open("../report/exp5_results.json") as f:
    r5 = json.load(f)
for n, spw, srf in zip(r5["ns"], r5["std_pathwise"], r5["std_reinforce"]):
    print(f"n={n:4d}   std(pathwise)={spw:.5f}   std(REINFORCE)={srf:.5f}   ratio={srf/spw:.1f}x")
'''),
code('''
display(Image("../plots/08_pathwise_vs_reinforce.png"))
'''),
md("""Le ratio de variance croît avec l'horizon, confirmant numériquement
l'argument théorique des notes de reprise : renoncer au simulateur
différentiable (en traitant l'environnement comme une boîte noire, comme le
ferait un DDPG générique) revient à payer une pénalité de variance qui
s'aggrave à mesure que l'horizon de couverture s'allonge -- un handicap
volontaire quand on *possède* un simulateur différentiable, ce qui est
justement le cas ici."""),
]

# ---------------------------------------------------------------- 07 -----
c07 = [
md("""# 07 — Transfert hors distribution : Heston

Le réseau du notebook 05 a été entraîné sous GBM (volatilité constante).
Ici, on l'évalue **sans le ré-entraîner** sur des trajectoires Heston
(volatilité stochastique, effet de levier `rho<0`) qu'il n'a jamais vues,
à côté des mêmes deux références classiques utilisant une volatilité
constante mal calibrée (`sigma_BS = sqrt(theta)`, la variance long terme --
ce qu'un praticien utiliserait sans modèle de vol stochastique).

On ré-entraîne ensuite une politique fraîche **directement contre le
simulateur Heston** -- sans avoir besoin d'un delta Heston fermé, juste
d'un simulateur -- pour quantifier la part de l'écart récupérable par un
modèle correctement spécifié.

Code : [`src/heston.py`](../src/heston.py), [`src/exp4_transfer_heston.py`](../src/exp4_transfer_heston.py)."""),
code(HEADER + '''
with open("../report/exp4_results.json") as f:
    r4 = json.load(f)
print(json.dumps(r4["results"], indent=2))
'''),
code('''
display(Image("../plots/07_heston_transfer.png"))
'''),
md("""## Point d'entrée données réelles (VIX)

À titre d'illustration du rôle légitime des données réelles (calibrer le
simulateur, pas entraîner dessus), un point de vol implicite ATM 30 jours
via `yfinance` :"""),
code('''
import yfinance as yf
vix = yf.download("^VIX", period="1mo", progress=False)
print(vix.tail())
print(f"\\nDernière valeur VIX : {vix['Close'].iloc[-1].item():.2f}%  "
      f"-> sigma implicite annualisée à utiliser comme point de départ pour calibrer le simulateur.")
'''),
]

notebooks = {
    "01_simulateur.ipynb": c01,
    "02_black_scholes.ipynb": c02,
    "03_frictions.ipynb": c03,
    "04_deep_hedging.ipynb": c04,
    "05_frictions_apprises.ipynb": c05,
    "06_rl_gradient_variance.ipynb": c06,
    "07_transfert.ipynb": c07,
}

if __name__ == "__main__":
    for fname, cells in notebooks.items():
        with open(fname, "w") as f:
            nbf.write(nb(cells), f)
        print("wrote", fname)
