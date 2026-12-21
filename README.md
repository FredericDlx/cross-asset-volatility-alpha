**🇫🇷 Français** | [🇬🇧 English version](README.en.md)

# Prévision de Volatilité Intraday Multi-Actifs & Laboratoire d'Alpha Walk-Forward

[![CI](https://img.shields.io/badge/tests-pytest%20%2B%20no--leakage-brightgreen)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-slate)](LICENSE)

Bibliothèque de recherche quantitative structurée pour la production qui télécharge des **données intraday horaires OHLC** sur **5 grands marchés mondiaux (222 actifs)**, prévoit conjointement la volatilité réalisée multi-actifs à partir des 20 dernières périodes via **Garman-Klass OHLC + Panel Ridge purgé**, et évalue objectivement la génération d'alpha hors-échantillon après prise en compte **exacte des taxes de transaction (TTF française 0,40 %, Stamp Duty UK 0,50 %), du courtage, du slippage et du funding perpétuel**.

---

## Principaux résultats empiriques

1. **La durée de cotation continue gouverne la prévisibilité de la volatilité** — Sur 222 actifs réels, la précision hors-échantillon ($R^2(\log)$) de l'estimateur Garman-Klass horaire croît de façon monotone avec la part de cotation continue :
   - **Dow Jones 30** (6,5h/j NYSE) : $R^2(\log) = 0,32$ (`J+1`) / $0,38$ (`J+5`)
   - **CAC 40, DAX 40, FTSE 100** (8,5h/j Europe/Londres) : $R^2(\log) = 0,47\text{–}0,48$ (`J+1`) / $0,54\text{–}0,57$ (`J+5`)
   - **Crypto Top-15** (24h/24 continu, zéro gap *overnight*) : $R^2(\log) = \mathbf{0,71}$ (`J+1`) / $\mathbf{0,66}$ (`J+5`)
2. **Réduction universelle du risque (5/5 marchés), mais alpha directionnel dépendant du régime** — La matrice de covariance prévisionnelle ($\hat{\Sigma}_t = D_{\text{pred},t}\,R_{\text{LW},t}\,D_{\text{pred},t}$) réduit la volatilité réalisée de **20 % à 37 %** et amortit fortement les *drawdowns* sur **tous les marchés**. En revanche, la surperformance directionnelle sur actions dépend du régime sectoriel :
   - **CAC 40 & Dow 30** : *Min-Variance Dynamique* et *Low-Vol* surperforment nettement (Sharpe net **1,22** vs 0,63 sur CAC 40 *même après TTF 0,40 %* ; **1,04** vs 0,58 DJIA sur Dow 30).
   - **FTSE 100** : le *Low-Vol* pur souffre lors du rallye minier/bancaire, mais *Min-Variance Dynamique* améliore nettement le Sharpe (**1,66** vs 1,37 en CFD/swap).
   - **DAX 40** : les stratégies défensives coupent bien la volatilité (-22 %) mais sous-performent un marché tiré par les valeurs très volatiles (défense/énergie), où un *Mean-Reversion* court terme sans TTF domine (**Sharpe 0,94** vs 0,71).
   - **Crypto Top-15** (à travers un krach de **-65 % sur BTC et -73 % sur les altcoins**) : coupler un filtre de tendance 30j au dimensionnement $1/\hat{\sigma}$ + *Volatility Targeting* génère **+15,3 % à +23,5 %/an net** aux frais **Kraken Pro Maker (22 bps)** tout en divisant le drawdown maximal par plus de deux (**-30,5 %** contre **-73,3 %**).
3. **Les taxes sur les achats détruisent le rebalancement quotidien** — La modélisation exacte de la **TTF française (`0,40 %`**, avec exonération des 6 sièges hors France : `AIR.PA`, `MT.AS`, `ENX.PA`, `ERF.PA`, `STLAP.PA`, `STMPA.PA`) et du **Stamp Duty britannique (`0,50 %`)** montre que le rebalancement quotidien fait chuter le Sharpe de *Min-Variance* sur le CAC 40 de **1,44 brut → 0,50 net**, tandis que le rebalancement mensuel (`20j`) préserve un Sharpe net de **1,22**.

![Précision des prévisions sur 5 marchés](docs/figures/fig1_forecast_accuracy.png)

---

## Résultats des backtests *walk-forward* hors-échantillon

Tous les backtests reposent sur un **réentraînement expansif strictement causal** (tous les 20 jours avec purge anti-chevauchement), une **dérive exacte des poids** entre rebalancements, et des **tests unitaires d'invariance causale** garantissant zéro *look-ahead bias* (`tests/test_no_leakage.py`).

![Courbes de capital hors-échantillon et protection de drawdown crypto](docs/figures/fig2_oos_equity_curves.png)

### Synthèse multi-marchés (cadence par défaut, net de frais réalistes)

| Marché (Actifs) | Fenêtre OOS | Modèle de coûts réaliste | Meilleure stratégie (Net) | CAGR Net | Vol ann. | **Sharpe Net** (vs Bench.) | Max DD (vs Bench.) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **CAC 40** (40) | 2025-01 → 2026-12 (498j) | Cash FR (`5 bps + TTF 0,40 %`) | Min-Variance Dynamique (`20j`) | **+14,42 %** | 11,55 % | **1,22** *(vs 0,63)* | **-9,86 %** *(vs -15,34 %)* |
| **Dow Jones 30** (30) | 2024-12 → 2026-12 (491j) | US IBKR (`2 bps, 0 % taxe`) | Low-Vol Top 10 / Min-Var (`20j`) | **+13,66 %** / **+12,58 %** | 13,20 % / 12,27 % | **1,04** / **1,03** *(vs 0,58 DJIA)* | **-11,65 %** *(vs -16,52 %)* |
| **FTSE 100** (97) | 2025-01 → 2026-12 (498j) | UK CFD (`3 bps, 0 % SDRT`) | Min-Variance Dynamique (`20j`) | **+18,28 %** | 10,45 % | **1,66** *(vs 1,37)* | **-10,80 %** *(vs -13,67 %)* |
| **DAX 40** (40) | 2025-01 → 2026-12 (498j) | Xetra (`2 bps, 0 % taxe`) | Mean-Rev 5j Brut (`20j`) | **+16,84 %** | 18,25 % | **0,94** *(vs 0,71)* | -17,20 % *(vs -15,06 %)* |
| **Crypto Top-15** (15) | 2024-08 → 2026-12 (853j) | Kraken Pro Tier 3 (`22 bps Maker`) | Trend 30j × Inv-Vol + VT (`7j`) | **+15,31 %** | 27,92 % | **0,65** *(vs -0,01 BTC)* | **-30,49 %** *(vs -65,44 % BTC)* |

![Impact des taxes TTF/SDRT selon la cadence de rebalancement](docs/figures/fig3_tax_and_cadence_impact.png)

![Matrice multi-marchés : Sharpe net et réduction de volatilité](docs/figures/fig4_cross_market_regime_matrix.png)

---

## Méthodologie & points forts d'ingénierie

### 1. Volatilité réalisée intraday Garman-Klass
Pour chaque actif $i$ et séance $t$, les barres horaires OHLC $(O_\tau, H_\tau, L_\tau, C_\tau)$ sont agrégées par l'estimateur de Garman-Klass (1980) complété de la variance du saut *overnight* pour les actions (omis pour la crypto 24/7) :

$$\sigma_{i,t}^{\text{GK}} = \sqrt{\mathbb{1}_{\text{eq}}\left(\ln\frac{O_{i,t,1}}{C_{i,t-1,\text{last}}}\right)^2 + \sum_{\tau \in t}\max\!\left(0,\ \frac{1}{2}\left(\ln\frac{H_{i,\tau}}{L_{i,\tau}}\right)^2 - (2\ln 2 - 1)\left(\ln\frac{C_{i,\tau}}{O_{i,\tau}}\right)^2\right)}$$

Pour un horizon $H \in \{1, 5\}$, la cible est la volatilité quadratique moyenne (RMS) : $\sigma_{i, t+1:t+H} = \sqrt{\frac{1}{H}\sum_{h=1}^H \sigma_{i,t+h}^2}$.

### 2. Modèle Panel Ridge multi-sortie avec validation croisée SVD purgée
- **Paramètres d'entrée** : strictement les **20 dernières périodes de log-volatilité** de l'actif $i$ + les **20 périodes de log-volatilité moyenne du marché** (mode `panel`), avec alternatives `joint` ($20K \to K$) et `own_only`.
- **Optimisation rapide** : une seule décomposition en valeurs singulières (SVD) par pli chronologique (`TimeSeriesSplit` avec purge `gap = horizon - 1`) évalue simultanément 35 valeurs de régularisation $\alpha$ en quelques millisecondes.
- **Retour en niveau sans biais** : estimateur de *smearing* non-paramétrique de Duan $\hat{\sigma}_{i,t+H} = \exp(\hat{z}_{i,t+H})\cdot \frac{1}{N}\sum_{s=1}^N \exp(z_{i,s} - \hat{z}_{i,s})$ garantissant des prévisions strictement positives et minimisant la perte **QLIKE** (Patton, 2011).

### 3. Hygiène des données & réalisme microstructure
- **Nettoyeur de flux LSE `.L`** (`sanitize_lse_gbx_gbp`) : détecte et normalise automatiquement les bascules persistantes ×100 `GBX ↔ GBP` de Yahoo Finance (observées sur `CCEP.L`, `CPG.L`, `IHG.L`) et écrête les mèches *off-book* aberrantes (`HLN.L`, `LLOY.L`, `BA.L`).
- **Solveur SLSQP normalisé** : mise à l'échelle des matrices de covariance journalières en $\%^2$ ($\times 10^4$) pour une convergence précise (`ftol=1e-12`).
- **Comptabilité exacte** : dérive organique des poids hors jours de rebalancement, TTF/SDRT calculées uniquement sur les achats nets des entités fiscales éligibles, et prélèvement *pro-rata* du funding perpétuel sans dérive artificielle du levier.

---

## Structure du projet

```text
.
├── pyproject.toml                  # Dépendances gérées par uv & point d'entrée CLI `volalpha`
├── .github/workflows/ci.yml        # CI automatisée pytest à chaque push/PR
├── docs/figures/                   # 4 figures de recherche générées sur données réelles
├── src/volalpha/
│   ├── universes.py                # 5 univers, exonérations fiscales et grilles de frais
│   ├── data.py                     # Téléchargement horaire OHLC (yfinance, Binance, Wikipedia) + filtre LSE
│   ├── volatility.py               # Garman-Klass & Close-to-Close RV, Panel Ridge SVD-CV, QLIKE
│   ├── portfolio.py                # Min-Variance dynamique, Risk Parity, Low-Vol, Trend/Mom, Mean-Rev
│   ├── backtest.py                 # Moteur walk-forward causal & comptabilité exacte des coûts
│   ├── plotting.py                 # Pipeline reproductible de génération des graphiques
│   └── cli.py                      # Interface CLI unifiée (`forecast`, `backtest`, `report`)
└── tests/
    ├── test_no_leakage.py          # Preuve programmatique d'absence de look-ahead bias
    ├── test_volatility.py          # Équivalence SVD Ridge / sklearn, positivité GK, filtre LSE 100x
    └── test_backtest.py            # TTF française, SDRT UK, dérive des poids, funding, Min-Variance
```

---

## Démarrage rapide

```bash
# 1. Installer l'environnement avec uv
uv sync

# 2. Prévoir les 40 volatilités à J+1 du CAC 40 (ou dow30, dax40, ftse100, crypto)
uv run volalpha forecast --market cac40 --estimator gk --horizon 1

# 3. Lancer les backtests walk-forward causaux
uv run volalpha backtest --market cac40 --horizon 5 --rebal-freq 20 --use-cache
uv run volalpha backtest --market crypto --horizon 5 --rebal-freq 7 --use-cache

# 4. Regénérer les 4 figures comparatives multi-marchés
uv run volalpha report

# 5. Exécuter la suite complète de tests unitaires et anti-fuite
uv run pytest -v
```

---

## Limites scientifiques & prolongements

- **Profondeur d'historique & biais de survivance** : Yahoo Finance limite les barres `1h` actions à ~720 séances (~2 ans OOS) et l'utilisation des compositions actuelles introduit un léger biais de survivance sur les révisions 2025–2026 (ex. entrée de `GOOGL` dans le Dow Jones, `ENX`/`FGR` dans le CAC 40).
- **Flux LSE hors-carnet** : Yahoo `.L` mélange les transactions *off-book* dans les champs `Open`/`High`/`Low` ; une mise en production britannique requiert un flux filtré *SETS order-book only*.
- **Prochaine étape — Arbitrage de volatilité pure (RV prévue vs IV)** : sur actions, la prévision de volatilité seule reste sensible au régime directionnel. L'extension la plus directe consiste à comparer nos prévisions de volatilité réalisée (`J+5`, $R^2 = 0,71$ sur crypto) à la volatilité implicite ATM (`DVOL` / options CME `MBT` / options CBOE) avec *delta-hedging* par bande.

---

*Avertissement : ce dépôt est strictement destiné à la recherche quantitative et à des fins éducatives ; il ne constitue pas un conseil en investissement.*
