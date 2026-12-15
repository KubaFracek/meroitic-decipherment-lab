# EXP30 — Clean Procrustes v5 Alignment & 3-Way Convergence Matrix

## LOO Orthogonal Procrustes Alignment on Scaled `corpus_v5_scaled.json` (428 texts, 8,110 tokens)
- **Meroitic v5 -> Egyptian AES**: `n=14`, LOO cosine = **0.3857** (null `0.2082`), **ROC-AUC = 0.6444**, Top-3 = **35.7%**, MRR = `0.2593`, `p = 0.0200`, **`BH q = 0.0599`** (`passes=False`)
- **Meroitic v5 -> Basque Control**: `n=16`, LOO cosine = `0.0661`, ROC-AUC = `0.2836`, `p = 0.9800`, `BH q = 0.9800` (`passes=False`)
- **Meroitic v5 -> Finnish Control**: `n=13`, LOO cosine = `0.2465`, ROC-AUC = `0.5271`, `p = 0.3097`, `BH q = 0.4645` (`passes=False`)

## 3-Way Convergence Matrix (EXP28 Napatan × EXP29 EM Pan-NES × EXP30 Procrustes v5 AES)
| Stem | EXP28 Napatan Zone | EXP29 EM Pan-NES (Gate=FAIL) | EXP30 Meroitic v5 NN | EXP30 Projected Egyptian AES NN |
| :--- | :--- | :--- | :--- | :--- |
| `qebe` | REM 1003:military_action(6) | kab 'essen, pre-Nubian' (EM=-0.86, q=0.62, gate=FAIL) | emoqe(?:0.91), qom(?:0.78), tkt(?:0.78) | ṯn(you (pl)/this:0.73), swḏ(hand over/bequeath:0.72), ḥr(upon/Horus:0.69) |
| `seb` | REM 1003:geo_itinerary(16); REM 1044:royal_protocol(9) | síbe 'mud, clay' (EM=-0.49, q=0.50, gate=FAIL) | enoqe(?:0.93), mke(?:0.88), lxe(?:0.87) | jm(therein/among:0.68), nṯr(god:0.65), pt(sky/heaven:0.64) |
| `wte` | REM 1003:military_action(4); REM 1044:captives_tallies(1); REM 0094:captives_tallies(1) | w3lTe 'ear' (EM=-1.05, q=0.62, gate=FAIL) | kelw(and, also:0.87), ipx(?:0.87), asr(meat, animal:0.84) | ḏd(say/speak:0.68), ẖrdpl(children:0.64), wꜣst(Thebes:0.63) |
| `yitnide` | REM 1003:royal_protocol(1) | téenàr 'give to us!' (EM=-1.07, q=0.62, gate=FAIL) | tkk(plunder, pilla:0.81), SUF:xe(?:0.79), kdke(queen-mother (:0.78) | ḏd(say/speak:0.70), wꜣst(Thebes:0.70), ẖrdpl(children:0.65) |
| `trodeb` | REM 1003:captives_tallies(1) | tórba 'bauer' (EM=-1.01, q=0.62, gate=FAIL) | im(?:0.80), kdke(queen-mother (:0.77), etk(?:0.74) | prꜥnḫ((AES unglossed):0.79), jdnw(deputy/viceroy:0.79), ꜥmjpt((AES unglossed):0.78) |
| `kek` | REM 1044:geo_itinerary(5) | n/a | mk(god, deity:0.87), arre(?:0.82), lte(?:0.79) | pt(sky/heaven:0.90), wtḥrw(embalmer/ritualist:0.86), tꜣ(land/earth:0.76) |
| `ihlhto` | REM 1044:divine_cult(4) | *kɔr-t̪i 'shoe' (EM=-1.18, q=0.69, gate=FAIL) | qes(Kush:0.89), wke(?:0.77), sor(?:0.76) | znwsrt((AES unglossed):0.76), zꜣtptḥ((AES unglossed):0.70), tꜣ(land/earth:0.69) |
| `aleqese` | REM 1003:military_action(1); REM 1044:divine_cult(1) | urse 'wurzel' (EM=-1.08, q=0.62, gate=FAIL) | are(take, receive :0.80), arre(?:0.77), wd(?:0.73) | wy(how! (exclam.):0.78), tꜣ(land/earth:0.76), zẖꜣw((AES unglossed):0.76) |
| `wse` | REM 1003:royal_protocol(2); REM 1044:geo_itinerary(1); REM 0094:captives_tallies(7) | wEs 'dog' (EM=-0.42, q=0.39, gate=FAIL) | mtr(?:0.95), yireqw(?:0.95), adere(?:0.94) | jdnw(deputy/viceroy:0.62), pr(house/temple:0.61), zꜣ(son:0.56) |
| `eqe` | REM 1003:offerings_endow(8); REM 1044:divine_cult(14) | n/a | sxe(?:0.79), to(?:0.75), em(?:0.73) | wy(how! (exclam.):0.77), rꜥms(Ramesses:0.70), jmjsꜣ((AES unglossed):0.69) |
