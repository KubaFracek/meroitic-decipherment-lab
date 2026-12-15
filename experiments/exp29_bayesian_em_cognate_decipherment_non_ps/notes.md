# EXP29 — Bayesian EM Cognate Decipherment (Non-`ps-` Filtered, 1-to-1 Optimal Transport)

- Excluded native `ps-`/`pes-` verbal prefix stems from Egyptian `/p/` routing: **12** (`psixr, psoh, psih, psixrk, psitx, psxrk, psoheb, psix, psixrb, psho, psom, pstx`)

## Branch A — Native NES (Rowan no-`/p/` stems) vs Pan-NES (CND + ASJP)
- Stems tested: **64** | Pan-NES full bank: **2311** (evaluated: `750`)
- Mean 1-to-1 OT EM score: **-0.9153** | Global Negative-Control Gate: **`False`** | Validated Tier B: **`0`**
  - vs `Basque_UD` (`n=420`): ctrl mean=`-1.0034`, diff=`+0.0881`, `z=+2.15`, `p=0.0130`, `BH q=0.0195`
  - vs `Finnish_UD` (`n=425`): ctrl mean=`-0.9279`, diff=`+0.0126`, `z=+0.33`, `p=0.3716`, `BH q=0.3716`
  - vs `Swahili_UD` (`n=106`): ctrl mean=`-1.4754`, diff=`+0.5601`, `z=+6.33`, `p=0.0010`, `BH q=0.0030`

## Branch B — Non-`ps-` `/p/`-Bearing Stems vs KELLIA Coptic + Egyptian/Demotic Etymologies
- Stems tested: **23** | KELLIA+EgDem full bank: **11310** (evaluated: `750`)
- Mean 1-to-1 OT EM score: **-1.0953** | Global Negative-Control Gate: **`False`** | Validated Tier B: **`0`**
  - vs `Basque_UD` (`n=491`): ctrl mean=`-1.1225`, diff=`+0.0273`, `z=+0.44`, `p=0.3526`, `BH q=0.5290`
  - vs `Finnish_UD` (`n=496`): ctrl mean=`-1.0806`, diff=`-0.0147`, `z=-0.36`, `p=0.6374`, `BH q=0.6374`
  - vs `Swahili_UD` (`n=105`): ctrl mean=`-1.4343`, diff=`+0.3391`, `z=+3.39`, `p=0.0010`, `BH q=0.0030`

## Top Focus Royal Stems (Unvalidated Research Leads unless `validated_tier_b=true`)
- `aleqese` (`lqs`) -> `urse` (CND:Nobiin) "wurzel" | EM=`-1.0760`, `q=0.6169`, validated=`False`
- `ihlhto` (`hlht`) -> `*kɔr-t̪i` (CND:Proto-Kordofan Nubian) "shoe" | EM=`-1.1770`, `q=0.6892`, validated=`False`
- `qebe` (`qb`) -> `kab` (CND:Nobiin) "essen, pre-Nubian" | EM=`-0.8600`, `q=0.6169`, validated=`False`
- `seb` (`sb`) -> `síbe` (CND:Andaandi) "mud, clay" | EM=`-0.4898`, `q=0.4974`, validated=`False`
- `trodeb` (`trdb`) -> `tórba` (CND:Nobiin) "bauer" | EM=`-1.0128`, `q=0.6169`, validated=`False`
- `wse` (`ws`) -> `wEs` (ASJP:Nara/NARA) "dog" | EM=`-0.4206`, `q=0.3919`, validated=`False`
- `wte` (`wt`) -> `w3lTe` (ASJP:Nubian/KADARU) "ear" | EM=`-1.0529`, `q=0.6169`, validated=`False`
- `yitnide` (`jtnd`) -> `téenàr` (CND:Midob) "give to us!" | EM=`-1.0710`, `q=0.6169`, validated=`False`
