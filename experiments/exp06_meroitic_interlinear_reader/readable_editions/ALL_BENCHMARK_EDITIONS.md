# Meroitic Interlinear Editions (EXP06)

All editions are generated deterministically by `src/meroitic_reader.py` with explicit confidence tiers:
- **`Tier A`**: Confirmed Rilly & de Voogt (2012) / Griffith (1911) lexicon (plus EXP01 suffix parsing)
- **`Tier B`**: EXP03 BH-FDR (`q < 0.05`) Egyptian/Demotic phonological candidate (disabled in `strict_blind`)
- **`Tier C`**: Morphologically segmented unknown stem (`[?]-SUFFIX`) via `explore_train`-only EXP01 model
- **`Tier D`**: Explicit lacuna barrier (`□` = `[LACUNA]`) or unresolved bare stem (`[?]`)

## Benchmark Funerary Epitaph (Karanog, explore_train)
**Inscription:** REM 0217 | **Site:** Karanog | **Genre:** funerary | **Full Clean Tokens:** 41 | **Lacuna Barriers (`□`):** 0
**Mode:** `standard` | **Tokens:** 41 (41 non-lacuna) | **Tier A:** 19 | **Tier B:** 1 | **Tier C:** 18 | **Tier D:** 3

| # | Meroitic Cursive (`U+109A0`) | Transliteration | Morphology | Interlinear Gloss | Tier |
|---:|---|---|---|---|---|
| 1 | `𐦥𐦣𐦯𐦢` | `wosi` | `wosi` | Isis | `Tier A` |
| 2 | `𐦯𐦣𐦫𐦢𐦤𐦢` | `soriyi` | `sori-yi` | Osiris-VOC | `Tier A` |
| 3 | `𐦴𐦧𐦣𐦨𐦢𐦷𐦴𐦳𐦣𐦥𐦢` | `tpomidtqowi` | `tpomidtq-o-wi` | [?]-PRED-COP | `Tier C` |
| 4 | `𐦨𐦬𐦢` | `mli` | `ml-i` | [?]-VOC | `Tier C` |
| 5 | `𐦴𐦨𐦢𐦷𐦡` | `tmide` | `tmide` | [?] | `Tier D` |
| 6 | `𐦵𐦷𐦭𐦡𐦬𐦣𐦥𐦢` | `tedḫelowi` | `tedḫe-lowi` | born of (mother)-DET.COP | `Tier A` |
| 7 | `𐦯𐦬𐦮𐦯` | `slẖs` | `slẖ-s` | [?]-GEN | `Tier C` |
| 8 | `𐦩𐦧𐦱` | `npse` | `np-se` | [?]-GEN | `Tier C` |
| 9 | `𐦳𐦣𐦳𐦣𐦬𐦢` | `qoqoli` | `qoq-o-li` | [?]-PRED-DET | `Tier C` |
| 10 | `𐦵𐦫𐦢𐦲𐦡𐦬𐦣𐦥𐦢` | `terikelowi` | `terike-lowi` | begotten by (father)-DET.COP | `Tier A` |
| 11 | `𐦨𐦫𐦡𐦧𐦡𐦫𐦢` | `mreperi` | `mreper-i` | [?]-VOC | `Tier C` |
| 12 | `𐦯𐦢𐦨𐦬𐦣𐦵𐦬𐦣𐦥𐦢` | `simlotelowi` | `sim-lo-te-lowi` | [?]-DET.COP-LOC-DET.COP | `Tier C` |
| 13 | `𐦧𐦳𐦫` | `pqr` | `pqr` | prince | `Tier A` |
| 14 | `𐦤𐦡𐦴𐦨𐦡𐦴𐦬𐦮𐦬` | `yetmetlẖl` | `yetmetlẖ-l` | [?]-DET | `Tier C` |
| 15 | `𐦤𐦡𐦴𐦨𐦷𐦡𐦬𐦣𐦥𐦢` | `yetmdelowi` | `yetmde-lowi` | relative (nephew-DET.COP | `Tier A` |
| 16 | `𐦤𐦡𐦴𐦨𐦡𐦴𐦪` | `yetmetne` | `yetmet-ne` | [?]-SUF | `Tier C` |
| 17 | `𐦨𐦡𐦵𐦬𐦤𐦡𐦴𐦨𐦷𐦡𐦬𐦣𐦥𐦢` | `metelyetmdelowi` | `metelyetmde-lowi` | [?]-DET.COP | `Tier C` |
| 18 | `𐦯𐦣𐦴𐦩𐦲𐦫` | `sotnkr` | `sotnkr` | [?] | `Tier D` |
| 19 | `𐦤𐦡𐦴𐦨𐦷𐦡` | `yetmde` | `yetmde` | relative (nephew | `Tier A` |
| 20 | `𐦬𐦣𐦥𐦢` | `lowi` | `lo-wi` | [?]-COP | `Tier C` |
| 21 | `𐦧𐦡𐦱𐦶𐦬𐦡𐦦` | `pesetoleb` | `peseto-leb` | viceroy-DET.PL | `Tier A` |
| 22 | `𐦤𐦡𐦴𐦨𐦷𐦡𐦬𐦣𐦥𐦢` | `yetmdelowi` | `yetmde-lowi` | relative (nephew-DET.COP | `Tier A` |
| 23 | `𐦳𐦣𐦫𐦡𐦱𐦨𐦬𐦡𐦦` | `qoresemleb` | `qoresem-leb` | [?]-DET.PL | `Tier C` |
| 24 | `𐦱` | `se` | `se` | [?] | `Tier D` |
| 25 | `𐦨𐦵𐦬𐦣𐦥𐦢` | `mtelowi` | `mte-lowi` | child-DET.COP | `Tier A` |
| 26 | `𐦨𐦬𐦣𐦨𐦫𐦱` | `mlomrse` | `mlomr-se` | [?~Eg:mr-mšꜥ]-GEN | `Tier B` |
| 27 | `𐦩𐦬𐦣𐦵𐦵𐦬𐦣𐦥𐦢` | `nlotetelowi` | `nlo-te-te-lowi` | [?]-LOC-LOC-DET.COP | `Tier C` |
| 28 | `𐦯𐦴𐦨𐦷𐦡𐦱` | `stmdese` | `stmde-se` | [?]-GEN | `Tier C` |
| 29 | `𐦧𐦡𐦱𐦶𐦬𐦢𐦶𐦥𐦢` | `pesetolitowi` | `peseto-li-to-wi` | viceroy-DET-V/LOC-COP | `Tier A` |
| 30 | `𐦦𐦡𐦬𐦣𐦬𐦣𐦲𐦡𐦬𐦡𐦦` | `belolokeleb` | `beloloke-leb` | priest (a rank)-DET.PL | `Tier A` |
| 31 | `𐦤𐦡𐦴𐦨𐦷𐦡𐦬𐦣𐦥𐦢` | `yetmdelowi` | `yetmde-lowi` | relative (nephew-DET.COP | `Tier A` |
| 32 | `𐦠𐦶` | `ato` | `ato` | water | `Tier A` |
| 33 | `𐦨𐦮𐦡` | `mẖe` | `mẖe` | abundant | `Tier A` |
| 34 | `𐦧𐦯𐦢𐦮𐦡𐦲𐦡𐦵` | `psiẖekete` | `psi-he-ke-te` | [?]-V.BEN-ABL/ALL-LOC | `Tier C` |
| 35 | `𐦠𐦴` | `at` | `at` | bread | `Tier A` |
| 36 | `𐦨𐦮𐦡` | `mẖe` | `mẖe` | abundant | `Tier A` |
| 37 | `𐦧𐦯𐦢𐦭𐦫𐦲𐦡𐦵` | `psiḫrkete` | `psiḫr-ke-te` | [?]-ABL/ALL-LOC | `Tier C` |
| 38 | `𐦭𐦨𐦬𐦣𐦬` | `ḫmlol` | `ḫm-lo-l` | [?]-DET.COP-DET | `Tier C` |
| 39 | `𐦧𐦯𐦢𐦷𐦣𐦵𐦷𐦢𐦲𐦡𐦵` | `psidotedikete` | `psidoted-i-ke-te` | [?]-VOC-ABL/ALL-LOC | `Tier C` |
| 40 | `𐦥𐦣𐦯𐦢` | `wosi` | `wosi` | Isis | `Tier A` |
| 41 | `𐦯𐦣𐦫𐦡𐦤𐦢` | `soreyi` | `sorey-i` | Osiris-VOC | `Tier A` |

## Blind Funerary Epitaph (Unseen Cemetery, blind_test_funerary)
**Inscription:** Sh. 19 | **Site:** Shablul | **Genre:** funerary | **Full Clean Tokens:** 29 | **Lacuna Barriers (`□`):** 0
**Mode:** `standard` | **Tokens:** 29 (29 non-lacuna) | **Tier A:** 14 | **Tier B:** 1 | **Tier C:** 12 | **Tier D:** 2

| # | Meroitic Cursive (`U+109A0`) | Transliteration | Morphology | Interlinear Gloss | Tier |
|---:|---|---|---|---|---|
| 1 | `𐦥𐦣𐦯𐦢` | `wosi` | `wosi` | Isis | `Tier A` |
| 2 | `𐦯𐦣𐦫𐦡𐦤𐦢` | `soreyi` | `sorey-i` | Osiris-VOC | `Tier A` |
| 3 | `𐦤𐦢𐦩𐦳𐦡𐦬𐦣𐦥𐦢` | `yinqelowi` | `yinqe-lowi` | [?]-DET.COP | `Tier C` |
| 4 | `𐦧𐦳𐦷𐦤𐦡` | `pqdye` | `pqdye` | [?] | `Tier D` |
| 5 | `𐦵𐦷𐦭𐦡𐦬𐦣𐦥𐦢` | `tedḫelowi` | `tedḫe-lowi` | born of (mother)-DET.COP | `Tier A` |
| 6 | `𐦥𐦣𐦩𐦢𐦤𐦡` | `woniye` | `woniye` | [?] | `Tier D` |
| 7 | `𐦵𐦫𐦢𐦲𐦡𐦬𐦣𐦥𐦢` | `terikelowi` | `terike-lowi` | begotten by (father)-DET.COP | `Tier A` |
| 8 | `𐦧𐦡𐦬𐦨𐦣𐦯` | `pelmos` | `pelmos` | general (strategos) | `Tier A` |
| 9 | `𐦵𐦴𐦦𐦬` | `tetbl` | `tet-b-l` | [?]-PL-DET | `Tier C` |
| 10 | `𐦤𐦡𐦴𐦨𐦷𐦡𐦬𐦣𐦥𐦢` | `yetmdelowi` | `yetmde-lowi` | relative (nephew-DET.COP | `Tier A` |
| 11 | `𐦧𐦡𐦬𐦨𐦣𐦯` | `pelmos` | `pelmos` | general (strategos) | `Tier A` |
| 12 | `𐦦𐦡𐦫𐦭𐦢𐦬` | `berḫil` | `berḫ-i-l` | [?]-VOC-DET | `Tier C` |
| 13 | `𐦤𐦡𐦴𐦨𐦷𐦡𐦬𐦣𐦥𐦢` | `yetmdelowi` | `yetmde-lowi` | relative (nephew-DET.COP | `Tier A` |
| 14 | `𐦠𐦧𐦣𐦵` | `apote` | `apote` | envoy | `Tier A` |
| 15 | `𐦥𐦣𐦯𐦴𐦲𐦡𐦬` | `wostkel` | `wost-ke-l` | [?]-ABL/ALL-DET | `Tier C` |
| 16 | `𐦤𐦡𐦴𐦨𐦷𐦡𐦬𐦣𐦥𐦢` | `yetmdelowi` | `yetmde-lowi` | relative (nephew-DET.COP | `Tier A` |
| 17 | `𐦨𐦬𐦣𐦨𐦫𐦱` | `mlomrse` | `mlomr-se` | [?~Eg:mr-mšꜥ]-GEN | `Tier B` |
| 18 | `𐦵𐦪𐦵𐦬𐦣𐦥𐦢` | `tenetelowi` | `tene-te-lowi` | [?]-LOC-DET.COP | `Tier C` |
| 19 | `𐦠𐦴` | `at` | `at` | bread | `Tier A` |
| 20 | `𐦨𐦮𐦡` | `mẖe` | `mẖe` | abundant | `Tier A` |
| 21 | `𐦧𐦯𐦢𐦭𐦫𐦲𐦡𐦱` | `psiḫrkese` | `psiḫr-ke-se` | [?]-ABL/ALL-GEN | `Tier C` |
| 22 | `𐦠𐦶` | `ato` | `ato` | water | `Tier A` |
| 23 | `𐦨𐦮𐦡` | `mẖe` | `mẖe` | abundant | `Tier A` |
| 24 | `𐦧𐦯𐦢𐦮𐦡𐦲𐦡𐦱` | `psiẖekese` | `psi-he-ke-se` | [?]-V.BEN-ABL/ALL-GEN | `Tier C` |
| 25 | `𐦭𐦨𐦬𐦣𐦬` | `ḫmlol` | `ḫm-lo-l` | [?]-DET.COP-DET | `Tier C` |
| 26 | `𐦤𐦡𐦴𐦭𐦲𐦡𐦱` | `yetḫkese` | `yetḫ-ke-se` | [?]-ABL/ALL-GEN | `Tier C` |
| 27 | `𐦠𐦵𐦧𐦣` | `atepo` | `atep-o` | [?]-PRED | `Tier C` |
| 28 | `𐦲𐦡𐦷𐦣𐦴𐦬` | `kedotl` | `kedot-l` | [?]-DET | `Tier C` |
| 29 | `𐦤𐦡𐦴𐦭𐦲𐦡𐦱` | `yetḫkese` | `yetḫ-ke-se` | [?]-ABL/ALL-GEN | `Tier C` |

## Great Stela of Amanirenas & Akinidad (Hamadab, blind_test_royal — opening 50 tokens)
**Inscription:** REM 1003 | **Site:** Hamadab | **Genre:** royal_stela | **Full Clean Tokens:** 340 | **Lacuna Barriers (`□`):** 10
**Mode:** `standard` | **Tokens:** 50 (50 non-lacuna) | **Tier A:** 25 | **Tier B:** 1 | **Tier C:** 18 | **Tier D:** 6

| # | Meroitic Cursive (`U+109A0`) | Transliteration | Morphology | Interlinear Gloss | Tier |
|---:|---|---|---|---|---|
| 1 | `𐦠𐦨𐦩𐦢𐦫𐦡𐦩𐦱` | `amnirense` | `amniren-se` | [?]-GEN | `Tier C` |
| 2 | `𐦳𐦣𐦫𐦡𐦬𐦢` | `qoreli` | `qore-li` | ruler-DET | `Tier A` |
| 3 | `𐦲𐦷𐦥𐦡𐦬𐦢` | `kdweli` | `kdwe-li` | [?]-DET | `Tier C` |
| 4 | `𐦤𐦢𐦴𐦩𐦢𐦷𐦡𐦦𐦭𐦡𐦬` | `yitnidebḫel` | `yitnide-b-xe-l` | [?]-PL-V.BEN-DET | `Tier C` |
| 5 | `𐦳𐦣𐦫𐦡𐦤𐦢` | `qoreyi` | `qore-yi` | ruler-VOC | `Tier A` |
| 6 | `𐦠𐦲𐦢𐦩𐦢𐦷𐦷` | `akinidd` | `akinidd` | [?] | `Tier D` |
| 7 | `𐦧𐦳𐦫𐦪𐦤𐦢` | `pqrneyi` | `pqr-ne-yi` | prince-SUF-VOC | `Tier A` |
| 8 | `𐦧𐦡𐦯𐦶𐦪𐦤𐦢` | `pestoneyi` | `pesto-ne-yi` | viceroy-SUF-VOC | `Tier A` |
| 9 | `𐦧𐦳𐦫` | `pqr` | `pqr` | prince | `Tier A` |
| 10 | `𐦳𐦣𐦫𐦢𐦱𐦬` | `qorisel` | `qor-i-se-l` | ruler-VOC-GEN-DET | `Tier A` |
| 11 | `𐦳𐦣𐦫` | `qor` | `qor` | ruler | `Tier A` |
| 12 | `𐦭𐦫𐦧𐦭𐦡𐦬𐦥` | `ḫrpḫelw` | `ḫrpḫe-l-w` | governor (?)-DET-SUF | `Tier A` |
| 13 | `𐦳𐦡𐦯` | `qes` | `qes` | Kush | `Tier A` |
| 14 | `𐦠𐦫𐦨𐦡𐦤𐦣𐦱𐦬𐦢` | `armeyoseli` | `armey-o-se-li` | [?]-PRED-GEN-DET | `Tier C` |
| 15 | `𐦳𐦣𐦫` | `qor` | `qor` | ruler | `Tier A` |
| 16 | `𐦭𐦫𐦧𐦭𐦡𐦬` | `ḫrpḫel` | `ḫrpḫe-l` | governor (?)-DET | `Tier A` |
| 17 | `𐦠𐦭𐦫𐦣𐦱𐦬` | `aḫrosel` | `aḫr-o-se-l` | [?]-PRED-GEN-DET | `Tier C` |
| 18 | `𐦠𐦴𐦦𐦡` | `atbe` | `atbe` | [?] | `Tier D` |
| 19 | `𐦴𐦨𐦣𐦴` | `tmot` | `tmot` | [?~Eg:tmṱ] | `Tier B` |
| 20 | `𐦭𐦫𐦧𐦭𐦬` | `ḫrpḫl` | `ḫrpḫ-l` | [?]-DET | `Tier C` |
| 21 | `𐦠𐦫𐦨𐦢𐦬` | `armil` | `arm-i-l` | [?]-VOC-DET | `Tier C` |
| 22 | `𐦳𐦡𐦯𐦶` | `qesto` | `qes-to` | Kush-V/LOC | `Tier A` |
| 23 | `𐦠𐦦𐦫𐦱𐦬` | `abrsel` | `abr-se-l` | man-GEN-DET | `Tier A` |
| 24 | `𐦤𐦡𐦲𐦡𐦷𐦢` | `yekedi` | `yeked-i` | [?]-VOC | `Tier C` |
| 25 | `𐦲𐦷𐦢𐦱𐦬` | `kdisel` | `kdise-l` | sister-DET | `Tier A` |
| 26 | `𐦠𐦫𐦱𐦬𐦢` | `arseli` | `ar-se-li` | boy-GEN-DET | `Tier A` |
| 27 | `𐦴𐦲𐦲` | `tkk` | `tkk` | plunder | `Tier A` |
| 28 | `𐦤𐦡𐦨𐦣𐦳𐦡` | `yemoqe` | `yemoqe` | [?] | `Tier D` |
| 29 | `𐦳𐦡𐦦𐦡𐦱𐦥𐦢` | `qebesewi` | `qebe-se-wi` | [?]-GEN-COP | `Tier C` |
| 30 | `𐦤𐦡𐦫𐦲𐦢` | `yerki` | `yer-k-i` | milk-SUF-VOC | `Tier A` |
| 31 | `𐦠𐦫𐦨𐦡𐦤𐦱𐦬𐦭𐦡` | `armeyselḫe` | `armey-se-l-xe` | [?]-GEN-DET-V.BEN | `Tier C` |
| 32 | `𐦠𐦷𐦭𐦢𐦵` | `adḫite` | `adḫ-i-te` | [?]-VOC-LOC | `Tier C` |
| 33 | `𐦳𐦡𐦧𐦡𐦫` | `qeper` | `qeper` | [?] | `Tier D` |
| 34 | `𐦠𐦦𐦫` | `abr` | `abr` | man | `Tier A` |
| 35 | `32` | `32` | `32` | NUM(32) | `Tier A` |
| 36 | `𐦲𐦷𐦢` | `kdi` | `kdi` | woman | `Tier A` |
| 37 | `135` | `135` | `135` | NUM(135) | `Tier A` |
| 38 | `𐦳𐦣𐦬𐦡𐦦` | `qoleb` | `qo-leb` | this (demonstrative)-DET.PL | `Tier A` |
| 39 | `𐦤𐦡𐦷𐦭𐦢` | `yedḫi` | `yedḫ-i` | [?]-VOC | `Tier C` |
| 40 | `𐦠𐦫𐦦𐦭𐦵𐦲𐦡` | `arbḫteke` | `ar-bxte-ke` | boy-V.PL.DAT-IMP-ABL/ALL | `Tier A` |
| 41 | `𐦧𐦳𐦫𐦬𐦢` | `pqrli` | `pqr-li` | prince-DET | `Tier A` |
| 42 | `𐦤𐦡𐦷𐦣` | `yedo` | `yed-o` | [?]-PRED | `Tier C` |
| 43 | `𐦳𐦡𐦯𐦬𐦢` | `qesli` | `qes-li` | Kush-DET | `Tier A` |
| 44 | `𐦢𐦨𐦬𐦣𐦲𐦡` | `imloke` | `im-lo-ke` | [?]-DET.COP-ABL/ALL | `Tier C` |
| 45 | `𐦴𐦫𐦣𐦷𐦡𐦦` | `trodeb` | `trode-b` | [?]-PL | `Tier C` |
| 46 | `𐦠𐦦𐦡𐦲𐦦` | `abekb` | `abe-k-b` | [?]-SUF-PL | `Tier C` |
| 47 | `𐦨𐦱𐦷𐦡𐦴𐦷` | `msedetd` | `msedetd` | [?] | `Tier D` |
| 48 | `𐦪𐦫𐦣` | `nero` | `ner-o` | [?]-PRED | `Tier C` |
| 49 | `𐦡𐦷𐦡𐦵𐦳` | `edeteq` | `edeteq` | [?] | `Tier D` |
| 50 | `𐦴𐦫𐦣𐦪𐦬` | `tronel` | `tr-o-ne-l` | [?]-PRED-SUF-DET | `Tier C` |

## Great Stela of King Taneyidamani (Gebel Barkal, blind_test_royal — opening 50 tokens)
**Inscription:** REM 1044 | **Site:** Gebel Barkal | **Genre:** royal_stela | **Full Clean Tokens:** 722 | **Lacuna Barriers (`□`):** 47
**Mode:** `standard` | **Tokens:** 50 (48 non-lacuna) | **Tier A:** 16 | **Tier B:** 0 | **Tier C:** 15 | **Tier D:** 19

| # | Meroitic Cursive (`U+109A0`) | Transliteration | Morphology | Interlinear Gloss | Tier |
|---:|---|---|---|---|---|
| 1 | `𐦳𐦣𐦫𐦡` | `qore` | `qore` | ruler | `Tier A` |
| 2 | `𐦴𐦪𐦤𐦢𐦷𐦠𐦨𐦠𐦩𐦢` | `tneyidamani` | `tneyidaman-i` | [?]-VOC | `Tier C` |
| 3 | `𐦠𐦬𐦡𐦳𐦡𐦱` | `aleqese` | `aleqe-se` | [?]-GEN | `Tier C` |
| 4 | `𐦢𐦦𐦬𐦧` | `iblp` | `iblp` | [?] | `Tier D` |
| 5 | `𐦨𐦩𐦢` | `mni` | `mni` | Amun | `Tier A` |
| 6 | `𐦯𐦢` | `si` | `si` | [?] | `Tier D` |
| 7 | `𐦨𐦷𐦡` | `mde` | `mde` | [?] | `Tier D` |
| 8 | `𐦬𐦥` | `lw` | `lw` | [?] | `Tier D` |
| 9 | `𐦵𐦫𐦢𐦵` | `terite` | `ter-i-te` | [?]-VOC-LOC | `Tier C` |
| 10 | `𐦠𐦨𐦩𐦧𐦵` | `amnpte` | `amnpte` | Amun of Napata | `Tier A` |
| 11 | `𐦵𐦱` | `tese` | `tese` | [?] | `Tier D` |
| 12 | `𐦬𐦥` | `lw` | `lw` | [?] | `Tier D` |
| 13 | `𐦵` | `te` | `te` | [?] | `Tier D` |
| 14 | `𐦫𐦢𐦴𐦲𐦶` | `ritkto` | `rit-k-to` | [?]-SUF-V/LOC | `Tier C` |
| 15 | `𐦳𐦡𐦯` | `qes` | `qes` | Kush | `Tier A` |
| 16 | `𐦯𐦣𐦫𐦱` | `sorse` | `sor-se` | [?]-GEN | `Tier C` |
| 17 | `𐦢𐦧𐦬𐦵` | `iplte` | `ip-l-te` | [?]-DET-LOC | `Tier C` |
| 18 | `𐦡𐦳𐦡𐦭𐦨` | `eqeḫm` | `eqeḫm` | [?] | `Tier D` |
| 19 | `𐦷𐦡` | `de` | `de` | [?] | `Tier D` |
| 20 | `𐦩𐦲` | `nk` | `nk` | [?] | `Tier D` |
| 21 | `□` | `□` | `□` | [LACUNA] | `Tier D` |
| 22 | `𐦧𐦣𐦨` | `pom` | `pom` | [?] | `Tier D` |
| 23 | `𐦲𐦡𐦲` | `kek` | `ke-k` | [?]-SUF | `Tier C` |
| 24 | `𐦴𐦳𐦪` | `tqne` | `tq-ne` | [?]-SUF | `Tier C` |
| 25 | `𐦬` | `l` | `l` | give | `Tier A` |
| 26 | `𐦳𐦡𐦯` | `qes` | `qes` | Kush | `Tier A` |
| 27 | `𐦢𐦮𐦬𐦮𐦶` | `iẖlẖto` | `iẖlẖ-to` | [?]-V/LOC | `Tier C` |
| 28 | `𐦠𐦦𐦫𐦱` | `abrse` | `abr-se` | man-GEN | `Tier A` |
| 29 | `𐦬` | `l` | `l` | give | `Tier A` |
| 30 | `𐦡𐦲𐦡𐦷` | `eked` | `eked` | [?] | `Tier D` |
| 31 | `𐦲𐦷𐦢𐦱` | `kdise` | `kdise` | sister | `Tier A` |
| 32 | `𐦬` | `l` | `l` | give | `Tier A` |
| 33 | `𐦡𐦫𐦲` | `erk` | `erk` | take | `Tier A` |
| 34 | `𐦡𐦱𐦦𐦡` | `esebe` | `esebe` | [?] | `Tier D` |
| 35 | `𐦩𐦴` | `nt` | `nt` | [?] | `Tier D` |
| 36 | `□` | `□` | `□` | [LACUNA] | `Tier D` |
| 37 | `𐦲` | `k` | `k` | [?] | `Tier D` |
| 38 | `𐦠𐦨𐦩𐦧` | `amnp` | `amnp` | Amun of Napata | `Tier A` |
| 39 | `𐦠𐦫𐦫𐦡𐦶` | `arreto` | `arre-to` | [?]-V/LOC | `Tier C` |
| 40 | `𐦨𐦲` | `mk` | `mk` | god | `Tier A` |
| 41 | `𐦬𐦵` | `lte` | `lte` | [?] | `Tier D` |
| 42 | `𐦩𐦴𐦲𐦵` | `ntkte` | `nt-k-te` | [?]-SUF-LOC | `Tier C` |
| 43 | `𐦠𐦨𐦩𐦧𐦵` | `amnpte` | `amnpte` | Amun of Napata | `Tier A` |
| 44 | `𐦡𐦳𐦡𐦴𐦢` | `eqeti` | `eqet-i` | [?]-VOC | `Tier C` |
| 45 | `𐦯𐦭𐦡` | `sḫe` | `sḫe` | [?] | `Tier D` |
| 46 | `𐦡𐦳𐦡𐦬𐦣𐦮𐦡` | `eqeloẖe` | `eqe-lo-he` | [?]-DET.COP-V.BEN | `Tier C` |
| 47 | `𐦠𐦨𐦩𐦧` | `amnp` | `amnp` | Amun of Napata | `Tier A` |
| 48 | `𐦳𐦣𐦫𐦣` | `qoro` | `qor-o` | ruler-PRED | `Tier A` |
| 49 | `𐦨𐦫𐦴𐦭𐦡` | `mrtḫe` | `mrt-xe` | [?]-V.BEN | `Tier C` |
| 50 | `𐦡𐦷𐦭𐦪` | `edḫne` | `edḫ-ne` | [?]-SUF | `Tier C` |

## Kalabsha Inscription of King Kharamadoye (Talmis, blind_test_royal — opening 45 tokens)
**Inscription:** REM 0094 | **Site:** Kalabsha | **Genre:** royal_stela | **Full Clean Tokens:** 226 | **Lacuna Barriers (`□`):** 3
**Mode:** `standard` | **Tokens:** 45 (45 non-lacuna) | **Tier A:** 16 | **Tier B:** 0 | **Tier C:** 20 | **Tier D:** 9

| # | Meroitic Cursive (`U+109A0`) | Transliteration | Morphology | Interlinear Gloss | Tier |
|---:|---|---|---|---|---|
| 1 | `𐦭𐦫𐦨𐦷𐦣𐦤𐦡` | `ḫrmdoye` | `ḫrmdoye` | [?] | `Tier D` |
| 2 | `𐦳𐦣𐦫𐦡` | `qore` | `qore` | ruler | `Tier A` |
| 3 | `𐦠𐦫𐦢𐦵𐦪𐦬` | `aritenel` | `ari-te-ne-l` | [?]-LOC-SUF-DET | `Tier C` |
| 4 | `𐦨𐦷𐦡𐦱` | `mdese` | `mde-se` | [?]-GEN | `Tier C` |
| 5 | `𐦨𐦩𐦢𐦴𐦲𐦡` | `mnitke` | `mnit-ke` | [?]-ABL/ALL | `Tier C` |
| 6 | `𐦨𐦲𐦬𐦡𐦦` | `mkleb` | `mk-leb` | god-DET.PL | `Tier A` |
| 7 | `𐦤𐦡𐦫𐦡𐦳𐦡` | `yereqe` | `yereqe` | south | `Tier A` |
| 8 | `𐦳𐦤𐦢𐦴𐦮𐦬` | `qyitẖl` | `qyitẖ-l` | [?]-DET | `Tier C` |
| 9 | `𐦤𐦡𐦱𐦦𐦣𐦮𐦡` | `yeseboẖe` | `yese-b-o-he` | [?]-PL-PRED-V.BEN | `Tier C` |
| 10 | `𐦳𐦫𐦬𐦡𐦦` | `qrleb` | `qr-leb` | ruler-DET.PL | `Tier A` |
| 11 | `𐦴𐦫𐦣𐦱` | `trose` | `tr-o-se` | [?]-PRED-GEN | `Tier C` |
| 12 | `𐦠𐦫𐦢𐦵𐦪` | `aritene` | `ar-i-te-ne` | boy-VOC-LOC-SUF | `Tier A` |
| 13 | `𐦵𐦫𐦡𐦲𐦡𐦬𐦢𐦱` | `terekelise` | `tere-ke-li-se` | [?]-ABL/ALL-DET-GEN | `Tier C` |
| 14 | `𐦷𐦦𐦬𐦢𐦬𐦭` | `dblilḫ` | `dblilḫ` | [?] | `Tier D` |
| 15 | `𐦳𐦫𐦲𐦡` | `qrke` | `qr-ke` | ruler-ABL/ALL | `Tier A` |
| 16 | `𐦳𐦣𐦫𐦡` | `qore` | `qore` | ruler | `Tier A` |
| 17 | `𐦨𐦩𐦧𐦵𐦱` | `mnptese` | `mnp-te-se` | Amun of Napata-LOC-GEN | `Tier A` |
| 18 | `𐦬𐦥` | `lw` | `lw` | [?] | `Tier D` |
| 19 | `𐦳𐦣𐦫𐦡𐦤𐦢` | `qoreyi` | `qore-yi` | ruler-VOC | `Tier A` |
| 20 | `𐦴𐦭` | `tḫ` | `tḫ` | [?] | `Tier D` |
| 21 | `𐦨𐦩𐦣𐦵` | `mnote` | `mn-o-te` | [?]-PRED-LOC | `Tier C` |
| 22 | `𐦱` | `se` | `se` | [?] | `Tier D` |
| 23 | `𐦬𐦥` | `lw` | `lw` | [?] | `Tier D` |
| 24 | `𐦴𐦭𐦪𐦤𐦢` | `tḫneyi` | `tḫ-ne-yi` | [?]-SUF-VOC | `Tier C` |
| 25 | `𐦳𐦫` | `qr` | `qr` | ruler | `Tier A` |
| 26 | `𐦠𐦫𐦢𐦵𐦪𐦬𐦢𐦱` | `aritenelise` | `arite-ne-li-se` | [?]-SUF-DET-GEN | `Tier C` |
| 27 | `𐦬𐦥` | `lw` | `lw` | [?] | `Tier D` |
| 28 | `𐦳𐦫𐦪𐦤𐦢` | `qrneyi` | `qr-ne-yi` | ruler-SUF-VOC | `Tier A` |
| 29 | `𐦯𐦣𐦦` | `sob` | `so-b` | [?]-PL | `Tier C` |
| 30 | `𐦭𐦬𐦦𐦢` | `ḫlbi` | `ḫlbi` | bull | `Tier A` |
| 31 | `𐦬𐦢𐦱` | `lise` | `li-se` | [?]-GEN | `Tier C` |
| 32 | `𐦬𐦥` | `lw` | `lw` | [?] | `Tier D` |
| 33 | `𐦯𐦣𐦦𐦪𐦤𐦢` | `sobneyi` | `so-b-ne-yi` | [?]-PL-SUF-VOC | `Tier C` |
| 34 | `𐦴𐦭` | `tḫ` | `tḫ` | [?] | `Tier D` |
| 35 | `𐦨𐦩𐦣𐦵𐦱𐦬𐦥` | `mnoteselw` | `mnote-se-l-w` | [?]-GEN-DET-SUF | `Tier C` |
| 36 | `𐦴𐦭𐦪𐦤𐦢` | `tḫneyi` | `tḫ-ne-yi` | [?]-SUF-VOC | `Tier C` |
| 37 | `𐦠𐦫𐦡𐦴𐦵` | `arette` | `aret-te` | [?]-LOC | `Tier C` |
| 38 | `𐦥𐦣𐦯𐦱𐦬𐦥` | `wosselw` | `wos-se-l-w` | Isis-GEN-DET-SUF | `Tier A` |
| 39 | `𐦭𐦢𐦫𐦡𐦴𐦵𐦪𐦤𐦢` | `ḫiretteneyi` | `ḫiret-te-ne-yi` | [?]-LOC-SUF-VOC | `Tier C` |
| 40 | `𐦭𐦫𐦧𐦭𐦡` | `ḫrpḫe` | `ḫrpḫe` | governor (?) | `Tier A` |
| 41 | `𐦨𐦲𐦡𐦷𐦣𐦲𐦡𐦬𐦢𐦱𐦬𐦥` | `mkedokeliselw` | `mkedokeli-se-l-w` | [?]-GEN-DET-SUF | `Tier C` |
| 42 | `𐦭𐦫𐦧𐦭𐦡𐦪𐦤𐦢` | `ḫrpḫeneyi` | `ḫrpḫe-ne-yi` | governor (?)-SUF-VOC | `Tier A` |
| 43 | `𐦵𐦫𐦢𐦱` | `terise` | `ter-i-se` | [?]-VOC-GEN | `Tier C` |
| 44 | `𐦨𐦩𐦧𐦵` | `mnpte` | `mnp-te` | Amun of Napata-LOC | `Tier A` |
| 45 | `𐦧𐦷𐦮𐦣𐦱` | `pdẖose` | `pdẖ-o-se` | [?]-PRED-GEN | `Tier C` |
