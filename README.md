# Sparse Evolutionary Priors vs Local Charts: Cross-Species Vocalizations & Exosomatic Signaling

**Live Interactive Inline Audio Showcase & Proof (GitHub Pages):**  
**[https://atlas3dss.github.io/sparse-species-prior-charts/](https://atlas3dss.github.io/sparse-species-prior-charts/)**

![Six-panel S=0 proof of sparse evolutionary priors vs species-local charts on 3,181 real mammal vocalizations](docs/sparse_species_prior_proof.png)

## 1. Upfront Credit: Who Said It First

**This repository does not claim to invent evolutionary signaling continuity, biosemiotics, or the critique of "Universal Animal Translators."** Every foundational piece belongs to prior researchers who came first:
- **Evolutionary Signaling Across Kingdoms:** **John Maynard Smith & David Harper (*Animal Signals*, 2003)** unified game-theoretic signaling from bacterial quorum sensing to vertebrate vocalizations and bowerbird displays; **Biosemiotics** (**Thomas Sebeok**, **Jesper Hoffmeyer**, **Kalevi Kull**) qualitatively connected microbial chemical semiosis, animal umwelts, and human sign-making decades ago.
- **Critique of the "Universal Animal Translator":** **Earth Species Project (ESP)** and **Project CETI** already reject the pop-science universal-translator myth in favor of species-specific phonology and clan-local dialects.
- **Empirical Multi-Species Mammal Valence Dataset & Cross-Species ML:** **Romain Adrien Lefèvre, Ciara Cleo-Rose Sypherd, & Élodie Floriane Mandel-Briefer (*iScience*, 2025; Zenodo `10.5281/zenodo.14636641`, `CC-BY-4.0`)**—building on primary field recordings by **Padilla de la Torre, Maigrot, Filippi, McElligott, & Hillmann**—collected and published the `3,181`-call, `7`-species ungulate dataset audited here and already evaluated cross-species ML (XGBoost) on it.

## 2. Working Hypotheses (What We Think Might Be True — Contestable Under `S=0`)

Building strictly on the prior art above, we propose **three working, falsifiable hypotheses** (explicitly open to refutation, not settled dogma), each paired with a quantitative **PVF kill predicate**:
1. **Sparse Prior + Local Charts > Dense Universal Models:** Rather than training one dense multi-species "universal" embedding, separating a tiny conserved evolutionary prior (e.g., call duration/arousal) from small, sign-flippable species-local charts may generalize better—especially for rare or small-sample species—because species-local spectral polarity literally flips even inside the same biological species (*Sus scrofa*).
   - *Kill Predicate (`H1`):* Falsified if a species-blind `10D` LOSO model beats animal-ID-grouped species-local charts on `>= 4/7` species (or achieves higher 7-species macro AUROC than local charts), OR if the zero-training `1D` duration prior drops below `0.55` macro AUROC or loses sign consistency (`< 5/7` species positive).
2. **Cross-Silo Geometric Bridge (`M ⊕ TM` & Orthogonal Subspaces):** The same local-chart vs universal-collapse failure mode may connect five rarely linked fields: ant pheromone error diphthongs (*Czaczkes* vs *Dorigo*), social-parasite foveal spoofing (*Barbero/Casacci*), blind `(f × τ_IPI × Δt_ICI)` marine hydrophone subspaces (*Møhl/Teloni/Dicke*), contact-language & sign-language seams (*Myers-Scotton/Brentari*), and exosomatic extended-phenotype displays (*Grassé/Dawkins/Endler/Kawase* + human subculture).
   - *Kill Predicate (`H2`):* Falsified if held-out empirical datasets in `>= 2` of the linked domains show a single dense cross-group projection matching or beating local-chart adaptation within `<= 1.0 pp` without sign-flip collapse.
3. **Practical Low-Distortion Tooling:** Formalizing local charts may yield directly usable, zero-clipping conservation and audio primitives (`Toggle-OFF = 0.0`) rather than remaining a qualitative philosophy essay.
   - *Kill Predicate (`H3`):* Falsified if setting `strength = 0.0` produces any non-zero output drift (`toggle_off_diff != 0.0`) or if real recorded cat solicitation purr / dog growl / infant cry corpora (`N >= 30` calls/class) fail to separate above `80%` balanced accuracy under the 2D spectral-diphthong chart.

## 3. Call to Action for Zoologists, Entomologists, Ecologists, & Anthropologists: Preserve All Living Local Context Like a Seed Bank

Communication is not uniquely human. Even **Clifford Geertz**—whose canonical essay *"Deep Play"* (1972/1973) framed the Balinese fighting cock strictly as a human **exosomatic mirror** for constructed status hierarchy rather than as an autonomous avian communicator (a classic human-centered foveal blind spot)—nonetheless documented the birds' physical posture, handling, and interspecies tension in rich thick description. Later multispecies ethnography (**Kirksey & Helmreich 2010**; **Eduardo Kohn 2013**, *How Forests Think*) and biosemiotics explicitly closed that blind spot by extending thick local context to non-human living communities themselves.

**Communication may not be a universal manifold, but it is a general planetary medium across all life.** And by Shannon's Data Processing Inequality ($I(S; Z) \le I(S; Y) = 0$), once living transmission ends and a species' or community's local chart $S \subseteq \ker(\Pi)$ disappears without context-paired records, **no future AI—no matter how large—can ever interpolate it back from a dense universal model**.

**Our call to action:** Zoologists, entomologists, marine biologists, mycologists, microbiologists, botanists, anthropologists, and local/Indigenous stewards share a planetary responsibility to archive **context-paired local signaling charts across all life**—whale clan codas, bird & bowerbird dialects, sympatric insect & ant acoustic/chemical pairs, fungal/mycorrhizal and microbial chemical ecologies, mammal context-tagged vocalizations, endangered spoken languages, and regional sign phonologies—with the same urgency and rigor we bring to **DNA cryo-banks and the Svalbard Global Seed Vault** (always under non-extractive care, informed consent, and community sovereignty where human populations are involved).

## 4. Thesis: Generality (Sparse Survival Prior) Is Not Universality (Monolithic Translator)

Social organisms across kingdoms converge on a compact set of functional survival signals—**Recruit/Aggregate (`"come here"`)**, **Mate/Fuse (`"nice shoes"`)**, **Repel/Exclude (`"no, get away"`)**, **Alarm/Boundary (`"stop that"`)**, and (after parental care evolves) **Care/Distress Solicitation (`"momma"`)**. That functional basis is **general**, **NOT universal**: every species (and human subculture) maps those shared operators onto **mutually incompatible local sensory, chemical, acoustic, or exosomatic charts**.

We test this hypothesis under strict `S=0` falsification across **all `3,181` real recorded mammal vocalizations from `7` ungulate species** (**Zenodo `10.5281/zenodo.14636641`**, *Lefèvre, Sypherd & Mandel-Briefer*, `CC-BY-4.0`: Cow `1,254`, Pig `564`, Sheep `396`, Goat `361`, Horse `277`, Wild Boar `262`, Przewalski's Horse `67`), plus a **synthetic parametric sine/noise waveform** acoustic diphthong counterexample (`MVP-T4`, modeling reported *McComb 2009 / Faragó 2010 / Lingle 2014* spectral bands; **not** real recorded cat/dog/infant audio) and the 3-layer evolutionary & exosomatic atlas.

## S=0 Verification Summary (`MVP-T1..MVP-T3` Real Calls; `MVP-T4` Synthetic Parametric Waveforms; `MVP-T5` Literature Atlas)

### Compute Environment, Runtime & Model Parameter/Byte Overhead
- **Hardware & OS:** `AMD Ryzen 9 5900XT 16-Core Processor`, `62 GiB` host RAM, `Linux 6.8.0-149-generic (x86_64)`, Python `3.12.3`, CPU-only.
- **Measured runtime & RAM:** Full recomputation (`scripts/run_species_prior_benchmark.py`, 3,181 calls + 7-species LOSO + animal-grouped CV + synthetic `MVP-T4` + 6-panel PNG render) finishes in `0.50 s` wall time at `65,368 KB` (`63.8 MiB`) peak RSS.
- **Parameter & byte overhead (FP64):**
  - **Zero-train `1D` sparse prior (`log_dur`):** `0` trained parameters (`0` bytes learned weights).
  - **Naive `10D` universal ridge logistic regression:** `11` trained parameters (`10` weights + `1` bias = `88` B) + `20` scaler scalars (`10` means + `10` stds = `160` B) = `31` FP64 scalars (`248` B).
  - **Species-local `10D` ridge logistic regression (`7` species):** `77` trained parameters + `140` scaler scalars = `217` FP64 scalars (`1,736` B total across all 7 species).

### `MVP-T1`: Zero-Training `1D` Sparse Duration Prior vs `10D` Naive Universal LOSO vs Species-Local Chart CV (`3,181` Real Calls, Animal-ID Grouped)
| Species | `n` Calls | Zero-Train `1D` Sparse Prior (`duration`) | Naive `10D` Universal LOSO (other 6 spp.) | Species-Local Chart CV (Animal-ID Grouped) | Local vs Universal |
|---|---:|---:|---:|---:|---:|
| **Cow** | `1,254` | `0.5580` | `0.5043` | **`0.6684`** | **`+16.41 pp`** |
| **Goat** | `361` | **`0.5402`** | `0.4821` | `0.5385` | **`+5.63 pp`** |
| **Horse** | `277` | `0.5647` | `0.6182` | **`0.6290`** | **`+1.08 pp`** |
| **Pig** | `564` | `0.8639` | `0.8085` | **`0.8733`** | **`+6.48 pp`** |
| **Przewalski's Horse** | `67` | **`0.7263`** | `0.6040` | `0.6980` | **`+9.39 pp`** |
| **Sheep** | `396` | `0.5962` | `0.4406` | **`0.6532`** | **`+21.26 pp`** |
| **Wild Boar** | `262` | `0.7469` | `0.6479` | **`0.8282`** | **`+18.03 pp`** |
| **7-Species Macro Mean** | **`3,181`** | **`0.6566`** *(beats Universal on `6/7`!)* | **`0.5865`** | **`0.6984`** *(beats Universal on `7/7`, `p = 0.0156`)* | **`+11.18 pp`** |

- **Why the zero-training `1D` prior (`0.6566`) beats the trained `10D` "Universal Translator" (`0.5865`) on `6/7` unseen species (`+7.0 pp`):** `duration` is **`7/7` sign-consistent** across all species (distress/negative calls are longer, `p = 0.0156`), whereas the `10D` universal classifier exports species-local spectral weights whose signs **literally flip** across species—crashing Sheep (`0.441`) and Goat (`0.482`) below coin flip and Cow to exact chance (`0.504`).
- **Why Local-Chart Calibration wins (`7/7` over Universal, `0.6984`):** Fitting the local spectral chart within each species (strictly grouped by `Animal ID` so no individual animal leaks across folds) unlocks up to **`+21.26 pp`** (Sheep), **`+18.03 pp`** (Wild Boar), and **`+16.41 pp`** (Cow). And on tiny samples (`Przewalski n=67`), the `1D` sparse prior (`0.726`) slightly outperforms the `10D` local fit (`0.698`), demonstrating why starting from a sparse general prior before adapting locally avoids small-sample overfitting.

### `MVP-T2`: Exact Spectral Sign Flips Inside the Same Biological Species (*Sus scrofa*)
- **Duration (`log_dur`):** **`7/7` positive** (`Pig +1.563`, `WildBoar +0.913`, `Przewalski +0.888`, `Sheep +0.366`, `Horse +0.266`, `Cow +0.156`, `Goat +0.120`).
- **Spectral Brightness (`log_centroid`) & Harshness (`flatness`):** **Domestic Pig** negative isolation grunts are **darker & more tonal** (`d = -0.724` centroid, `-0.875` hi/lo tilt, `-1.005` flatness), whereas **Wild Boar** negative agonistic calls are **brighter & harsher** (`d = +1.059` centroid, `+0.799` hi/lo tilt, `+0.491` flatness)—opposite acoustic signs inside the exact same species *Sus scrofa*!

### `MVP-T3` (Real Calls) & `MVP-T4` (**SYNTHETIC** Sine/Noise Parametric Waveforms)
- **`MVP-T3` — Wild Boar (`n=262`, real Zenodo `14636641` calls):** Agonistic (`"No, get away"`, `0.859 s, 448 Hz, flatness 0.019`) is `2.0×` longer, `2.0×` brighter, and `3.2×` harsher than Food Anticipation (`0.424 s, 222 Hz, flatness 0.006`) and Affiliative (`0.562 s, 296 Hz, flatness 0.006`).
- **`MVP-T4` — SYNTHETIC Parametric Sine/Noise Cat-Purr vs Dog-Growl vs Infant-Cry Toy Model (`is_synthetic = true`, `certifies_zero_unknowns = false`, `Toggle-OFF = 0.0`):** Uses synthesized sine + filtered Gaussian noise waveforms in `scripts/run_species_prior_benchmark.py` (NOT real recorded cat, dog, or infant vocalizations) parameterized from reported spectral bands in *McComb et al. (2009)* (`26 Hz` purr + `380 Hz` embedded tonal cry), *Faragó et al. (2010)* (`55 Hz` harsh broadband growl), and *Lingle & Riede (2014)* (`440 Hz` harmonic arch). On these synthetic waveforms, a naive `1D` Morton low-frequency rule misclassifies the synthetic cat purr as a dog growl, whereas a `2D` local-chart spectral-diphthong projection separates all `3/3` synthetic waveforms with exact `Toggle-OFF = 0.0`. Empirical validation on real recorded cat/dog/infant corpora remains an open `[00]` item.

### `MVP-T5`: Three-Layer Sparse Evolutionary & Exosomatic Chart Matrix
- **Layer 0 (`~3.5 Gya`, Archaea / Bacteria / Fungi):** **Zero brains or intentional words**—convergent 4-operator survival-physics chemical game theory (`Recruit/Aggregate`, `Mate/Fuse`, `Repel/Exclude`, `Stress/Alarm`) via mutually incompatible species-local molecules. **Honest `S=0` break:** parental-care `"Momma!"` is **absent** in unicellular microbes.
- **Layer 1 (`~250+ Mya`, Vertebrates & Social Insects):** Adds `"Momma!"` care/distress solicitation + acoustic Motivation-Structural physics; arousal/duration generalizes across taxa while valence & spectral charts remain species-local.
- **Layer 2 (Exosomatic / Extended-Phenotype & Culture):** Doing things with external objects to hit a receiver's perceptual fovea—**NOT uniquely human** (ant stigmergy, weaverbird tensile nests, Great Bowerbird forced-perspective pebble avenues, pufferfish `2 m` sand mandalas, chimp buttress drumming, whale clan codas). Humans simply accelerated the **local-chart rewrite speed** (exposed shoulder, cologne, popped collar, loud straight-pipe exhaust), flipping the same ancient costly-salience operator between `"come here"` and `"get away"` across neighboring subcultures.

## Dedicated PhD & Prior-Art Lineage

We credit both the foundational pre-2009 discoverers and the empirical researchers whose open data and fieldwork make this audit possible:
- **Foundational Ancestors (Pre-2009):** **Charles Darwin** (1871, 1872); **Alexander Fleming** (1929); **John Tyler Bonner** (1947); **Nikolaas Tinbergen** (1952); **J. D. Levi** (1956); **Pierre-Paul Grassé** (1959, *stigmergy*); **Theo M. Konijn et al.** (1967); **Kenneth H. Nealson, Terry Platt & J. Woodland Hastings** (1970, *quorum sensing*); **Wolfgang Duntze, Vivian MacKay & Thomas R. Manney** (1970, *yeast $\alpha$-factor*); **Karl Esser & Rolf Blaich** (1973); **Amotz Zahavi** (1975, *handicap principle*); **Eugene S. Morton** (1977, *motivation-structural rules*); **Richard Dawkins** (1982, *extended phenotype*); **John J. Ohala** (1984, *frequency code*); **Nicholas E. & Elsie C. Collias** (1984, *weaverbird nests*); **Gerald Borgia** (1985, *bowerbirds*); **W. Claiborne Fuqua, Stephen C. Winans & E. Peter Greenberg** (1994); **Adam Clark Arcadi, Daniel Robert & Christophe Boesch** (1998); **Michael Hansell** (2000, 2005).
- **Modern Empirical PhDs (2009–2025):** **Karen McComb et al.** (2009, *Current Biology*, cat solicitation purr); **Tamás Faragó, Péter Pongrácz & Ádám Miklósi** (2010, *PLOS ONE*, dog growls); **John A. Endler, Lorna C. Endler & Natalie R. Doerr** (2010, *Current Biology*, Great Bowerbird forced perspective); **Guishan Zhang et al.** (2012, *ISME J.*, archaeal carboxyl-AHLs); **Susan Lingle & Tobias Riede** (2012, 2014, *Am. Nat.*, cross-species mammalian infant cries); **Hiroshi Kawase, Yoji Okata & Kimiaki Ito** (2013, *Sci. Rep.*, pufferfish seabed mandalas); **Zdenka Babikova et al.** (2013, *Ecol. Lett.*, mycorrhizal warning signals); **Piera Filippi et al.** (2017, *Proc. R. Soc. B*, arousal across 9 vertebrate classes); **Souvik Bhattacharyya et al.** (2020, *Nat. Commun.*, bacterial necro-signaling); and **Élodie F. Mandel-Briefer, Romain Adrien Lefèvre, Ciara Cleo-Rose Sypherd, Monica Padilla de la Torre, Anne-Laure Maigrot, Alan G. McElligott & Edna Hillmann** (Zenodo `14636641`, `CC-BY-4.0`, `3,181` real ungulate vocalizations).

## Honest `S=0` Caveats
1. Recorded contexts in Zenodo `14636641` are not identical across species (e.g., farm separation/isolation in Cow/Pig/Sheep vs naturally occurring agonistic interactions in Wild Boar and Przewalski's Horse)—which is itself part of why Pig and Wild Boar invert spectral sign.
2. Layer 0 archaeal/fungal signaling involves zero nervous systems or linguistic intent; it is strictly convergent survival-physics game theory with species-local chemical keys.
3. `certifies_zero_unknowns = false`.

## Reproduce Offline

```bash
python3 -B -W error scripts/verify_species_prior.py --strict-sums
python3 -B scripts/verify_species_prior.py --recompute
```

*Linked to `Atlas3DSS/bio-diphthong-local-chart`, `Atlas3DSS/contact-seams-vs-1bit-universal`, `Atlas3DSS/dicke-folded-ipi-denoiser`, and `Atlas3DSS/unlv-masters-thesis`.*
