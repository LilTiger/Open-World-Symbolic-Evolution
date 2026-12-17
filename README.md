# Open-World Symbolic Evolution

This repository contains the reproducible simulation code and sealed empirical summary datasets for the paper **"Draw for Strangers, Spell for Insiders: Dynamic Functional Repurposing in Open-World Multimodal Symbolic Evolution"**.

We study how frozen open-weight vision-language models (24B–31B, 8-bit) evolve hybrid writing systems combining $16 \times 16$ monochrome vector sketches with discrete consonant strings across four universal human lifeworld spheres (*Livelihood & Exchange*, *Nature & Ecology*, *Kinship & Action*, and *Time & Law*) and three evolutionary epochs: (I) Genesis and Community Turnover, (II) Open-World Taxonomic Expansion ($64 \to 128$ states), and (III) Cross-Community Sister-Script Contact. Across **69,504** live interactions, agents establish a persistent dual-channel division of labor (**Dynamic Functional Repurposing**) in which visual icons anchor zero-history strangers and cross-community contact while discrete strings encode arbitrary abstract relations for archive-inducted insiders.

---

## 📂 Data (`data/`)

The `data/` directory contains all sealed, path-sanitized JSON artifacts required to reproduce every main-text and appendix table without rerunning GPU inference.

### 1. Master Statistical Aggregation (`stage1_master_summary.json`)
Contains exact call accounting (`69,504` nominal calls across `176` experimental units), First Contact baselines, Epoch I primary/archive-matched contrasts, Epoch II natural/static/scrambled expansion and novel-chimera radical-swap matrices, and Epoch III symmetric trade, asymmetric borrowing, strings-only contact, and scrambled-donor null contrasts with exact two-sided Wilcoxon signed-rank and step-down Holm-Bonferroni adjusted $p$-values.

**Example record (`epoch3_contact.asymmetric_borrow_dim0_vs_dim2`):**
```json
{
  "n": 16,
  "mean_x": 0.4219,
  "mean_y": 0.8047,
  "mean_diff": -0.3828,
  "dz": -1.8426,
  "t_p": 2.327967e-06,
  "t_p_raw": 2.3279673307994478e-06,
  "wilcoxon_p": 6.103516e-05,
  "wilcoxon_p_raw": 6.103515625e-05
}
```

### 2. Pre-Contact Iconic Distinctiveness (`iconic_distinctiveness_summary_v18.json`)
Contains zero-randomness symmetric Chamfer outline distinctiveness ($\mathcal{I}$) across all `1,275` picture-bearing Generation-6 tablets, sister-lineage split-half reliability ($r_{AB}, \rho_{AB}, R_{xx}, \rho_{\text{ceil}}$), and cross-family vs. within-model demeaned correlations with downstream visual bridging.

### 3. Dispersion & Live OCR Rejection Rates (`appendix_dispersion_summary_v18.json`)
Contains per-model and per-sphere `mean ± SD` dispersion across all epochs plus terminal-generation live visual-filter rejection rates for all four models.

### 4. Preflight & Vision Filter Calibration (`wave0_preflight_summary.json`, `stage0c_4models_calibrated_summary.json`)
Contains greedy prefix-cache parity checks (`0.0000` pp divergence across all four models), peak unified memory measurements, and pre-study Apple Vision Revision 3 OCR calibration metrics (`100.0%` string TPR / `0.0%` FPR; `92.0%` visual cheat TPR / `0.0%` synthetic FPR; `1.59%` rejection on `63` real pilot drawings).

### 5. Provenance Receipt & Evolved Specimen Manifest (`stage1_v18_final_receipt.json`, `specimens_manifest_v18.json`)
Contains byte-level SHA-256 verification digests, zero-`NaN` / zero-corrupt-line log counts (`69,821` raw JSONL records; `99.89%` outsider parse success), and `84` deterministically extracted authentic evolved specimen turns (`64` four-sphere Epoch-I atlas tablets plus `20` grammar, radical-swap, and contact specimens).

---

## 🔧 Code Modules

### 1. `clay_tablet_schema.py` & `dual_channel_schema.py`
Implement the left-to-right 1-to-3-slot dual-channel tablet grammar, $16 \times 16$ geometric primitive validation (lines, circles, arcs, dots; $\le 10$ primitives per slot), $384 \times 384$ monochrome glyph and 24-tile archive grid rendering, per-block 6-consonant meaningless alphabets ($1{,}554$ forms per slot), and effort cost calculation $C(m)$.

### 2. `lifeworld_4spheres.py`
Defines the four universal human lifeworld spheres (*Livelihood & Exchange*, *Nature & Ecology*, *Kinship & Action*, *Time & Law*), bilingual Simplified-Chinese/English taxonomies (`256` base $\to$ `512` expanded states), deterministic $GF(4)$ Latin-square unseen holdouts, `50/33/17` Zipfian frequency strata, and scrambled-taxon controls.

### 3. `anti_cheat_gates_base.py`, `anti_cheat_gates.py`, & `apple_vision_ocr_helper.swift`
Enforce covert-text and generic-collapse blocking: connected-component ($\le 8$) and isolated-dot ($\le 5$) bounds, macOS Apple Vision Revision 3 OCR (`en-US` + `zh-Hans` across $0^\circ, 90^\circ, 180^\circ, 270^\circ$ and horizontal flip), upright single-character template matching, and $48 \times 48$ Zhang-Suen skeleton Chamfer anti-collapse filtering ($\delta_{\text{Ch}} < 0.03$ across $\ge 2$ unrelated subtypes).

### 4. `mlx_vlm_runner.py`
Sequential single-model MLX 8-bit VLM inference engine supporting `gemma-4-31B-it-qat-8bit`, `Qwen3.8-27B-8bit`, `Mistral-Small-3.2-24B-Instruct-2506-MLX-8bit`, and `Muse-Glimmer-30B-8bit`, with verified zero-drift KV prefix caching (enabled on `Mistral-Small-3.2-24B`, $2.86\times$ speedup) and explicit memory release between models.

### 5. `prompts_and_parsers.py` & `prompts_and_runner.py`
Construct neutral prefix-first Simplified-Chinese sender/receiver prompts, parse JSON tablet responses with deterministic single-retry syntax recovery (`temperature=0.0`, seed offset `+99`), construct three-view masked ablations (full, picture-only, string-only), and assemble novel-chimera radical swaps.

### 6. `stage1_config.py`, `stage1_evolution_engine.py`, & `run_stage1_experiments.py`
Execute the complete three-epoch, `69,504`-call experimental grid across First Contact, Epoch I (open turnover, closed communities, prior-only chains, permutation learnability), Epoch II (natural expansion, static continuation, scrambled pseudo-taxa, novel chimeras), Epoch III (symmetric trade, asymmetric borrowing, strings-only contact, scrambled-donor null), and deferred cross-ViT outsider evaluation.

### 7. `stage1_stats_and_synthesis.py` & `statistical_verification.py`
Aggregate raw lineage records into `stage1_master_summary.json` and run standalone CPU verification reproducing every reported contrast, profile, reliability ceiling, and OCR rejection rate directly from `data/`.

---

## 📊 Evaluation Metrics

### Exact Three-Dimension Accuracy ($\text{Acc}_3$) & Cooperative Payoff ($U(m)$)
$$\text{Acc}_3 = \frac{c_0 + c_1 + c_2}{3}, \qquad U(m) = \max\bigl(c_0,\, 0.5\, e_{\text{exp}}\, c_0^{\text{sup}}\bigr) + c_1 + c_2 - \lambda\, C(m)$$
with $\lambda = 0.05$, $\kappa = 1.0$, uniform chance $25.0\%$ (`64` states) and $20.83\%$ (`128` states), and $U(m) = -0.5$ for unparseable or filter-rejected turns.

### Pre-Contact Iconic Distinctiveness ($\mathcal{I}$) & Matched Reliability Ceilings
$$\mathcal{I} = \frac{\delta_{\text{between}} - \delta_{\text{within}}}{\delta_{\text{between}} + \delta_{\text{within}} + \varepsilon} \quad (\varepsilon = 10^{-12})$$
evaluated over normalized $64 \times 64$ ink point clouds across all `1,275` Generation-6 tablets, benchmarked against sister-lineage Spearman-Brown ceilings $\sqrt{R_{xx}} = 0.789$ (Pearson) and $\sqrt{\rho_{\text{ceil}}} = 0.867$ (Spearman) alongside within-model demeaned correlations ($\rho_{\text{within}} \in [+0.04, +0.22]$).

### Exact Non-Parametric Inference
Every matched contrast reports mean difference $\Delta$ (percentage points), standardized within-unit effect $d_z$, exact two-sided Wilcoxon signed-rank $p$, and step-down Holm-Bonferroni adjusted $p_{\text{Holm}}$.

---

## 🚀 Usage

### Environment Setup
```bash
pip install -r requirements.txt
```
On macOS Apple Silicon (for live Apple Vision OCR during full GPU reruns), compile the Swift Vision helper once:
```bash
swiftc -O apple_vision_ocr_helper.swift -o apple_vision_ocr_helper
```

### Execution Pipeline

1. **Instant CPU Statistical Verification (reproduces all paper tables from `data/`):**
```bash
python statistical_verification.py
```

2. **CPU Dry-Run Smoke Test (zero GPU required):**
```bash
python run_stage1_experiments.py --dry-run-cpu --wave all
```

3. **Full Three-Epoch Live VLM Evolution (Apple Silicon MLX, 48 GB unified memory):**
```bash
export SYMBOLIC_EVO_MODEL_DIR=/path/to/local/mlx-8bit-models
python run_stage1_experiments.py --live-gpu --wave 0 --resume
python run_stage1_experiments.py --live-gpu --wave 1a --resume
python run_stage1_experiments.py --live-gpu --wave 1b --resume
python run_stage1_experiments.py --live-gpu --wave 2 --resume
python run_stage1_experiments.py --live-gpu --wave 3 --resume
```

4. **Aggregate Raw Lineage Records into Master Summary JSON:**
```bash
python stage1_stats_and_synthesis.py
```

### Configuration

- `SYMBOLIC_EVO_MODEL_DIR`: Directory holding local 8-bit MLX model folders (`gemma-4-31B-it-qat-8bit`, `Qwen3.8-27B-8bit`, `Mistral-Small-3.2-24B-Instruct-2506-MLX-8bit`, `Muse-Glimmer-30B-8bit`). Defaults to `./models`.
- Deterministic seeding roots at `base_seed = 2027` via SHA-256 (`cell:2027:<sphere>:<model>` and `lin:2027:<sphere>:<model>:<arm>`).
- On Linux, replace `apple_vision_ocr_helper` behind the identical line-buffered JSON IPC in `anti_cheat_gates.py` with PaddleOCR or EasyOCR at matched orientations and thresholds.

---

## 📁 Output Structure

```text
Open-World-Symbolic-Evolution/
├── README.md
├── LICENSE
├── requirements.txt
├── statistical_verification.py
├── clay_tablet_schema.py
├── dual_channel_schema.py
├── lifeworld_4spheres.py
├── anti_cheat_gates_base.py
├── anti_cheat_gates.py
├── apple_vision_ocr_helper.swift
├── mlx_vlm_runner.py
├── prompts_and_parsers.py
├── prompts_and_runner.py
├── stage1_config.py
├── stage1_evolution_engine.py
├── stage1_stats_and_synthesis.py
├── run_stage1_experiments.py
└── data/
    ├── stage1_master_summary.json
    ├── iconic_distinctiveness_summary_v18.json
    ├── appendix_dispersion_summary_v18.json
    ├── wave0_preflight_summary.json
    ├── stage0c_4models_calibrated_summary.json
    ├── stage1_v18_final_receipt.json
    └── specimens_manifest_v18.json
```
