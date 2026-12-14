# 🧬 In Silico Discovery & Bioisosteric Optimization of Dual-Target (*GyrB*/*ParE*) Antibacterial Candidates Against *Escherichia coli*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-D--MPNN-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit-3838ff)](https://www.rdkit.org/)
[![AutoDock Vina](https://img.shields.io/badge/Docking-AutoDock%20Vina%201.2-2E8B57)](https://vina.scripps.edu/)
[![OpenMM 8](https://img.shields.io/badge/MD%20Simulation-OpenMM%208%20GPU-1B365D)](https://openmm.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Author:** Lê Quang Trí — B.S. in Biotechnology, An Giang University – VNU-HCM  
> **Research Track:** Deep Learning for Drug Discovery | Computational Microbiology & Medicinal Chemistry  
> **Contact:** le472944@gmail.com

---

## 📌 Overview

Multidrug-resistant Gram-negative *Escherichia coli* poses a severe global threat due to its negatively charged lipopolysaccharide (LPS) outer membrane barrier, AcrAB-TolC efflux pumps, and rapid emergence of single-target resistance mutations.

This repository presents a **6-stage, fully reproducible *in silico* antibacterial discovery pipeline** combining **Directed Message Passing Neural Networks (D-MPNN)**, **Medicinal Chemistry Triage**, **multi-endpoint ADMET profiling**, **bioisosteric lead optimization**, **dual-target 3D docking** (*E. coli* DNA Gyrase B `PDB: 4DUH` and Topoisomerase IV ParE `PDB: 1S14`), and **all-atom GPU Molecular Dynamics (OpenMM 8)**.

### 🏆 Key Scientific Highlights

1. **Zero-Leakage Data Curation & Statistical Rigor (Stages 1–2):**
   - Curated 4,000 ChEMBL *E. coli* MIC bioassay records into **1,683 unique PAINS-free compounds**, partitioned via **Bemis-Murcko Scaffold Split** (`80/10/10`, **0% scaffold overlap**).
   - On the independent test set ($N = 169$), **Balanced Random Forest** (`ROC-AUC = 0.8791`, 95% CI `0.8100–0.9391`) and a **5-Model D-MPNN Ensemble** (`ROC-AUC = 0.8638`, 95% CI `0.7858–0.9260`) achieved statistically equivalent discrimination (**paired DeLong test:** $z = 1.052$, $p = 0.2926$), while RF provided significantly higher specificity (`0.8409` vs. `0.7045`, **1,000× paired bootstrap** $p = 0.002$), quantitatively justifying **Consensus Scoring**.
   - External held-out validation ($N = 241$, 0% training overlap) confirmed theoretical maximum Top-1% enrichment (`EF1% = 1.35×`, `PR-AUC = 0.8618`).

2. **Discovery & Resolution of the Phosphate-Enrichment Artifact (Stage 3):**
   - Virtual screening of **5,000 ChEMBL natural products** (`3,413` drug-like PAINS-free) under a strict structural novelty filter (`Max Tanimoto < 0.40` against 24 reference antibiotics + 1,342 active *E. coli* compounds) revealed that 11/12 raw AI top hits were endogenous phosphate/phosphonate metabolites (cAMP, FMN, CMP) unsuitable for Gram-negative LPS permeation.
   - Applying **Medicinal Chemistry Triage** (phosphorus exclusion, `QED ≥ 0.40`, Brenk/NIH = 0) yielded **Top 5 non-phosphate natural product leads**, all outperforming clinical reference **Novobiocin** ($\Delta G = -7.23\text{ kcal/mol}$) on *E. coli* GyrB (`4DUH`).

3. **Sub-Ångström Redocking Validation & Dual-Target GyrB/ParE Screening (Stages 4–5):**
   - **Hydrated Redocking on GyrB (`4DUH`):** Retaining the single conserved bridging structural water **`HOH A 614`** ($2.73\text{ Å}$ to `ASP73`; $2.81\text{ Å}$ to native `RLI`) reduced Mode 1 Heavy-Atom RMSD by **95.5%** (from `7.902 Å` dry to **`0.355 Å`** hydrated, $\Delta G = -9.989\text{ kcal/mol}$).
   - **Redocking on Topoisomerase IV ParE (`1S14`):** Native Novobiocin redocked cleanly at **`0.628 Å`** (Mode 1, $\Delta G = -7.795\text{ kcal/mol}$).
   - **Bioisosteric Lead Optimization (`#4 CHEMBL303958` → `Analog 4b (-CF3)`):** Replacing the mutagenic nitroso group (`-N=O`) on `#4 CHEMBL303958` (*6-(cyclohexylmethoxy)-5-nitrosopyrimidine-2,4-diamine*) with `-CF3` produced **`Analog 4b`** (*6-(cyclohexylmethoxy)-5-(trifluoromethyl)pyrimidine-2,4-diamine*, $\text{C}_{12}\text{H}_{17}\text{F}_3\text{N}_4\text{O}$), which **halved AMES mutagenicity** (`0.560 → 0.280`), raised `QED` to **`0.893`**, and ranked **#1 in Dual-Target inhibition** (`GyrB: -8.85 kcal/mol, LE = 0.442`; `ParE: -7.07 kcal/mol, LE = 0.353`), surpassing Novobiocin on both targets.

4. **All-Atom GPU Molecular Dynamics Decisively Confirms `Analog 4b (-CF3)` (Stage 6):**
   - While static docking scored `#1 CHEMBL274226` (`-8.80 kcal/mol`) and `Analog 4b (-CF3)` (`-8.85 kcal/mol`) nearly identically, PBC-unwrapped **OpenMM 8 GPU MD** (`AMBER ff14SB + OpenFF 2.1.0 Sage + TIP3P, 0.15 M NaCl, 300 K, 1 bar`) clearly separated dynamic binding stability:
   - **`Analog 4b (-CF3)`** maintained the tightest ATP-pocket lock (**Ligand Heavy-Atom RMSD = `1.331 ± 0.219 Å`**, **2.64×** more stable than Novobiocin at `3.513 Å` and **3.56×** more stable than `#1 CHEMBL274226` at `4.732 Å`), lowest protein fluctuation (**Cα RMSD = `1.188 ± 0.076 Å`**), strongest electrostatic stabilization (**$E_{\text{elec}} = -82.22\text{ kcal/mol}$**), and **99.4% mean contact occupancy** across five core ATP-pocket residues (`ASP73: 100%`, `GLY77: 100%`, `ASN46: 99.9%`, `THR165: 99.7%`, `GLU50: 97.4%`).

---

## 📊 Summary of Key Results

### 1. Lead Optimization & Dual-Target Docking (*E. coli* GyrB `4DUH` & ParE `1S14`)

| Candidate / Reference | Group | `GyrB ΔG` (kcal/mol) | `ParE ΔG` (kcal/mol) | Dual Mean `ΔG` | `GyrB LE` | `ParE LE` | `QED` | `P(AMES)` | `P(hERG)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Analog 4b (-CF3)`** | **Optimized Lead** | **-8.85** | **-7.07** | **-7.96** | **0.442** | **0.353** | **0.893** | **0.280** | **0.465** |
| `#1 CHEMBL274226` | Natural Product | -8.80 | -6.65 | -7.73 | 0.383 | 0.289 | 0.790 | 0.256 | 0.626 |
| `#5 CHEMBL19984` | Natural Product | -8.02 | -6.91 | -7.47 | 0.308 | 0.266 | 0.520 | 0.508 | 0.380 |
| `#2 CHEMBL416178` | Natural Product | -8.57 | -6.31 | -7.44 | 0.317 | 0.234 | 0.390 | 0.476 | 0.344 |
| `#3 CHEMBL280360` | Natural Product | -8.18 | -6.53 | -7.35 | 0.315 | 0.251 | 0.510 | 0.468 | 0.439 |
| `#4 CHEMBL303958` (Parent) | Natural Product | -7.78 | -6.43 | -7.11 | 0.432 | 0.357 | 0.790 | 0.560 | 0.477 |
| *Novobiocin (Clinical Control)* | *Reference* | *-7.23* | *-6.71* | *-6.97* | *0.157* | *0.146* | *—* | *—* | *—* |

* **Top Candidate (`Analog 4b`) IUPAC Name:** *6-(cyclohexylmethoxy)-5-(trifluoromethyl)pyrimidine-2,4-diamine*
* **Molecular Formula:** $\text{C}_{12}\text{H}_{17}\text{F}_3\text{N}_4\text{O}$
* **Canonical SMILES:** `Nc1nc(N)c(C(F)(F)F)c(OCC2CCCCC2)n1`

![Dual-Target Docking GyrB 4DUH vs ParE 1S14](results/figures/06_dual_target_gyrb_pare.png)

### 2. All-Atom OpenMM GPU Molecular Dynamics on *E. coli* GyrB (`PDB: 4DUH`, PBC-Unwrapped)

| Complex on GyrB (`4DUH`) | Protein Cα RMSD (Å) | Ligand Heavy-Atom RMSD (Å) | Protein $R_g$ (Å) | $E_{\text{elec}}$ (kcal/mol) | Core-5 ATP Occupancy (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Analog 4b (-CF3)` (Optimized)** | **1.188 ± 0.076** | **1.331 ± 0.219** | **16.104** | **-82.22** | **99.4%** |
| Novobiocin (Clinical Control) | 1.459 ± 0.086 | 3.513 ± 0.464 | 16.207 | -64.39 | 96.6% |
| `#1 CHEMBL274226` (Natural Lead) | 1.739 ± 0.086 | 4.732 ± 0.333 | 16.130 | -32.55 | 73.4% |

*(Core-5 ATP-pocket residues: `ASN46`, `GLU50`, `ASP73`, `GLY77`, `THR165`; occupancy measured at heavy-atom distance $\le 4.0\text{ Å}$ across 1,000 production frames.)*

![OpenMM GPU Molecular Dynamics Analysis](results/figures/06_openmm_md_analysis_all3.png)

---

## 🚀 Reproducible Google Colab Pipeline (Notebooks 01–06b)

| Stage | Notebook | Core Methodology | Launch |
| :---: | :--- | :--- | :---: |
| **01** | `01_data_curation_eda.ipynb` | ChEMBL *E. coli* MIC curation (RDKit, PAINS removal) & Bemis-Murcko Scaffold Split | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/le472944-hash/antibiotic-dl-screening/blob/main/notebooks/01_data_curation_eda.ipynb) |
| **02** | `02_dmpnn_training_benchmark.ipynb` | Balanced Random Forest (ECFP4+RDKit) vs. 5-Model D-MPNN Ensemble (PyTorch GPU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/le472944-hash/antibiotic-dl-screening/blob/main/notebooks/02_dmpnn_training_benchmark.ipynb) |
| **03** | `03_virtual_screening_novelty.ipynb` | Consensus screening (5,000 ChEMBL natural products), Tanimoto `< 0.40` & Phosphate Triage | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/le472944-hash/antibiotic-dl-screening/blob/main/notebooks/03_virtual_screening_novelty.ipynb) |
| **04** | `04_admet_and_docking_gyrb.ipynb` | ADMET profiling (ClinTox, Tox21 SR-MMP, eNTRy) & AutoDock Vina 3D on GyrB (`4DUH`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/le472944-hash/antibiotic-dl-screening/blob/main/notebooks/04_admet_and_docking_gyrb.ipynb) |
| **05** | `05_journal_validation_rigor.ipynb` | DeLong & 1,000× Bootstrap CI, TDC AMES/hERG, ESOL LogS, Lead Optimization & External Validation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/le472944-hash/antibiotic-dl-screening/blob/main/notebooks/05_journal_validation_rigor.ipynb) |
| **06** | `06_dual_target_and_openmm_md_v2.ipynb` | Hydrated Redocking (`4DUH` + `HOH A 614`), Dual-Target Docking (`ParE 1S14`) & OpenMM MD | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/le472944-hash/antibiotic-dl-screening/blob/main/notebooks/06_dual_target_and_openmm_md_v2.ipynb) |
| **06b** | `06b_md_chembl274226_and_pbc_fix.ipynb` | Supplemental MD for `#1 CHEMBL274226`, PBC minimum-image unwrapping & PDB residue remapping | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/le472944-hash/antibiotic-dl-screening/blob/main/notebooks/06b_md_chembl274226_and_pbc_fix.ipynb) |

---

## 📁 Repository Structure

```text
antibiotic-dl-screening/
├── notebooks/
│   ├── 01_data_curation_eda.ipynb
│   ├── 02_dmpnn_training_benchmark.ipynb
│   ├── 03_virtual_screening_novelty.ipynb
│   ├── 04_admet_and_docking_gyrb.ipynb
│   ├── 05_journal_validation_rigor.ipynb
│   ├── 06_dual_target_and_openmm_md_v2.ipynb
│   └── 06b_md_chembl274226_and_pbc_fix.ipynb
├── manuscript/
│   ├── Bai_bao_Khoa_hoc_CTU_DL_Khang_khuan_Ecoli-v3_final.docx
│   ├── Bai_bao_Khoa_hoc_CTU_DL_Khang_khuan_Ecoli-v3_final.pdf
│   └── Tong_hop_So_lieu_DL_Khang_khuan_Ecoli-v3.xlsx
├── results/
│   ├── figures/                  # 10 publication-ready 300 DPI PNG figures
│   ├── 02_model_benchmark_test.csv
│   ├── 04_top5_leads_docking_4duh.csv
│   ├── 04_binding_contacts_chembl274226_4duh.csv
│   ├── 05_journal_statistical_tests.csv
│   ├── 05_redocking_rmsd_4duh.csv
│   ├── 05_top5_full_supplementary_table.csv
│   ├── 05_lead_optimization_chembl303958.csv
│   ├── 05_external_validation_summary.csv
│   ├── 06_hydrated_redocking_4duh.csv
│   ├── 06_redocking_rmsd_1s14_pare.csv
│   ├── 06_dual_target_gyrb_pare.csv
│   ├── 06_md_summary_metrics_all3.csv
│   └── 06_md_contact_occupancy_all3.csv
├── LICENSE
└── README.md
```

---

## 🔬 Proposed Experimental Validation Roadmap (CLSI Standards)

1. **Chemical Synthesis & Whole-Cell MIC:** Synthesize **`Analog 4b (-CF3)`** (low synthetic complexity, `SA_Score`-friendly pyrimidine scaffold) and determine broth microdilution MIC (CLSI M100) against *E. coli* ATCC 25922 and multidrug-resistant clinical/foodborne *E. coli* isolates, benchmarked against Novobiocin and Ciprofloxacin.
2. **Outer Membrane & Efflux Profiling:** Co-treat with outer-membrane permeabilizer **PMBN** and efflux pump inhibitor **PAβN** to decouple intrinsic potency from Gram-negative accumulation barriers.
3. **Dual-Target Biochemical Confirmation & Cytotoxicity:** Validate dual-enzyme inhibition via **DNA Gyrase Supercoiling Assay** and **Topoisomerase IV Decatenation Assay**, alongside mammalian **MTT cytotoxicity** (target selectivity index $\text{SI} = \text{IC}_{50}/\text{MIC} > 10$).

---

## 📖 Citation

If you use this pipeline, datasets, or findings in your research, please cite:

```bibtex
@unpublished{le2026ecoli_dmpnn_md,
  author  = {Le, Quang Tri},
  title   = {In Silico Discovery, Bioisosteric Optimization, Dual-Target GyrB/ParE Screening, and All-Atom OpenMM Molecular Dynamics of Novel Antibacterial Candidates Against Escherichia coli},
  year    = {2026},
  note    = {Department of Biotechnology, An Giang University - VNU-HCM},
  url     = {https://github.com/le472944-hash/antibiotic-dl-screening}
}
```
