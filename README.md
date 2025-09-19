# Comparison of SHAP and LIME for ML-Based Fault Detection in Building Automation Systems

![Python](https://img.shields.io/badge/python-v3.13+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

📄 **[Read the full thesis](thesis.pdf)**

This repository contains the implementation for comparing SHAP and LIME explanation methods in building automation fault detection. Four machine learning models are evaluated on LBNL boiler plant simulation data with sensor bias faults.

## 🔬 Methodology

### Models & Methods
- **Models**: Logistic Regression, Decision Tree, Random Forest, Multi-Layer Perceptron
- **SHAP**: TreeExplainer, LinearExplainer, KernelExplainer (model-specific)
- **LIME**: Adaptive kernel width optimization with 5,000 perturbed samples
- **Sample Selection**: Medoid, borderline, and misclassified instances

## 📊 Key Findings

- **Tree-based models** achieved highest performance (F1 > 0.8) with informative explanations
- **SHAP** more consistent but computationally expensive; **LIME** efficient (~1s) but less reliable
- **SHAP** sensitive to feature correlations; **LIME** focused on direct measurements
- Explanation quality strongly depends on underlying model performance

### 🏭 Dataset
- **LBNL boiler plant simulation data** with 22 sensor features
- **Sensor bias faults**: Boiler supply-temperature (±2°C) and pressure (±10%)
- **60-minute temporal resolution** for computational efficiency

## 📓 Analysis Notebooks

Explore the detailed analysis through these Jupyter notebooks:

- **[Boiler Correlation Analysis](notebooks/boiler_correlation_analysis.ipynb)** - Feature correlation analysis
- **[Model Performance](notebooks/model_performance.ipynb)** - ML model performance comparison
- **[SHAP vs LIME Comparison](notebooks/shap_lime_comparison.ipynb)** - Side-by-side explanation method comparison
- **[XAI Timing Comparison](notebooks/xai_timing_comparison.ipynb)** - Computational performance analysis of explanation methods

## ⚡ Usage

```bash
# Install dependencies
git clone https://github.com/hanneslipusch/shap-lime-fault-detection.git
cd shap-lime-fault-detection
uv sync

# Run experiments
./scripts/test_example.sh    # Test with example data
./scripts/run.sh            # Full pipeline
```

---

*Bachelor's thesis at TU Graz*
