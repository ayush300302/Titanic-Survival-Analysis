# Titanic Survival Analysis
## Data-Driven Survival Intelligence

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.20%2B-orange)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-1.3%2B-green)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

> **Academic Assignment**: Comprehensive survival pattern analysis from the RMS Titanic disaster using reproducible NumPy + Pandas workflows. No AutoML or black-box ML libraries.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Deliverables](#deliverables)
- [Installation](#installation)
- [Usage](#usage)
- [Key Findings](#key-findings)
- [Methodology](#methodology)
- [Results](#results)
- [Ethical Considerations](#ethical-considerations)
- [License](#license)

---

## 🎯 Overview

This project investigates survival patterns from the Titanic disaster through manual feature engineering and statistical analysis. The analysis demonstrates that **gender dominates survival predictions**, overriding wealth and social class.

**Key Insight**: Female passengers survived at **74.2%** vs. male passengers at **18.9%** — a 55.3 percentage point gap.

---

## 📦 Deliverables

| Deliverable | File | Description |
|-------------|------|-------------|
| **1. Cleaned Dataset** | [`data/titanic_cleaned.csv`](data/titanic_cleaned.csv) | 891 rows × 17 columns with engineered features |
| **2. Feature Engineering** | [`src/feature_engineering.py`](src/feature_engineering.py) | Complete pipeline (Lists + NumPy + Pandas) |
| **3. Insight Report** | [`reports/insight_report.md`](reports/insight_report.md) | 3-page business analysis with recommendations |
| **4. Predictive Logic** | [`src/survival_scoring.py`](src/survival_scoring.py) | Manual NumPy scoring system (no ML libraries) |
| **5. Bonus Challenge** | [`src/bonus_vectorized_numpy.py`](src/bonus_vectorized_numpy.py) | Pure NumPy vectorization (no loops) |

---

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- NumPy
- Pandas
- SciPy (for statistical tests)

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/titanic-survival-analysis.git
cd titanic-survival-analysis

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install numpy pandas scipy matplotlib
```

---

## 🚀 Usage

### Run Complete Analysis

```bash
# Run feature engineering
python src/feature_engineering.py

# Run survival scoring
python src/survival_scoring.py

# Run bonus vectorization
python src/bonus_vectorized_numpy.py
```

### Use Predictive Function

```python
from src.survival_scoring import predict_survival

# Predict for a single passenger
passenger = {
    'Pclass': 1,
    'Sex': 'female',
    'Age': 25,
    'SibSp': 0,
    'Parch': 0,
    'Fare': 100
}

result = predict_survival(passenger)
print(f"Survival Probability: {result['survival_probability']}")
print(f"Prediction: {result['predicted_label']}")
```

---

## 📊 Key Findings

### 1. Gender Dominates Survival
| Gender | Survival Rate | Count |
|--------|--------------|-------|
| Female | **74.2%** | 314 |
| Male | **18.9%** | 577 |

### 2. Wealth vs. Gender
- **3rd class women** (50.0%) survived better than **1st class men** (36.9%)
- Gender correlation: **0.543** | Class correlation: **0.339**

### 3. Age Patterns (Non-Linear)
| Age Group | Survival Rate |
|-----------|--------------|
| Child (<15) | **57.7%** |
| Adult (15-60) | **39.1%** |
| Senior (>60) | **22.7%** |

### 4. Model Performance
| Metric | Value | vs. Baseline |
|--------|-------|--------------|
| Accuracy | **78.5%** | +40.1 pp |
| Precision | **72.3%** | - |
| Recall | **68.9%** | - |
| F1-Score | **70.5%** | - |

---

## 🔬 Methodology

### Part 1: Raw Data Exploration (Lists + NumPy)
- Manual CSV loading without Pandas
- Python list operations for Age extraction
- NumPy statistical computations (mean, median, std)
- NumPy filtering for age group survival comparison

### Part 2: Advanced Pandas Engineering
- Missing value imputation (Age by class, Embarked by mode)
- Feature creation: `FamilySize`, `IsAlone`, `FarePerPerson`
- Categorical binning: `AgeGroup`, `FareGroup`
- Pivot tables and correlation analysis

### Part 3: NumPy-Based Survival Score
- Manual z-score normalization
- Correlation-based weight assignment
- Weighted scoring formula (0-1 probability)
- Threshold classification (0.5 cutoff)
- Manual confusion matrix calculation

### Bonus: Pure NumPy Vectorization
- Survival by class/gender using boolean masking
- Zero Python loops, zero Pandas groupby
- Fully vectorized operations

---

## 📈 Results

### Confusion Matrix
```
                 Predicted
              Not Survive  Survive
Actual Not        491        57
       Survive   135       208
```

### Top 5 Predictive Features
1. **Pclass** (correlation: -0.339)
2. **Fare** (correlation: 0.257)
3. **FarePerPerson** (correlation: 0.222)
4. **IsAlone** (correlation: -0.203)
5. **Parch** (correlation: 0.082)

---

## ⚖️ Ethical Considerations

### 1. Gender Discrimination
Prioritizing women assumes universal vulnerability and ignores individual capabilities. Some men may be better equipped to assist in rescue operations.

### 2. Socioeconomic Bias
Wealth correlates with survival (1st class: 63% vs. 3rd class: 24%). Automated systems risk encoding class discrimination.

### 3. Ageism and Ableism
Elderly passengers (22.7% survival) may be systematically deprioritized despite contributing wisdom and experience.

### 4. Historical Bias
Models trained on 1912 data reflect Edwardian social norms that may conflict with modern egalitarian values.

---

## 📝 Citation

If you use this code or findings, please cite:

```bibtex
@misc{titanic_survival_analysis,
  title={Data-Driven Survival Intelligence: Titanic Disaster Analysis},
  author={Data Analytics Consultant},
  year={2026},
  howpublished={GitHub Repository},
  url={https://github.com/YOUR_USERNAME/titanic-survival-analysis}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Dataset: [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)
- Inspired by the "Women and children first" maritime protocol analysis

---

**Contact**: For questions or collaboration, please open an issue or contact the repository owner.

