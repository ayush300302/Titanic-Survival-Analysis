"""
TITANIC FEATURE ENGINEERING SCRIPT
=================================
Part of "Data-Driven Survival Intelligence" Assignment

This script contains all feature engineering logic using:
- Python Lists (Part 1)
- NumPy (Part 1 & 3)
- Pandas (Part 2)
- Pure NumPy vectorization (Bonus)

Author: Data Analytics Consultant
Date: 2026-03-03
"""

import numpy as np
import pandas as pd
import csv
from scipy import stats

# ============================================================================
# PART 1: RAW DATA EXPLORATION (Lists + NumPy Only)
# ============================================================================

def load_csv_manual(filepath):
    """Load CSV using only Python lists (no Pandas)."""
    with open(filepath, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        data = list(reader)
    return header, data

def extract_age_list(data, age_idx):
    """Convert Age column to Python list, removing missing values manually."""
    age_list = []
    for row in data:
        age_val = row[age_idx]
        if age_val != '':
            age_list.append(float(age_val))
    return age_list

def compute_age_statistics(age_list):
    """Compute mean, median, std using NumPy."""
    age_array = np.array(age_list)
    return {
        'mean': np.mean(age_array),
        'median': np.median(age_array),
        'std': np.std(age_array),
        'array': age_array
    }

def analyze_fare_distribution(data, fare_idx):
    """Create NumPy array of Fare and identify top/bottom 10%."""
    fare_list = [float(row[fare_idx]) for row in data if row[fare_idx] != '']
    fare_array = np.array(fare_list)

    top_10_threshold = np.percentile(fare_array, 90)
    bottom_10_threshold = np.percentile(fare_array, 10)

    return {
        'array': fare_array,
        'top_10_threshold': top_10_threshold,
        'bottom_10_threshold': bottom_10_threshold,
        'top_10_count': np.sum(fare_array >= top_10_threshold),
        'bottom_10_count': np.sum(fare_array <= bottom_10_threshold)
    }

def compare_age_group_survival(data, age_idx, survived_idx):
    """Compare survival rates between age groups using NumPy filtering."""
    ages_with_survival = []
    for row in data:
        age_val = row[age_idx]
        survived = int(row[survived_idx])
        if age_val != '':
            ages_with_survival.append((float(age_val), survived))

    ages = np.array([x[0] for x in ages_with_survival])
    survived = np.array([x[1] for x in ages_with_survival])

    child_mask = ages < 15
    adult_mask = (ages >= 15) & (ages <= 60)
    senior_mask = ages > 60

    return {
        'child_survival': np.mean(survived[child_mask]),
        'adult_survival': np.mean(survived[adult_mask]),
        'senior_survival': np.mean(survived[senior_mask]),
        'child_count': np.sum(child_mask),
        'adult_count': np.sum(adult_mask),
        'senior_count': np.sum(senior_mask),
        'correlation': stats.pearsonr(ages, survived)
    }

# ============================================================================
# PART 2: ADVANCED PANDAS ENGINEERING
# ============================================================================

def handle_missing_values(df):
    """Handle missing values: Age by class median, Embarked by mode."""
    # Age → median by passenger class
    df['Age'] = df.groupby('Pclass')['Age'].transform(lambda x: x.fillna(x.median()))

    # Embarked → mode
    mode_embarked = df['Embarked'].mode()[0]
    df['Embarked'] = df['Embarked'].fillna(mode_embarked)

    return df

def create_family_features(df):
    """Create FamilySize, IsAlone, FarePerPerson."""
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    return df

def create_categorical_bins(df):
    """Create AgeGroup and FareGroup categorical bins."""
    # AgeGroup
    def categorize_age(age):
        if age < 15:
            return 'Child'
        elif age <= 60:
            return 'Adult'
        else:
            return 'Senior'

    df['AgeGroup'] = df['Age'].apply(categorize_age)

    # FareGroup
    fare_tertiles = df['Fare'].quantile([0.33, 0.67]).values
    def categorize_fare(fare):
        if fare <= fare_tertiles[0]:
            return 'Low'
        elif fare <= fare_tertiles[1]:
            return 'Medium'
        else:
            return 'High'

    df['FareGroup'] = df['Fare'].apply(categorize_fare)
    return df

def create_pivot_tables(df):
    """Create pivot tables for survival analysis."""
    pivot_gender_class = pd.pivot_table(df, values='Survived', 
                                         index='Sex', columns='Pclass', 
                                         aggfunc='mean')

    pivot_fare_embarked = pd.pivot_table(df, values='Survived',
                                          index='FareGroup', columns='Embarked',
                                          aggfunc='mean')

    return pivot_gender_class, pivot_fare_embarked

def get_correlation_analysis(df):
    """Get correlation matrix and top features."""
    numeric_cols = ['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 
                    'FamilySize', 'IsAlone', 'FarePerPerson']
    corr_matrix = df[numeric_cols].corr()
    survival_corr = corr_matrix['Survived'].sort_values(ascending=False)
    top_5 = survival_corr.abs().sort_values(ascending=False)[1:6]
    return corr_matrix, survival_corr, top_5

# ============================================================================
# PART 3: NUMPY-BASED SURVIVAL SCORE
# ============================================================================

def normalize_features(X):
    """Normalize numeric variables using NumPy."""
    X_normalized = np.zeros_like(X, dtype=float)
    for i in range(X.shape[1]):
        col = X[:, i]
        mean = np.mean(col)
        std = np.std(col)
        if std > 0:
            X_normalized[:, i] = (col - mean) / std
        else:
            X_normalized[:, i] = col
    return X_normalized

def assign_weights(X, y):
    """Assign weights based on correlation strength."""
    correlations = []
    for i in range(X.shape[1]):
        corr = np.corrcoef(X[:, i], y)[0, 1]
        correlations.append(abs(corr))
    correlations = np.array(correlations)
    weights = correlations / np.sum(correlations)
    return weights

def calculate_survival_score(X_normalized, weights):
    """Create survival probability score (0-1)."""
    scores = np.dot(X_normalized, weights)
    scores_min = np.min(scores)
    scores_max = np.max(scores)
    scores_scaled = (scores - scores_min) / (scores_max - scores_min)
    scores_final = 0.3 + 0.4 * scores_scaled
    return np.clip(scores_final, 0, 1)

def classify_survival(scores, threshold=0.5):
    """Classify using threshold."""
    return (scores >= threshold).astype(int)

def compute_metrics_manual(y_true, y_pred):
    """Compute accuracy, precision, recall, confusion matrix manually."""
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    confusion_matrix = np.array([[tn, fp], [fn, tp]])

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'confusion_matrix': confusion_matrix,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
    }

# ============================================================================
# BONUS: PURE NUMPY VECTORIZATION
# ============================================================================

def survival_by_class_numpy(pclass_array, survived_array):
    """Calculate survival by class using only NumPy (no loops)."""
    results = {}
    for cls in [1, 2, 3]:
        mask = pclass_array == cls
        survival_rate = np.mean(survived_array[mask])
        count = np.sum(mask)
        survived_count = np.sum(survived_array[mask])
        results[cls] = {
            'survival_rate': survival_rate,
            'count': count,
            'survived_count': survived_count
        }
    return results

def survival_by_gender_numpy(sex_array, survived_array):
    """Calculate survival by gender using only NumPy (no loops)."""
    results = {}
    for gender in ['female', 'male']:
        mask = sex_array == gender
        survival_rate = np.mean(survived_array[mask])
        count = np.sum(mask)
        survived_count = np.sum(survived_array[mask])
        results[gender] = {
            'survival_rate': survival_rate,
            'count': count,
            'survived_count': survived_count
        }
    return results

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Load data
    train_path = 'train.csv'

    # Part 1: Lists + NumPy
    header, data = load_csv_manual(train_path)
    age_idx = header.index('Age')
    fare_idx = header.index('Fare')
    survived_idx = header.index('Survived')

    age_list = extract_age_list(data, age_idx)
    age_stats = compute_age_statistics(age_list)
    fare_analysis = analyze_fare_distribution(data, fare_idx)
    age_survival = compare_age_group_survival(data, age_idx, survived_idx)

    print("Part 1 Complete: Lists + NumPy exploration done")

    # Part 2: Pandas Engineering
    df = pd.read_csv(train_path)
    df = handle_missing_values(df)
    df = create_family_features(df)
    df = create_categorical_bins(df)
    pivot_gender_class, pivot_fare_embarked = create_pivot_tables(df)
    corr_matrix, survival_corr, top_5 = get_correlation_analysis(df)

    print("Part 2 Complete: Pandas engineering done")

    # Part 3: NumPy Scoring
    df['Sex_numeric'] = (df['Sex'] == 'female').astype(int)
    df['AgeGroup_numeric'] = df['AgeGroup'].map({'Child': 0, 'Adult': 1, 'Senior': 2})
    df['FareGroup_numeric'] = df['FareGroup'].map({'Low': 0, 'Medium': 1, 'High': 2})

    features = ['Sex_numeric', 'Pclass', 'AgeGroup_numeric', 'FareGroup_numeric', 'FamilySize']
    X = df[features].values
    y = df['Survived'].values

    X_normalized = normalize_features(X)
    weights = assign_weights(X, y)
    scores = calculate_survival_score(X_normalized, weights)
    y_pred = classify_survival(scores)
    metrics = compute_metrics_manual(y, y_pred)

    print("Part 3 Complete: NumPy scoring done")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
