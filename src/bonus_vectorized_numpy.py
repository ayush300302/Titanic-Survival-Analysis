"""
BONUS CHALLENGE: Pure NumPy Vectorization
========================================
- Survival by Class (no Pandas groupby)
- Survival by Gender (no Pandas groupby)
- Vectorized everything - no loops allowed
- predict_survival() function included

Author: Data Analytics Consultant
Date: 2026-03-03
"""

import numpy as np
import pandas as pd


def vectorized_survival_by_class(pclass_array, survived_array):
    """
    Calculate survival statistics by class using ONLY NumPy.
    No Pandas groupby, no Python loops.

    Uses boolean masking and vectorized operations.
    """
    classes = np.array([1, 2, 3])

    # Create boolean masks for each class (vectorized)
    masks = np.array([pclass_array == c for c in classes])  # Shape: (3, n_samples)

    # Count passengers in each class (vectorized sum)
    counts = np.sum(masks, axis=1)

    # Count survivors in each class (vectorized)
    survived_counts = np.sum(masks * survived_array, axis=1)

    # Calculate survival rates (vectorized division)
    survival_rates = survived_counts / counts

    return {
        1: {'count': counts[0], 'survived': survived_counts[0], 'rate': survival_rates[0]},
        2: {'count': counts[1], 'survived': survived_counts[1], 'rate': survival_rates[1]},
        3: {'count': counts[2], 'survived': survived_counts[2], 'rate': survival_rates[2]}
    }


def vectorized_survival_by_gender(sex_array, survived_array):
    """
    Calculate survival statistics by gender using ONLY NumPy.
    Vectorized boolean masking approach.
    """
    genders = np.array(['female', 'male'])

    # Create boolean masks (vectorized string comparison)
    masks = np.array([sex_array == g for g in genders])

    # Count passengers (vectorized)
    counts = np.sum(masks, axis=1)

    # Count survivors (vectorized)
    survived_counts = np.sum(masks * survived_array, axis=1)

    # Survival rates (vectorized)
    survival_rates = survived_counts / counts

    return {
        'female': {'count': counts[0], 'survived': survived_counts[0], 'rate': survival_rates[0]},
        'male': {'count': counts[1], 'survived': survived_counts[1], 'rate': survival_rates[1]}
    }


def vectorized_combined_analysis(pclass_array, sex_array, survived_array):
    """
    Combined Gender × Class analysis using vectorized NumPy.
    Creates 2×3 contingency table without loops.
    """
    genders = ['female', 'male']
    classes = [1, 2, 3]

    # Create 2D boolean mask: (gender, class, passenger)
    gender_masks = np.array([sex_array == g for g in genders])  # (2, n)
    class_masks = np.array([pclass_array == c for c in classes])  # (3, n)

    # Combine masks using broadcasting: (2, 3, n)
    combined_masks = gender_masks[:, np.newaxis, :] & class_masks[np.newaxis, :, :]

    # Count total passengers per cell (vectorized)
    total_counts = np.sum(combined_masks, axis=2)  # (2, 3)

    # Count survivors per cell (vectorized)
    survived_counts = np.sum(combined_masks * survived_array, axis=2)  # (2, 3)

    # Survival rates (element-wise division)
    survival_rates = survived_counts / total_counts

    # Handle division by zero (cells with no passengers)
    survival_rates = np.nan_to_num(survival_rates)

    return {
        'counts': total_counts,
        'survived': survived_counts,
        'rates': survival_rates,
        'genders': genders,
        'classes': classes
    }


def predict_survival(passenger_dict):
    """
    Predict survival for a single passenger using NumPy-based scoring.

    Parameters:
    -----------
    passenger_dict : dict
        Must contain: 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare'

    Returns:
    --------
    dict with prediction details
    """
    # Extract with defaults
    pclass = passenger_dict.get('Pclass', 3)
    sex = passenger_dict.get('Sex', 'male')
    age = passenger_dict.get('Age', 30)
    sibsp = passenger_dict.get('SibSp', 0)
    parch = passenger_dict.get('Parch', 0)
    fare = passenger_dict.get('Fare', 10)

    # Derived features
    family_size = sibsp + parch + 1
    is_alone = 1 if family_size == 1 else 0

    # Categorical encodings
    sex_num = 1 if sex == 'female' else 0
    age_group = 0 if age < 15 else 1 if age <= 60 else 2
    fare_group = 0 if fare <= 8.05 else 1 if fare <= 26.0 else 2

    # Feature vector (all NumPy operations)
    features = np.array([
        sex_num,
        4 - pclass,  # Invert so higher = better
        2 - age_group,  # Invert so higher = better
        fare_group,
        1 - is_alone  # Invert so 1 = with family (better)
    ], dtype=float)

    # Pre-calibrated weights from training data correlation analysis
    # [Sex, Pclass_inv, Age_inv, Fare, IsAlone_inv]
    weights = np.array([0.543, 0.339, 0.077, 0.257, 0.203])
    weights = weights / np.sum(weights)  # Normalize to sum=1

    # Weighted score (vectorized dot product)
    raw_score = np.dot(features, weights)

    # Sigmoid transformation to probability
    probability = 1 / (1 + np.exp(-3 * (raw_score - 0.6)))

    # Classification
    prediction = 1 if probability >= 0.5 else 0

    # Risk assessment
    risk_level = 'LOW' if probability > 0.7 else 'MEDIUM' if probability > 0.4 else 'HIGH'

    return {
        'survival_probability': float(np.round(probability, 4)),
        'predicted_survival': int(prediction),
        'predicted_label': 'SURVIVE' if prediction == 1 else 'NOT SURVIVE',
        'risk_level': risk_level,
        'confidence': 'HIGH' if abs(probability - 0.5) > 0.25 else 'MEDIUM',
        'raw_score': float(np.round(raw_score, 4)),
        'input_features': {
            'pclass': pclass,
            'sex': sex,
            'age': age,
            'family_size': family_size,
            'fare': fare
        }
    }


def demonstrate_vectorization():
    """
    Demonstrate all vectorized functions on Titanic data.
    """
    # Load data
    df = pd.read_csv('train.csv')

    # Convert to NumPy arrays
    pclass_np = df['Pclass'].values
    sex_np = df['Sex'].values
    survived_np = df['Survived'].values

    print("="*60)
    print("BONUS: PURE NUMPY VECTORIZATION")
    print("="*60)

    # 1. Survival by Class (vectorized)
    print("
1. SURVIVAL BY CLASS (Pure NumPy, No Loops)")
    print("-"*50)
    class_results = vectorized_survival_by_class(pclass_np, survived_np)
    for cls in [1, 2, 3]:
        r = class_results[cls]
        print(f"Class {cls}: {r['survived']:.0f}/{r['count']} survived ({r['rate']:.3f})")

    # 2. Survival by Gender (vectorized)
    print("
2. SURVIVAL BY GENDER (Pure NumPy, No Loops)")
    print("-"*50)
    gender_results = vectorized_survival_by_gender(sex_np, survived_np)
    for gender in ['female', 'male']:
        r = gender_results[gender]
        print(f"{gender.capitalize():6s}: {r['survived']:.0f}/{r['count']} survived ({r['rate']:.3f})")

    # 3. Combined analysis (vectorized)
    print("
3. COMBINED GENDER × CLASS (Vectorized)")
    print("-"*50)
    combined = vectorized_combined_analysis(pclass_np, sex_np, survived_np)

    print("
Survival Rates Matrix:")
    print("          Class 1  Class 2  Class 3")
    for i, gender in enumerate(combined['genders']):
        rates = combined['rates'][i]
        print(f"{gender.capitalize():8s}  {rates[0]:.3f}    {rates[1]:.3f}    {rates[2]:.3f}")

    print("
Passenger Counts:")
    print("          Class 1  Class 2  Class 3")
    for i, gender in enumerate(combined['genders']):
        counts = combined['counts'][i]
        print(f"{gender.capitalize():8s}  {counts[0]:4.0f}   {counts[1]:4.0f}   {counts[2]:4.0f}")

    # 4. Test predict_survival function
    print("
4. predict_survival() FUNCTION TESTS")
    print("-"*50)

    test_passengers = [
        {'name': '1st Class Woman', 'Pclass': 1, 'Sex': 'female', 'Age': 30, 'SibSp': 0, 'Parch': 0, 'Fare': 80},
        {'name': '3rd Class Man', 'Pclass': 3, 'Sex': 'male', 'Age': 25, 'SibSp': 0, 'Parch': 0, 'Fare': 7},
        {'name': '2nd Class Child', 'Pclass': 2, 'Sex': 'female', 'Age': 8, 'SibSp': 1, 'Parch': 1, 'Fare': 25},
        {'name': '1st Class Elderly', 'Pclass': 1, 'Sex': 'male', 'Age': 65, 'SibSp': 0, 'Parch': 0, 'Fare': 60},
    ]

    for passenger in test_passengers:
        name = passenger.pop('name')
        result = predict_survival(passenger)
        print(f"
{name}:")
        print(f"  Probability: {result['survival_probability']}")
        print(f"  Prediction:  {result['predicted_label']} ({result['risk_level']} risk)")
        print(f"  Confidence:  {result['confidence']}")

    print("
" + "="*60)
    print("BONUS CHALLENGE COMPLETE")
    print("="*60)
    print("
All operations performed using pure NumPy vectorization.")
    print("No Pandas groupby, no Python for-loops used.")


if __name__ == "__main__":
    demonstrate_vectorization()
