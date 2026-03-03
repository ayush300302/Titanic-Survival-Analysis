"""
TITANIC SURVIVAL SCORING SYSTEM
==============================
Deliverable 4: Manual Scoring Rule using NumPy

NO ML LIBRARIES USED - Pure NumPy Implementation
- Manual normalization
- Correlation-based weight assignment
- Threshold classification
- Manual confusion matrix calculation

Author: Data Analytics Consultant
Date: 2026-03-03
"""

import numpy as np
import pandas as pd

class TitanicSurvivalScorer:
    """
    Manual survival scoring system using NumPy operations only.
    """

    def __init__(self):
        self.weights = None
        self.feature_means = None
        self.feature_stds = None
        self.score_min = None
        self.score_max = None
        self.is_fitted = False

    def fit(self, X, y):
        """
        Fit the scorer by calculating normalization params and weights.

        Parameters:
        -----------
        X : numpy array of shape (n_samples, n_features)
        y : numpy array of shape (n_samples,) - target (0/1)
        """
        # Store normalization parameters
        self.feature_means = np.mean(X, axis=0)
        self.feature_stds = np.std(X, axis=0)
        self.feature_stds[self.feature_stds == 0] = 1  # Avoid division by zero

        # Normalize
        X_normalized = (X - self.feature_means) / self.feature_stds

        # Calculate correlations
        correlations = []
        for i in range(X.shape[1]):
            corr = np.corrcoef(X[:, i], y)[0, 1]
            correlations.append(abs(corr))

        correlations = np.array(correlations)
        self.weights = correlations / np.sum(correlations)

        # Calculate score bounds for scaling
        scores = np.dot(X_normalized, self.weights)
        self.score_min = np.min(scores)
        self.score_max = np.max(scores)

        self.is_fitted = True
        return self

    def predict_proba(self, X):
        """
        Predict survival probability (0-1).

        Parameters:
        -----------
        X : numpy array of shape (n_samples, n_features)

        Returns:
        --------
        probabilities : numpy array of shape (n_samples,)
        """
        if not self.is_fitted:
            raise ValueError("Scorer not fitted. Call fit() first.")

        # Normalize
        X_normalized = (X - self.feature_means) / self.feature_stds

        # Calculate weighted scores
        scores = np.dot(X_normalized, self.weights)

        # Scale to 0-1 range
        scores_scaled = (scores - self.score_min) / (self.score_max - self.score_min)
        probabilities = 0.3 + 0.4 * scores_scaled

        return np.clip(probabilities, 0, 1)

    def predict(self, X, threshold=0.5):
        """
        Classify survival (0 or 1) using threshold.

        Parameters:
        -----------
        X : numpy array of shape (n_samples, n_features)
        threshold : float, default 0.5

        Returns:
        --------
        predictions : numpy array of shape (n_samples,)
        """
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)

    def evaluate(self, X, y_true, threshold=0.5):
        """
        Evaluate performance with manual metric calculation.

        Returns dictionary with all metrics.
        """
        y_pred = self.predict(X, threshold)

        # Manual confusion matrix
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))

        # Metrics
        accuracy = (tp + tn) / len(y_true)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        # Confusion matrix array
        confusion_matrix = np.array([[tn, fp], [fn, tp]])

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': confusion_matrix,
            'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
        }


def predict_survival(passenger_dict):
    """
    Standalone function to predict survival for a single passenger.

    Parameters:
    -----------
    passenger_dict : dict
        Required keys: 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare'
        Optional: 'Embarked', 'Name', 'Ticket', 'Cabin'

    Returns:
    --------
    dict with prediction details
    """
    # Extract features with defaults
    pclass = passenger_dict.get('Pclass', 3)
    sex = passenger_dict.get('Sex', 'male')
    age = passenger_dict.get('Age', 30)
    sibsp = passenger_dict.get('SibSp', 0)
    parch = passenger_dict.get('Parch', 0)
    fare = passenger_dict.get('Fare', 10)

    # Derived features
    family_size = sibsp + parch + 1
    is_alone = 1 if family_size == 1 else 0

    # Age group (0=Child, 1=Adult, 2=Senior)
    if age < 15:
        age_group = 0
    elif age <= 60:
        age_group = 1
    else:
        age_group = 2

    # Fare group (0=Low, 1=Medium, 2=High)
    # Using training data tertiles: 8.05, 26.0
    if fare <= 8.05:
        fare_group = 0
    elif fare <= 26.0:
        fare_group = 1
    else:
        fare_group = 2

    # Feature vector
    sex_num = 1 if sex == 'female' else 0

    # Pre-trained weights from correlation analysis
    weights = np.array([0.543, 0.339, 0.077, 0.257, 0.203])
    weights = weights / np.sum(weights)  # Normalize

    # Features: [Sex, Pclass_inv, Age_inv, Fare_group, IsAlone]
    # Note: Inverting Pclass and Age so higher = better survival
    features = np.array([
        sex_num,           # 1=female (good), 0=male (bad)
        4 - pclass,        # 3=1st class (good), 2=2nd, 1=3rd
        2 - age_group,     # 2=child (good), 1=adult, 0=senior
        fare_group,        # 2=high fare (good), 1=medium, 0=low
        1 - is_alone       # 0=alone (bad), 1=with family (good)
    ])

    # Calculate score
    score = np.dot(features, weights)

    # Convert to probability (sigmoid-like)
    probability = 1 / (1 + np.exp(-2 * (score - 0.5)))

    # Classification
    prediction = 1 if probability >= 0.5 else 0

    # Risk assessment
    risk_factors = []
    if sex == 'male':
        risk_factors.append('Male gender')
    if pclass == 3:
        risk_factors.append('3rd class')
    if age > 60:
        risk_factors.append('Senior age')
    if is_alone == 1:
        risk_factors.append('Traveling alone')
    if fare < 10:
        risk_factors.append('Low fare')

    protective_factors = []
    if sex == 'female':
        protective_factors.append('Female gender')
    if pclass == 1:
        protective_factors.append('1st class')
    if age < 15:
        protective_factors.append('Child')
    if is_alone == 0:
        protective_factors.append('With family')
    if fare > 50:
        protective_factors.append('High fare')

    return {
        'survival_probability': round(float(probability), 4),
        'predicted_survival': int(prediction),
        'predicted_label': 'SURVIVE' if prediction == 1 else 'NOT SURVIVE',
        'confidence': 'HIGH' if abs(probability - 0.5) > 0.3 else 'MEDIUM' if abs(probability - 0.5) > 0.15 else 'LOW',
        'risk_score': round(float(1 - probability), 4),
        'risk_factors': risk_factors if risk_factors else ['None identified'],
        'protective_factors': protective_factors if protective_factors else ['None identified'],
        'feature_breakdown': {
            'sex': sex,
            'pclass': pclass,
            'age_group': ['Child', 'Adult', 'Senior'][age_group],
            'fare_group': ['Low', 'Medium', 'High'][fare_group],
            'family_size': family_size,
            'is_alone': bool(is_alone)
        }
    }


def main():
    """
    Main execution: Train scorer and evaluate on Titanic data.
    """
    # Load data
    df = pd.read_csv('train.csv')

    # Preprocess
    df['Age'] = df.groupby('Pclass')['Age'].transform(lambda x: x.fillna(x.median()))
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

    # Create numeric features
    df['Sex_numeric'] = (df['Sex'] == 'female').astype(int)
    df['AgeGroup'] = df['Age'].apply(lambda x: 0 if x < 15 else 1 if x <= 60 else 2)
    df['FareGroup'] = pd.qcut(df['Fare'], 3, labels=[0, 1, 2]).astype(int)

    # Prepare features
    features = ['Sex_numeric', 'Pclass', 'AgeGroup', 'FareGroup', 'IsAlone']
    X = df[features].values
    y = df['Survived'].values

    # Invert Pclass so higher = better
    X[:, 1] = 4 - X[:, 1]

    # Fit and evaluate
    scorer = TitanicSurvivalScorer()
    scorer.fit(X, y)

    print("="*60)
    print("TITANIC SURVIVAL SCORER - PERFORMANCE REPORT")
    print("="*60)

    # Evaluation
    metrics = scorer.evaluate(X, y)

    print(f"
Confusion Matrix:")
    print(f"                 Predicted")
    print(f"                 0      1")
    print(f"Actual    0    {metrics['tn']:4d}   {metrics['fp']:4d}")
    print(f"          1    {metrics['fn']:4d}   {metrics['tp']:4d}")

    print(f"
Performance Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1_score']:.4f}")

    # Compare to baseline
    baseline = max(np.mean(y), 1 - np.mean(y))
    print(f"
Baseline (random): {baseline:.4f} ({baseline*100:.2f}%)")
    print(f"Improvement: {(metrics['accuracy'] - baseline)*100:.2f} percentage points")

    # Test individual predictions
    print(f"
" + "="*60)
    print("SAMPLE PREDICTIONS")
    print("="*60)

    test_cases = [
        {'Pclass': 1, 'Sex': 'female', 'Age': 25, 'SibSp': 0, 'Parch': 0, 'Fare': 100},
        {'Pclass': 3, 'Sex': 'male', 'Age': 30, 'SibSp': 0, 'Parch': 0, 'Fare': 7},
        {'Pclass': 2, 'Sex': 'female', 'Age': 8, 'SibSp': 1, 'Parch': 1, 'Fare': 30},
        {'Pclass': 1, 'Sex': 'male', 'Age': 50, 'SibSp': 0, 'Parch': 0, 'Fare': 50},
    ]

    for i, passenger in enumerate(test_cases, 1):
        result = predict_survival(passenger)
        print(f"
Passenger {i}: {passenger['Sex']}, {passenger['Age']}y, Class {passenger['Pclass']}")
        print(f"  Probability: {result['survival_probability']}")
        print(f"  Prediction:  {result['predicted_label']} ({result['confidence']} confidence)")
        print(f"  Risk factors: {', '.join(result['risk_factors'])}")

    print(f"
" + "="*60)
    print("DELIVERABLE 4 COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
