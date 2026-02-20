# 📖 Documentation Technique - Application de Prédiction Marketing Bancaire

## TP2 IIA S6 - Modèles ML d'Ensemble

---

## 1. Introduction

Cette application Streamlit a été développée pour le **TP2 d'Intelligence Artificielle Appliquée (IIA) S6**. Elle permet de prédire si un client est susceptible de répondre favorablement à une campagne de marketing téléphonique bancaire.

L'application utilise des **modèles d'apprentissage automatique d'ensemble** (Ensemble Learning) qui combinent plusieurs algorithmes pour obtenir de meilleures performances prédictives.

---

## 2. Structure du Code

### 2.1 Imports et Bibliothèques

```
python
import streamlit as st        # Framework pour l'interface web
import pandas as pd          # Manipulation des données
import numpy as np            # Calculs numériques
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt  # Visualisation
import seaborn as sns           # Visualisation статистик
import warnings
```

**Rôle de chaque bibliothèque :**
- **Streamlit** : Crée l'interface web interactive sans HTML/CSS
- **Pandas** : Charge et manipule les données (tableaux 2D)
- **NumPy** : Opérations mathématiques performantes
- **Scikit-learn** : Modèles ML et métriques d'évaluation
- **Matplotlib/Seaborn** : Graphiques et visualisations

---

## 3. Fonctions Principales

### 3.1 `load_data_from_file(uploaded_file)`

**But :** Charger les données depuis un fichier uploadé par l'utilisateur

```
python
def load_data_from_file(uploaded_file):
    if uploaded_file.name.endswith('.csv'):
        return pd.read_csv(uploaded_file, sep=';')
    elif uploaded_file.name.endswith('.xlsx'):
        return pd.read_excel(uploaded_file)
```

**Ce qu'elle fait :**
1. Vérifie le format du fichier (CSV ou Excel)
2. Lit le fichier avec le séparateur point-virgule `;` (format du dataset bank.csv)
3. Retourne un DataFrame Pandas

---

### 3.2 `preprocess_data(df, target_col='y')`

**But :** Préparer les données pour le modèle ML

```
python
def preprocess_data(df, target_col='y'):
    data = df.copy()
    
    # Encoder la cible (yes=1, no=0)
    data[target_col] = data[target_col].map({'yes': 1, 'no': 0})
    
    # Identifier les colonnes catégorielles et numériques
    categorical_cols = data.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = data.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    return data, categorical_cols, numerical_cols
```

**Étapes :**
1. **Copie des données** : Évite de modifier l'original
2. **Encodage de la cible** : Transforme "yes"/"no" en 1/0
3. **Identification des types** : Distingue variables catégorielles (texte) et numériques

---

### 3.3 `train_ensemble_model(X, y, model_type='voting')`

**But :** Entraîner le modèle d'ensemble

```
python
def train_ensemble_model(X, y, model_type='voting'):
    # 1. Séparation Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 2. Standardisation (mise à l'échelle)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 3. Définition des modèles de base
    rf = RandomForestClassifier(n_estimators=150, max_depth=12, 
                                class_weight='balanced', random_state=42)
    gb = GradientBoostingClassifier(n_estimators=150, max_depth=6, 
                                     learning_rate=0.1, random_state=42)
    lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    
    # 4. Création du modèle d'ensemble
    if model_type == 'voting':
        ensemble = VotingClassifier(
            estimators=[('rf', rf), ('gb', gb), ('lr', lr)],
            voting='soft'  # Vote par probabilités
        )
    
    # 5. Entraînement
    ensemble.fit(X_train_scaled, y_train)
    
    # 6. Prédictions
    y_pred = ensemble.predict(X_test_scaled)
    y_proba = ensemble.predict_proba(X_test_scaled)[:, 1]
    
    # 7. Calcul des métriques
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': auc(...)
    }
    
    return ensemble, scaler, X_test, y_test, y_pred, y_proba, metrics
```

**Explication détaillée :**

#### A. Train/Test Split (Séparation)
- **80%** des données pour l'entraînement
- **20%** pour les tests
- `stratify=y` : Garde le même déséquilibre de classes
- `random_state=42` : Résultats reproductibles

#### B. StandardScaler (Normalisation)
```
python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # Apprend la moyenne et écart-type
X_test_scaled = scaler.transform(X_test)        # Applique la même transformation
```
**Pourquoi ?** Les algorithmes comme Logistic Regression et SVM sont sensibles à l'échelle des données. On centre (moyenne=0) et on réduit (écart-type=1).

#### C. Les 3 Modèles de Base

**1. Random Forest (Forêt Aléatoire)**
```python
RandomForestClassifier(
    n_estimators=150,    # Nombre d'arbres
    max_depth=12,         # Profondeur max de chaque arbre
    class_weight='balanced',  # Gère le déséquilibre des classes
    random_state=42
)
```
- Combine 150 arbres de décision
- Chaque arbre voit un sous-ensemble aléatoire de données
- Prend la décision par vote majoritaire

**2. Gradient Boosting**
```
python
GradientBoostingClassifier(
    n_estimators=150,
    max_depth=6,
    learning_rate=0.1  # Pas d'apprentissage (taux de learning)
)
```
- Construit des arbres séquentiellement
- Chaque arbre corrige les erreurs du précédent
- Plus puissant mais risque de surapprentissage

**3. Logistic Regression**
```
python
LogisticRegression(
    class_weight='balanced',
    max_iter=1000
)
```
- Modèle linéaire simple
- Calcule une probabilité de belongs à une classe
- Sert de référence

#### D. Voting Classifier (Ensemble)

```
python
VotingClassifier(
    estimators=[('rf', rf), ('gb', gb), ('lr', lr)],
    voting='soft'  # Utilise les probabilités, pas les votes durs
)
```

**Comment ça marche :**
1. Chaque modèle fait sa prédiction avec probabilité
2. On fait la moyenne des probabilités
3. On choisit la classe avec la plus haute probabilité

**Avantages :**
- Réduit le risque d'erreur individuelle
- Meilleure généralisation
- Plus stable

---

### 3.4 Fonctions de Visualisation

#### `create_feature_importance_plot(model, feature_names)`

**But :** Afficher quelles features influencent le plus la prédiction

```
python
def create_feature_importance_plot(model, feature_names):
    # Extraire l'importance des features
    importances = model.feature_importances_  # Pour Random Forest
    
    # Créer un DataFrame trié
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=True)
    
    # Créer le graphique horizontal
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(importance_df['feature'], importance_df['importance'])
    
    return fig
```

**Interprétation :**
- Barres plus longues = plus d'influence
- Permet de comprendre les facteurs clés

---

#### `create_confusion_matrix_plot(y_true, y_pred)`

**But :** Visualiser les erreurs du modèle

```
                 Prédit Non    Prédit Oui
Réel Non         TN (Vrai-)   FP (Faux+)
Réel Oui         FN (Faux-)   TP (Vrai+)
```

- **TN (True Negative)** : Correctement prédit "Non"
- **TP (True Positive)** : Correctement prédit "Oui"
- **FP (False Positive)** : Prédit "Oui" à tort
- **FN (False Negative)** : Prédit "Non" à tort

---

#### `create_roc_curve_plot(y_true, y_proba)`

**But :** Mesurer la capacité de discrimination du modèle

```
Taux de Vrais Positifs (Y)
    ^
  1 |     /\
    |    /  \   <-- Bon modèle (AUC proche de 1)
    |   /    \
    |  /------\
  0 |----------> Taux de Faux Positifs
    0         1
```

- **AUC (Area Under Curve)** : Plus c'est proche de 1, mieux c'est
- > 0.9 : Excellent
- 0.8-0.9 : Bon
- 0.7-0.8 : Acceptable
- < 0.7 : À améliorer

---

## 4. Description des Pages

### 4.1 Page Accueil (`🏠`)

**Contenu :**
- Présentation du projet
- Objectifs
- Statistiques rapides (nombre de clients, taux de réponse)
- Aperçu des données (tableau)
- Liste des features disponibles

### 4.2 Page Prédiction (`🔮`)

**Fonctionnement :**
1. L'utilisateur saisit les caractéristiques du client dans le formulaire
2. Le modèle prédit si le client va répondre positivement
3. Affiche la probabilité de réponse
4. Montre les facteurs d'influence

**Features demandées :**
- **Démographiques** : âge, profession, état civil, éducation
- **Financières** : default, balance, housing, loan
- **Contact** : contact, day, month
- **Historique** : duration, campaign, pdays, previous, poutcome

### 4.3 Page Analyse Exploratoire (`📊`)

**Sections :**
1. **Statistiques** : Moyenne, médiane, écart-type des variables numériques
2. **Variable Cible** : Distribution et taux de réponse
3. **Démographie** : Analyse par âge, profession, état civil
4. **Corrélations** : Matrice de corrélation entre toutes les variables

### 4.4 Page Performance (`📈`)

**Métriques affichées :**
- **Accuracy** : Précision globale
- **Precision** : Proportion de vrais positifs parmi les prédictions positives
- **Recall** : Proportion de positifs détectés
- **F1-Score** : Moyenne harmonique de precision et recall
- **ROC-AUC** : Capacité de discrimination

**Visualisations :**
- Matrice de confusion
- Courbe ROC
- Courbe Precision-Recall
- Importance des features
- Comparaison des modèles

### 4.5 Page Guide (`🎓`)

**Contenu pédagogique :**
- Explication de chaque métrique
- Comment interpréter les graphiques
- Glossaire des termes techniques

---

## 5. Thème et Interface

### 5.1 CSS Personnalisé

Le code injecte du CSS pour un thème sombre professionnel :

```
css
.stApp {
    background-color: #0e1117;  /* Fond sombre */
    color: #fafafa;             /* Texte clair */
}
```

### 5.2 Palette de Couleurs

| Élément | Couleur | Code |
|---------|---------|------|
| Fond principal | Noir | `#0e1117` |
| Fond sidebar | Gris foncé | `#161b22` |
| Accents | Vert menthe | `#00cc96` |
| Erreurs | Rouge | `#ff6b6b` |
| Info | Bleu | `#58a6ff` |

---

## 6. Flow de l'Application

```
┌─────────────────────────────────────────────────────────────┐
│                    DÉMARRAGE DE L'APP                        │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. Chargement des données (bank.csv ou fichier uploadé)    │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. Navigation via Sidebar (Accueil/Prédiction/Analyse/    │
│    Performance/GUIDE)                                       │
└─────────────────────┬───────────────────────────────────────┘
                      │
          ┌───────────┼───────────┐
          ▼           ▼           ▼
    ┌─────────┐ ┌─────────┐ ┌─────────┐
    │Prédiction│ │Analyse  │ │Performance│
    │  Form   │ │ Stats  │ │  Métriques│
    └─────────┘ └─────────┘ └─────────┘
```

---

## 7. Métriques Expliquées

### 7.1 Accuracy (Précision)
```
Accuracy = (TP + TN) / Total
```
**Exemple :** Si 85% des prédictions sont correctes, Accuracy = 0.85

**Limite :** Peut être trompeuse avec des classes déséquilibrées (ici ~88% "non" vs ~12% "oui")

### 7.2 Precision
```
Precision = TP / (TP + FP)
```
**Question :** "Parmi ceux prédits positifs, combien le sont vraiment ?"

### 7.3 Recall (Rappel)
```
Recall = TP / (TP + FN)
```
**Question :** "Parmi tous les réels positifs, combien a-t-on trouvés ?"

### 7.4 F1-Score
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
**Utilité :** Équilibre entre Precision et Recall

---

## 8. Variables du Dataset

| Variable | Type | Description |
|----------|------|-------------|
| age | Numérique | Âge du client |
| job | Catégoriel | Profession (admin, blue-collar, entrepreneur, etc.) |
| marital | Catégoriel | État civil (married, single, divorced) |
| education | Catégoriel | Niveau éducation (primary, secondary, tertiary) |
| default | Catégoriel | Défaut de paiement (yes/no) |
| balance | Numérique | Solde annuel du compte |
| housing | Catégoriel | Prêt immobilier en cours |
| loan | Catégoriel | Prêt personnel en cours |
| contact | Catégoriel | Type de contact (cellular, telephone) |
| day | Numérique | Jour du dernier contact |
| month | Catégoriel | Mois du dernier contact |
| duration | Numérique | Durée du dernier appel (secondes) |
| campaign | Numérique | Nombre de contacts pendant cette campagne |
| pdays | Numérique | Jours depuis le dernier contact (-1 = jamais) |
| previous | Numérique | Nombre de contacts avant cette campagne |
| poutcome | Catégoriel | Résultat campagne précédente |
| **y** | **Cible** | **Réponse à la campagne (yes/no)** |

---

## 9. Comment Utiliser l'Application

### 9.1 Pour une Prédiction

1. Sélectionner "Importer un fichier" dans le sidebar (optionnel)
2. Aller dans "🔮 Prédiction"
3. Remplir le formulaire avec les infos du client
4. Cliquer sur "Obtenir la Prédiction"
5. Interpreter le résultat (Oui/Non + Probabilité)

### 9.2 Pour Analyser les Données

1. Aller dans "📊 Analyse Exploratoire"
2. Explorer les onglets (Stats, Cible, Démographie, Corrélations)
3. Comprendre les patterns dans les données

### 9.3 Pour Évaluer le Modèle

1. Aller dans "📈 Performance du Modèle"
2. Choisir le type de modèle (Voting/Stacking/RF)
3. Cliquer sur "Entraîner le Modèle"
4. Analyser les métriques et graphiques

---

## 10. Conclusion

Cette application démontre l'utilisation pratique des modèles d'ensemble en ML. Elle permet :

- ✅ **Prédire** les clients susceptibles de répondre
- ✅ **Analyser** les facteurs clés de succès
- ✅ **Évaluer** la performance du modèle
- ✅ **Comprendre** les résultats via des visualisations

Le code est modulaire et peut être adapté à d'autres datasets de classification binaire.

---

**Auteurs :** TP2 IIA S6 2025-2026 - ISJM
**Technologies :** Streamlit, Scikit-learn, Pandas, Matplotlib
