# 🏦 Prédiction de Réponse au Marketing Bancaire

## TP2 - Modèles ML d'Ensemble

Cette application Streamlit prédit si un client est susceptible de répondre favorablement à une campagne de marketing téléphonique bancaire.

## Installation

1. Installer les dépendances :
```
bash
pip install -r requirements.txt
```

## Lancement de l'application

```
bash
streamlit run app.py
```

## Fonctionnalités

### 1. Prédiction 🔮
- Saisie des caractéristiques du client
- Prédiction en temps réel
- Affichage des probabilités
- Importance des features

### 2. Analyse des Données 📊
- Statistiques descriptives
- Distribution de la cible
- Analyse par âge et profession
- Taux de réponse par catégorie

### 3. Performance du Modèle 📈
- Métriques (Accuracy, Precision, Recall, F1)
- Matrice de confusion
- Comparaison des modèles (Random Forest, Gradient Boosting, Logistic Regression, Ensemble)

## Modèle utilisé

- **Ensemble Voting Classifier** combinant :
  - Random Forest (100 arbres, max_depth=10)
  - Gradient Boosting (100 estimateurs, max_depth=5)
  - Logistic Regression

## Dataset

- **Source** : bank.csv
- **Taille** : 4521 clients
- **Features** : 17 variables (âge, profession, éducation, solde, etc.)
- **Cible** : y (oui/non pour un dépôt à terme)
- **Taux de réponse** : ~11.5%

## Auteurs

TP2 IIA S6 2025-2026 - ISJM
