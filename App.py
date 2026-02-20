"""
🏦 Application Streamlit - Prédiction de Réponse au Marketing Bancaire
TP2 IIA S6 - Modèles ML d'Ensemble

Auteur: HLDX - Henri Ledoux SAME
Date: 2025-2026
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, AdaBoostClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             classification_report, confusion_matrix, roc_curve, auc,
                             precision_recall_curve, average_precision_score)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION DU THÈME SOMBRE
# =============================================================================
st.set_page_config(
    page_title="Prédiction Marketing Bancaire - TP2",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS pour le thème sombre professionnel
st.markdown("""
<style>
    /* Theme sombre principal */
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    
    /* Headers et titres */
    h1, h2, h3, h4, h5, h6 {
        color: #00cc96 !important;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
    }
    
    /* Cards et containers */
    div.stMetric {
        background-color: #161b22;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #30363d;
    }
    
    /* Boutons */
    .stButton > button {
        background-color: #238636;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 20px;
    }
    .stButton > button:hover {
        background-color: #2ea043;
    }
    
    /* Success/Error/Warning messages */
    .stSuccess {
        background-color: #161b22;
        border-left: 4px solid #238636;
    }
    .stError {
        background-color: #161b22;
        border-left: 4px solid #da3633;
    }
    .stInfo {
        background-color: #161b22;
        border-left: 4px solid #58a6ff;
    }
    
    /* Dataframes */
    .stDataFrame {
        background-color: #161b22;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #21262d;
        border-radius: 4px 4px 0px 0px;
        padding: 10px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #00cc96;
        color: white;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: #21262d;
        border-radius: 8px;
    }
    
    /* Custom CSS for better readability */
    p, li, div {
        color: #c9d1d9 !important;
    }
    
    /* Code blocks */
    code {
        background-color: #21262d;
        color: #00cc96 !important;
    }
    
    /* Separator */
    hr {
        border-color: #30363d;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# FONCTIONS UTILITAIRES
# =============================================================================

@st.cache_data
def load_data_from_file(uploaded_file):
    """Charger les données depuis un fichier uploadé"""
    try:
        if uploaded_file.name.endswith('.csv'):
            return pd.read_csv(uploaded_file, sep=';')
        elif uploaded_file.name.endswith('.xlsx'):
            return pd.read_excel(uploaded_file)
        else:
            st.error("Format de fichier non supporté. Utilisez CSV ou Excel.")
            return None
    except Exception as e:
        st.error(f"Erreur lors du chargement: {e}")
        return None

@st.cache_data
def load_default_data():
    """Charger les données par défaut"""
    return pd.read_csv('bank.csv', sep=';')

def preprocess_data(df, target_col='y'):
    """Prétraiter les données avec gestion des variables catégorielles"""
    data = df.copy()
    
    # Mapper la cible si nécessaire
    if data[target_col].dtype == 'object':
        data[target_col] = data[target_col].map({'yes': 1, 'no': 0, 'Yes': 1, 'No': 0})
    
    # Identifier les colonnes
    categorical_cols = data.select_dtypes(include=['object']).columns.tolist()
    if target_col in categorical_cols:
        categorical_cols.remove(target_col)
    
    numerical_cols = data.select_dtypes(include=['int64', 'float64']).columns.tolist()
    if target_col in numerical_cols:
        numerical_cols.remove(target_col)
    
    return data, categorical_cols, numerical_cols

def train_ensemble_model(X, y, model_type='voting'):
    """Entraîner différents types de modèles"""
    # Division des données
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standardisation
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Définition des modèles
    models = {}
    
    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    
    # Gradient Boosting
    gb = GradientBoostingClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    
    # Logistic Regression
    lr = LogisticRegression(
        random_state=42,
        class_weight='balanced',
        max_iter=1000,
        C=0.5
    )
    
    # AdaBoost
    ada = AdaBoostClassifier(
        n_estimators=100,
        learning_rate=0.5,
        random_state=42
    )
    
    if model_type == 'voting':
        # Voting Classifier (Soft Voting)
        ensemble = VotingClassifier(
            estimators=[
                ('rf', rf),
                ('gb', gb),
                ('lr', lr)
            ],
            voting='soft',
            n_jobs=-1
        )
    elif model_type == 'stacking':
        # Stacking Classifier
        ensemble = StackingClassifier(
            estimators=[
                ('rf', rf),
                ('gb', gb),
                ('lr', lr)
            ],
            final_estimator=LogisticRegression(class_weight='balanced'),
            cv=5
        )
    else:
        ensemble = rf
    
    # Entraînement
    ensemble.fit(X_train_scaled, y_train)
    
    # Prédictions
    y_pred = ensemble.predict(X_test_scaled)
    y_proba = ensemble.predict_proba(X_test_scaled)[:, 1]
    
    # Métriques
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': auc(roc_curve(y_test, y_proba)[0], roc_curve(y_test, y_proba)[1])
    }
    
    # Cross-validation
    cv_scores = cross_val_score(ensemble, X_train_scaled, y_train, cv=5, scoring='f1')
    
    return ensemble, scaler, X_test_scaled, y_test, y_pred, y_proba, metrics, cv_scores

def create_feature_importance_plot(model, feature_names):
    """Créer un graphique d'importance des features"""
    # Extraire l'importance des features
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'named_estimators_'):
        importances = model.named_estimators_['rf'].feature_importances_
    else:
        return None
    
    # Créer le DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=True)
    
    # Créer le graphique
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(importance_df)))
    ax.barh(importance_df['feature'], importance_df['importance'], color=colors)
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_ylabel('Features', fontsize=12)
    ax.set_title('🔍 Importance des Features dans la Prédiction', fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=10)
    
    # Ajouter les valeurs
    for i, (idx, row) in enumerate(importance_df.iterrows()):
        ax.text(row['importance'] + 0.005, i, f"{row['importance']:.3f}", 
                va='center', fontsize=9, color='white')
    
    plt.tight_layout()
    return fig

def create_confusion_matrix_plot(y_true, y_pred):
    """Créer une matrice de confusion stylisée"""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Style sombre
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Non', 'Oui'], 
                yticklabels=['Non', 'Oui'],
                annot_kws={'size': 14, 'weight': 'bold'},
                cbar_kws={'label': 'Nombre'})
    
    ax.set_xlabel('Prédiction', fontsize=12)
    ax.set_ylabel('Valeur Réelle', fontsize=12)
    ax.set_title('📊 Matrice de Confusion', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig

def create_roc_curve_plot(y_true, y_proba):
    """Créer la courbe ROC"""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(fpr, tpr, color='#00cc96', lw=2, 
            label=f'Courbe ROC (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='#ff6b6b', lw=2, linestyle='--', label='Aléatoire')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Taux de Faux Positifs', fontsize=12)
    ax.set_ylabel('Taux de Vrais Positifs', fontsize=12)
    ax.set_title('🎯 Courbe ROC', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def create_precision_recall_plot(y_true, y_proba):
    """Créer la courbe Precision-Recall"""
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    avg_precision = average_precision_score(y_true, y_proba)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(recall, precision, color='#00cc96', lw=2,
            label=f'Courbe PR (AP = {avg_precision:.3f})')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Rappel (Recall)', fontsize=12)
    ax.set_ylabel('Précision (Precision)', fontsize=12)
    ax.set_title('📈 Courbe Precision-Recall', fontsize=14, fontweight='bold')
    ax.legend(loc='lower left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

# =============================================================================
# TITRE PRINCIPAL
# =============================================================================

st.title("🏦 Prédiction de Réponse au Marketing Bancaire")
st.markdown("""
<div style='background-color: #161b22; padding: 20px; border-radius: 10px; border-left: 4px solid #00cc96; margin-bottom: 20px;'>
    <h3 style='margin: 0; color: #00cc96;'>TP2 - Modèles ML d'Ensemble</h3>
    <p style='margin: 10px 0 0 0; color: #c9d1d9;'>
        Cette application permet de prédire si un client est susceptible de répondre favorablement 
        à une campagne de marketing téléphonique bancaire. Elle utilise des modèles d'ensemble 
        (Random Forest, Gradient Boosting, Voting Classifier) pour maximiser la précision des prédictions.
    </p>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# SIDEBAR - NAVIGATION ET PARAMÈTRES
# =============================================================================

st.sidebar.header("⚙️ Configuration")
st.sidebar.markdown("---")

# Choix de la source de données
st.sidebar.subheader("📁 Source de Données")
data_source = st.sidebar.radio(
    "Sélectionner la source:",
    ["Dataset par défaut (bank.csv)", "Importer un fichier"]
)

df = None

if data_source == "Importer un fichier":
    uploaded_file = st.sidebar.file_uploader(
        "Télécharger un fichier CSV ou Excel",
        type=['csv', 'xlsx']
    )
    if uploaded_file:
        df = load_data_from_file(uploaded_file)
        if df is not None:
            st.sidebar.success(f"Fichier chargé: {uploaded_file.name}")
else:
    df = load_default_data()
    st.sidebar.info("Dataset bank.csv chargé par défaut")

# Navigation principale
st.sidebar.markdown("---")
st.sidebar.subheader("🧭 Navigation")
page = st.sidebar.selectbox(
    "Aller à:",
    ["🏠 Accueil", "🔮 Prédiction", "📊 Analyse Exploratoire", "📈 Performance du Modèle", "🎓 Guide d'Interprétation"]
)

# =============================================================================
# PAGE ACCUEIL
# =============================================================================

if page == "🏠 Accueil":
    st.header("Bienvenue dans l'application de Prédiction Marketing Bancaire")
    
    # Description du projet
    st.markdown("""
    ## 📋 À propos de ce projet
    
    Cette application a été développée dans le cadre du **TP2 d'Intelligence Artificielle Appliquée (IIA) S6** 
    sur le thème de **l'implémentation et du déploiement des modèles ML d'Ensemble**.
    
    ### 🎯 Objectif
    L'objectif est de construire un modèle de prédiction capable d'identifier les clients les plus susceptibles 
    de répondre favorablement à une campagne de marketing téléphonique bancaire.
    
    ### 📊 Données
    Le dataset contient des informations sur les clients d'une banque portugaise :
    - **Démographiques** : âge, profession, état matrimonial, éducation
    - **Financières** : solde du compte, prêts en cours
    - **Campagne** : type de contact, durée des appels, historique des contacts
    """)
    
    # Statistiques rapides
    if df is not None:
        st.subheader("📈 Aperçu des Données")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("📊 Total Clients", len(df))
        with col2:
            if 'y' in df.columns:
                positives = (df['y'] == 'yes').sum()
                st.metric("✅ Réponses Positives", positives)
            else:
                st.metric("✅ Réponses Positives", "N/A")
        with col3:
            if 'y' in df.columns:
                rate = (df['y'] == 'yes').mean() * 100
                st.metric("📈 Taux de Réponse", f"{rate:.1f}%")
            else:
                st.metric("📈 Taux de Réponse", "N/A")
        with col4:
            st.metric("📋 Nombre de Features", df.shape[1])
        
        # Aperçu des données
        st.subheader("👀 Aperçu des Données")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Colonnes disponibles
        st.subheader("📋 Features Disponibles")
        cols = df.columns.tolist()
        for i in range(0, len(cols), 3):
            c1, c2, c3 = st.columns(3)
            if i < len(cols):
                c1.code(cols[i])
            if i+1 < len(cols):
                c2.code(cols[i+1])
            if i+2 < len(cols):
                c3.code(cols[i+2])

# =============================================================================
# PAGE PRÉDICTION
# =============================================================================

elif page == "🔮 Prédiction":
    st.header("🔮 Prédiction pour un Nouveau Client")
    
    st.markdown("""
    <div style='background-color: #161b22; padding: 15px; border-radius: 10px; margin-bottom: 20px;'>
        <p style='margin: 0;'>
            <b>Instructions:</b> Remplissez les informations ci-dessous pour obtenir une prédiction. 
            Le modèle analysera les caractéristiques du client et prédira s'il est susceptible de répondre 
            favorablement à la campagne marketing.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    if df is not None:
        # Entraîner le modèle
        with st.spinner('🔄 Entraînement du modèle en cours...'):
            data_processed, cat_cols, num_cols = preprocess_data(df)
            
            # Encoder les variables catégorielles
            le_dict = {}
            for col in cat_cols:
                le = LabelEncoder()
                data_processed[col] = le.fit_transform(data_processed[col].astype(str))
                le_dict[col] = le
            
            X = data_processed.drop('y', axis=1)
            y = data_processed['y']
            
            model, scaler, X_test, y_test, y_pred, y_proba, metrics, cv_scores = train_ensemble_model(X, y)
        
        st.success("✅ Modèle entraîné avec succès!")
        
        # Formulaire de saisie
        st.subheader("📝 Informations du Client")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 👤 Démographie")
            age = st.number_input("Âge (18-100)", min_value=18, max_value=100, value=40, 
                                help="Âge du client en années")
            job = st.selectbox("Profession", 
                             ['blue-collar', 'management', 'technician', 'admin.', 'services', 
                              'retired', 'self-employed', 'entrepreneur', 'unemployed', 'housemaid', 'student', 'unknown'],
                             help="Catégorie professionnelle du client")
            marital = st.selectbox("État Civil", ['married', 'single', 'divorced'],
                                 help="Situation matrimoniale")
            education = st.selectbox("Niveau d'Éducation", ['primary', 'secondary', 'tertiary', 'unknown'],
                                   help="Niveau d'éducation le plus élevé")
            
            st.markdown("### 💰 Situation Financière")
            default = st.selectbox("Defaut de Paiement", ['no', 'yes'],
                                 help="Le client a-t-il un défaut de paiement?")
            balance = st.number_input("Solde du Compte (€)", value=1000, step=100,
                                     help="Solde moyen du compte bancaire")
            housing = st.selectbox("Prêt Immobilier", ['no', 'yes'],
                                 help="Le client a-t-il un prêt immobilier en cours?")
            loan = st.selectbox("Prêt Personnel", ['no', 'yes'],
                               help="Le client a-t-il un prêt personnel en cours?")
        
        with col2:
            st.markdown("### 📞 Contact")
            contact = st.selectbox("Type de Contact", ['cellular', 'telephone', 'unknown'],
                                  help="Comment le client a été contacté")
            day = st.number_input("Jour du Dernier Contact", min_value=1, max_value=31, value=15,
                                 help="Jour du mois du dernier contact")
            month = st.selectbox("Mois du Dernier Contact",
                                ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'],
                                help="Mois du dernier contact")
            
            st.markdown("### 📊 Historique de la Campagne")
            duration = st.number_input("Durée de l'Appel (secondes)", value=180, step=10,
                                     help="Durée du dernier appel en secondes")
            campaign = st.number_input("Nombre de Contacts (campagne)", min_value=1, value=2,
                                      help="Nombre de contacts pendant cette campagne")
            pdays = st.number_input("Jours depuis le Dernier Contact", value=-1,
                                   help="Nombre de jours depuis le dernier contact (-1 = pas de contact)")
            previous = st.number_input("Contacts Précédents", min_value=0, value=0,
                                     help="Nombre de contacts avant cette campagne")
            poutcome = st.selectbox("Résultat Précédent", ['unknown', 'failure', 'success', 'other'],
                                   help="Résultat de la campagne précédente")
        
        st.markdown("---")
        
        # Bouton de prédiction
        if st.button("🔮 Obtenir la Prédiction", type="primary", use_container_width=True):
            # Créer le vecteur de caractéristiques
            input_data = pd.DataFrame({
                'age': [age],
                'job': [job],
                'marital': [marital],
                'education': [education],
                'default': [default],
                'balance': [balance],
                'housing': [housing],
                'loan': [loan],
                'contact': [contact],
                'day': [day],
                'month': [month],
                'duration': [duration],
                'campaign': [campaign],
                'pdays': [pdays],
                'previous': [previous],
                'poutcome': [poutcome]
            })
            
            # Encoder les variables catégorielles
            for col in input_data.columns:
                if col in le_dict:
                    try:
                        input_data[col] = le_dict[col].transform([input_data[col].iloc[0]])[0]
                    except:
                        input_data[col] = 0
            
            # Standardiser
            input_scaled = scaler.transform(input_data)
            
            # Prédire
            prediction = model.predict(input_scaled)[0]
            proba = model.predict_proba(input_scaled)[0]
            
            # Afficher le résultat
            st.markdown("---")
            st.subheader("🎯 Résultat de la Prédiction")
            
            col1, col2 = st.columns(2)
            
            if prediction == 1:
                col1.success("✅ **Le client est susceptible de répondre POSITIVEMENT!**")
                col2.metric("Probabilité de réponse positive", f"{proba[1]*100:.1f}%")
                
                st.markdown("""
                <div style='background-color: rgba(35, 134, 54, 0.2); padding: 15px; border-radius: 10px; border-left: 4px solid #238636;'>
                    <b>Recommandation:</b> Ce client est un bon candidat pour la campagne marketing. 
                    Priorisez ce contact dans votre stratégie de ciblage.
                </div>
                """, unsafe_allow_html=True)
            else:
                col1.error("❌ **Le client est susceptible de répondre NÉGATIVEMENT**")
                col2.metric("Probabilité de réponse négative", f"{proba[0]*100:.1f}%")
                
                st.markdown("""
                <div style='background-color: rgba(218, 54, 51, 0.2); padding: 15px; border-radius: 10px; border-left: 4px solid #da3633;'>
                    <b>Recommandation:</b> Ce client a une faible probabilité de réponse positive. 
                    Vous pouvez considérer d'allouer vos ressources à d'autres prospects plus qualifiés.
                </div>
                """, unsafe_allow_html=True)
            
            # Facteurs d'influence
            st.markdown("---")
            st.subheader("🔍 Facteurs d'Influence")
            
            fig = create_feature_importance_plot(model, X.columns)
            if fig:
                st.pyplot(fig)
            
            st.markdown("""
            <div style='background-color: #161b22; padding: 10px; border-radius: 5px;'>
                <b>Légende:</b> Ce graphique montre les features qui ont le plus d'influence sur la prédiction. 
                Les valeurs les plus élevées indiquent les facteurs les plus déterminants.
            </div>
            """, unsafe_allow_html=True)
    else:
        st.warning("⚠️ Veuillez d'abord charger un jeu de données dans la barre latérale.")

# =============================================================================
# PAGE ANALYSE EXPLORATOIRE
# =============================================================================

elif page == "📊 Analyse Exploratoire":
    st.header("📊 Analyse Exploratoire des Données")
    
    st.markdown("""
    <div style='background-color: #161b22; padding: 15px; border-radius: 10px; margin-bottom: 20px;'>
        <p style='margin: 0;'>
            Cette section présente une analyse approfondie des données pour mieux comprendre les patterns 
            et les relations entre les différentes variables.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    if df is not None:
        # Tabs pour différentes analyses
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Statistiques", "🎯 Variable Cible", "👥 Démographie", "📊 Corrélations"])
        
        with tab1:
            st.subheader("📈 Statistiques Descriptives")
            
            # Statistiques numériques
            st.markdown("### Variables Numériques")
            numeric_df = df.select_dtypes(include=['int64', 'float64'])
            st.dataframe(numeric_df.describe(), use_container_width=True)
            
            # Statistiques catégorielles
            st.markdown("### Variables Catégorielles")
            cat_cols = df.select_dtypes(include=['object']).columns
            
            for col in cat_cols:
                if col != 'y':
                    st.markdown(f"**{col}**")
                    col_data = df[col].value_counts()
                    fig, ax = plt.subplots(figsize=(8, 4))
                    col_data.plot(kind='bar', ax=ax, color='#00cc96', alpha=0.7)
                    ax.set_title(f"Distribution de {col}")
                    ax.set_xlabel(col)
                    ax.set_ylabel("Nombre")
                    ax.tick_params(axis='x', rotation=45)
                    st.pyplot(fig)
        
        with tab2:
            st.subheader("🎯 Analyse de la Variable Cible")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### Distribution de la Cible")
                if 'y' in df.columns:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    colors = ['#ff6b6b', '#00cc96']
                    df['y'].value_counts().plot(kind='pie', ax=ax, colors=colors, 
                                                autopct='%1.1f%%', startangle=90)
                    ax.set_ylabel('')
                    ax.set_title("Distribution des Réponses", fontsize=14, fontweight='bold')
                    st.pyplot(fig)
            
            with col2:
                st.markdown("### Métriques de la Cible")
                total = len(df)
                positives = (df['y'] == 'yes').sum()
                negatives = (df['y'] == 'no').sum()
                
                st.metric("Total des Clients", total)
                st.metric("Réponses Positives", f"{positives} ({positives/total*100:.1f}%)")
                st.metric("Réponses Négatives", f"{negatives} ({negatives/total*100:.1f}%)")
        
        with tab3:
            st.subheader("👥 Analyse Démographique")
            
            # Analyse par âge
            st.markdown("### Distribution par Âge")
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Histogramme
            df['age'].hist(bins=30, ax=axes[0], color='#00cc96', alpha=0.7, edgecolor='white')
            axes[0].set_xlabel('Âge')
            axes[0].set_ylabel('Nombre de Clients')
            axes[0].set_title("Distribution des Âges")
            
            # Par réponse
            df[df['y'] == 'yes']['age'].hist(bins=20, ax=axes[1], alpha=0.7, 
                                             label='Réponse Positive', color='#00cc96')
            df[df['y'] == 'no']['age'].hist(bins=20, ax=axes[1], alpha=0.5, 
                                            label='Réponse Négative', color='#ff6b6b')
            axes[1].set_xlabel('Âge')
            axes[1].set_ylabel('Nombre')
            axes[1].set_title("Âge par Réponse")
            axes[1].legend()
            
            st.pyplot(fig)
            
            # Analyse par profession
            st.markdown("### Taux de Réponse par Profession")
            if 'job' in df.columns and 'y' in df.columns:
                job_response = df.groupby('job')['y'].apply(
                    lambda x: (x == 'yes').mean() * 100
                ).sort_values(ascending=True)
                
                fig, ax = plt.subplots(figsize=(10, 8))
                colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(job_response)))
                job_response.plot(kind='barh', ax=ax, color=colors)
                ax.set_xlabel('Taux de Réponse Positive (%)')
                ax.set_ylabel('Profession')
                ax.set_title('Taux de Réponse par Profession', fontsize=14, fontweight='bold')
                
                # Ajouter les valeurs
                for i, v in enumerate(job_response):
                    ax.text(v + 0.5, i, f'{v:.1f}%', va='center', fontsize=9)
                
                st.pyplot(fig)
                
                # Analyse par état matrimonial
                st.markdown("### Taux de Réponse par État Civil")
                if 'marital' in df.columns:
                    marital_response = df.groupby('marital')['y'].apply(
                        lambda x: (x == 'yes').mean() * 100
                    )
                    
                    fig, ax = plt.subplots(figsize=(8, 5))
                    colors = ['#ff6b6b', '#00cc96', '#58a6ff']
                    marital_response.plot(kind='bar', ax=ax, color=colors)
                    ax.set_xlabel('État Civil')
                    ax.set_ylabel('Taux de Réponse (%)')
                    ax.set_title('Taux de Réponse par État Civil', fontsize=14, fontweight='bold')
                    ax.tick_params(axis='x', rotation=0)
                    
                    for i, v in enumerate(marital_response):
                        ax.text(i, v + 0.5, f'{v:.1f}%', ha='center', fontsize=11)
                    
                    st.pyplot(fig)
        
        with tab4:
            st.subheader("📊 Matrice de Corrélation")
            
            # Préparer les données pour la corrélation
            data_corr = df.copy()
            
            # Encoder les variables catégorielles pour la corrélation
            for col in data_corr.select_dtypes(include=['object']).columns:
                try:
                    data_corr[col] = LabelEncoder().fit_transform(data_corr[col])
                except:
                    data_corr = data_corr.drop(col, axis=1)
            
            # Calculer la corrélation
            corr_matrix = data_corr.corr()
            
            # Afficher la heatmap
            fig, ax = plt.subplots(figsize=(14, 12))
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
            sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                       center=0, square=True, linewidths=0.5, ax=ax,
                       annot_kws={'size': 8})
            ax.set_title('Matrice de Corrélation des Variables', fontsize=14, fontweight='bold')
            st.pyplot(fig)
            
            # Corrélation avec la cible
            st.markdown("### Corrélation avec la Cible")
            if 'y' in corr_matrix.columns:
                target_corr = corr_matrix['y'].drop('y').sort_values(ascending=False)
                
                fig, ax = plt.subplots(figsize=(10, 8))
                colors = ['#00cc96' if x > 0 else '#ff6b6b' for x in target_corr]
                target_corr.plot(kind='barh', ax=ax, color=colors)
                ax.set_xlabel('Coefficient de Corrélation')
                ax.set_title('Corrélation des Features avec la Cible', fontsize=14, fontweight='bold')
                ax.axvline(x=0, color='white', linestyle='--')
                st.pyplot(fig)
    else:
        st.warning("⚠️ Veuillez charger un jeu de données.")

# =============================================================================
# PAGE PERFORMANCE DU MODÈLE
# =============================================================================

elif page == "📈 Performance du Modèle":
    st.header("📈 Performance du Modèle")
    
    st.markdown("""
    <div style='background-color: #161b22; padding: 15px; border-radius: 10px; margin-bottom: 20px;'>
        <p style='margin: 0;'>
            Cette section présente les métriques de performance du modèle d'ensemble, 
            incluant l'évaluation de différents algorithmes et la validation croisée.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    if df is not None:
        # Choix du type de modèle
        st.subheader("⚙️ Configuration du Modèle")
        
        col1, col2 = st.columns(2)
        
        with col1:
            model_type = st.selectbox(
                "Type de Modèle d'Ensemble",
                ['voting', 'stacking', 'random_forest'],
                format_func=lambda x: {
                    'voting': '🗳️ Voting Classifier',
                    'stacking': '🧱 Stacking Classifier',
                    'random_forest': '🌲 Random Forest'
                }[x]
            )
        
        with col2:
            test_size = st.slider("Taille du Test (%)", 10, 40, 20) / 100
        
        # Entraînement
        if st.button("🚀 Entraîner le Modèle", type="primary"):
            with st.spinner('🔄 Entraînement en cours...'):
                # Prétraitement
                data_processed, cat_cols, num_cols = preprocess_data(df)
                
                # Encoder
                le_dict = {}
                for col in cat_cols:
                    le = LabelEncoder()
                    data_processed[col] = le.fit_transform(data_processed[col].astype(str))
                    le_dict[col] = le
                
                X = data_processed.drop('y', axis=1)
                y = data_processed['y']
                
                # Entraîner
                model, scaler, X_test, y_test, y_pred, y_proba, metrics, cv_scores = train_ensemble_model(
                    X, y, model_type=model_type
                )
                
                # Stocker dans session state
                st.session_state['model'] = model
                st.session_state['scaler'] = scaler
                st.session_state['X_test'] = X_test
                st.session_state['y_test'] = y_test
                st.session_state['y_pred'] = y_pred
                st.session_state['y_proba'] = y_proba
                st.session_state['metrics'] = metrics
                st.session_state['cv_scores'] = cv_scores
                st.session_state['X'] = X
                st.session_state['le_dict'] = le_dict
            
            st.success("✅ Modèle entraîné avec succès!")
        
        # Afficher les résultats si disponibles
        if 'metrics' in st.session_state:
            metrics = st.session_state['metrics']
            cv_scores = st.session_state['cv_scores']
            
            # Métriques principales
            st.subheader("📊 Métriques de Performance")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("🎯 Accuracy", f"{metrics['accuracy']*100:.1f}%",
                         help="Proportion de prédictions correctes")
            with col2:
                st.metric("Precision", f"{metrics['precision']*100:.1f}%",
                         help="Proportion de vrais positifs parmi les prédictions positives")
            with col3:
                st.metric("📉 Recall", f"{metrics['recall']*100:.1f}%",
                         help="Proportion de positifs correctement identifiés")
            with col4:
                st.metric("⚖️ F1-Score", f"{metrics['f1']*100:.1f}%",
                         help="Moyenne harmonique de precision et recall")
            
            # Métriques supplémentaires
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("📊 ROC-AUC", f"{metrics['roc_auc']*100:.1f}%",
                         help="Aire sous la courbe ROC")
            with col2:
                st.metric("🔄 Cross-Val F1 (moyenne)", f"{cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%",
                         help="Score F1 moyen sur 5-fold cross-validation")
            
            # Visualisations
            st.markdown("---")
            st.subheader("📈 Visualisations")
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = create_confusion_matrix_plot(st.session_state['y_test'], st.session_state['y_pred'])
                st.pyplot(fig)
                
                st.markdown("""
                **Interprétation de la matrice de confusion:**
                - Vrai Négatif (TN): Clients correctement identifiés comme non-répondeurs
                - Faux Positif (FP): Clients prédits comme répondeurs mais qui n'ont pas répondu
                - Faux Négatif (FN): Clients manqués qui auraient répondu
                - Vrai Positif (TP): Clients correctement identifiés comme répondeurs
                """)
            
            with col2:
                fig = create_roc_curve_plot(st.session_state['y_test'], st.session_state['y_proba'])
                st.pyplot(fig)
                
                st.markdown("""
                **Interprétation de la courbe ROC:**
                - La courbe montre le compromis entre le taux de vrais positifs et le taux de faux positifs
                - Plus la courbe est proche du coin supérieur gauche, meilleur est le modèle
                - L'AUC (Area Under Curve) mesure la capacité de discrimination globale
                """)
            
            # Precision-Recall Curve
            fig = create_precision_recall_plot(st.session_state['y_test'], st.session_state['y_proba'])
            st.pyplot(fig)
            
            st.markdown("""
            **Courbe Precision-Recall:**
            - Utile particulièrement quand les classes sont déséquilibrées
            - Montre le compromis entre précision et rappel pour différents seuils
            """)
            
            # Rapport de classification
            st.subheader("📋 Rapport de Classification Détaillé")
            
            report = classification_report(
                st.session_state['y_test'], 
                st.session_state['y_pred'], 
                target_names=['Non (0)', 'Oui (1)']
            )
            
            st.code(report)
            
            # Feature Importance
            st.subheader("🔍 Importance des Features")
            
            fig = create_feature_importance_plot(
                st.session_state['model'], 
                st.session_state['X'].columns
            )
            st.pyplot(fig)
            
            # Comparaison des modèles
            st.markdown("---")
            st.subheader("🔄 Comparaison avec d'autres Modèles")
            
            # Entraîner les autres modèles pour comparaison
            X_train, X_test, y_train, y_test = train_test_split(
                st.session_state['X'], st.session_state['y'], 
                test_size=test_size, random_state=42, stratify=st.session_state['y']
            )
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Définir les modèles
            models_to_compare = {
                'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, 
                                                       class_weight='balanced', random_state=42),
                'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=5, 
                                                               random_state=42),
                'Logistic Regression': LogisticRegression(class_weight='balanced', 
                                                       max_iter=1000, random_state=42),
                'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42)
            }
            
            results = []
            
            for name, mdl in models_to_compare.items():
                mdl.fit(X_train_scaled, y_train)
                y_pred_mdl = mdl.predict(X_test_scaled)
                y_proba_mdl = mdl.predict_proba(X_test_scaled)[:, 1]
                
                results.append({
                    'Modèle': name,
                    'Accuracy': accuracy_score(y_test, y_pred_mdl),
                    'Precision': precision_score(y_test, y_pred_mdl),
                    'Recall': recall_score(y_test, y_pred_mdl),
                    'F1-Score': f1_score(y_test, y_pred_mdl),
                    'ROC-AUC': auc(roc_curve(y_test, y_proba_mdl)[0], roc_curve(y_test, y_proba_mdl)[1])
                })
            
            results_df = pd.DataFrame(results)
            
            # Afficher le tableau
            st.dataframe(results_df.style.format({
                'Accuracy': '{:.1%}',
                'Precision': '{:.1%}',
                'Recall': '{:.1%}',
                'F1-Score': '{:.1%}',
                'ROC-AUC': '{:.1%}'
            }).background_gradient(subset=['F1-Score', 'ROC-AUC'], cmap='Greens'), 
            use_container_width=True)
            
            # Graphique de comparaison
            fig, ax = plt.subplots(figsize=(12, 6))
            results_df.set_index('Modèle').plot(kind='bar', ax=ax, width=0.8)
            ax.set_title('Comparaison des Performances des Modèles', fontsize=14, fontweight='bold')
            ax.set_ylabel('Score')
            ax.set_ylim(0, 1.1)
            ax.legend(loc='lower right')
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
            ax.grid(axis='y', alpha=0.3)
            st.pyplot(fig)
    else:
        st.warning("⚠️ Veuillez charger un jeu de données.")

# =============================================================================
# PAGE GUIDE D'INTERPRÉTATION
# =============================================================================

elif page == "🎓 Guide d'Interprétation":
    st.header("🎓 Guide d'Interprétation des Résultats")
    
    st.markdown("""
    <div style='background-color: #161b22; padding: 20px; border-radius: 10px; border-left: 4px solid #00cc96; margin-bottom: 20px;'>
        <h3 style='margin: 0 0 10px 0; color: #00cc96;'>Comment interpréter les résultats?</h3>
        <p style='margin: 0;'>
            Ce guide vous aide à comprendre les métriques et les visualisations générées par le modèle.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Section 1: Métriques
    st.subheader("📊 Comprendre les Métriques")
    
    with st.expander("🎯 Accuracy (Précision Globale)", expanded=True):
        st.markdown("""
        **Definition:** Proportion de prédictions correctes parmi toutes les prédictions.
        
        **Formula:** (Vrai Positif + Vrai Négatif) / Total
        
        **Interpretation:**
        - > 90%: Excellent
        - 80-90%: Bon
        - 70-80%: Acceptable
        - < 70%: À améliorer
        
        **Attention:** Peut être trompeuse quand les classes sont déséquilibrées.
        """)
    
    with st.expander("📈 Precision (Précision)"):
        st.markdown("""
        **Definition:** Proportion de prédictions positives qui sont correctes.
        
        **Formula:** Vrai Positif / (Vrai Positif + Faux Positif)
        
        **Interpretation:**
        - Haute precision = Few false positives
        - Utile quand le coût d'un faux positif est élevé
        - Exemple: Ne pas contacter des clients qui ne répondront pas
        """)
    
    with st.expander("📉 Recall (Rappel)"):
        st.markdown("""
        **Definition:** Proportion de positifs réels qui sont correctement identifiés.
        
        **Formula:** Vrai Positif / (Vrai Positif + Faux Négatif)
        
        **Interpretation:**
        - Haut recall = Few missed positives
        - Utile quand le coût d'un faux négatif est élevé
        - Exemple: Ne pas manquer des clients potentiels
        """)
    
    with st.expander("⚖️ F1-Score"):
        st.markdown("""
        **Definition:** Moyenne harmonique de Precision et Recall.
        
        **Formula:** 2 × (Precision × Recall) / (Precision + Recall)
        
        **Interpretation:**
        - Donne une vision balancee quand les classes sont déséquilibrées
        - Le meilleur indicateur unique de performance
        """)
    
    # Section 2: Features importantes
    st.markdown("---")
    st.subheader("🔍 Comment lire l'Importance des Features?")
    
    st.markdown("""
    L'importance des features montre quelles variables ont le plus d'influence sur la prédiction.
    
    **Questions clés:**
    1. **Quelles sont les 5 features les plus importantes?**
       - Ce sont les facteurs qui influencent le plus la décision
    
    2. **L'importance est-elle cohérente avec la logique métier?**
       - Si non, cela peut indiquer un problème de données
    
    3. **Y a-t-il des features inattendues?**
       - Investiguer pour comprendre pourquoi
    """)
    
    # Section 3: Recommandations
    st.markdown("---")
    st.subheader("💡 Recommandations pour l'Utilisation")
    
    st.markdown("""
    1. **Seuils de décision:**
       - Ajuster le seuil de classification selon les objectifs бизнеса
       - Un seuil plus bas = plus de clients contactés, plus de faux positifs
       - Un seuil plus haut = moins de clients, plus de précision
    
    2. **Coûts et bénéfices:**
       - Considérer le coût de contact vs le gain potentiel
       - Adapter le modèle selon la stratégie de la banque
    
    3. **Mise à jour du modèle:**
       - Retraîner régulièrement avec de nouvelles données
       - Surveiller la dérive des performances
    
    4. **Validation:**
       - Toujours valider sur un ensemble de test независимый
       - Utiliser la cross-validation pour des estimations plus robustes
    """)
    
    # Section 4: Glossary
    st.markdown("---")
    st.subheader("📖 Glossaire")
    
    st.markdown("""
    | Terme | Définition |
    |--------|------------|
    | **Voting Classifier** | Combine plusieurs modèles par vote |
    | **Stacking** | Utilise les prédictions comme features pour un méta-modèle |
    | **Cross-validation** | Technique de validation avec plusieurs splits |
    | **ROC-AUC** | Mesure de la capacité de discrimination |
    | **Feature** | Variable d'entrée du modèle |
    | **Target** | Variable à prédire |
    | **Overfitting** | Quand le modèle fonctionne bien sur le train mais mal sur le test |
    """)

# =============================================================================
# FOOTER
# =============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #8b949e; padding: 20px;'>
    <p style='margin: 0;'>
        🏦 <b>TP2 IIA S6 2025-2026</b> - Implementation & Déploiement des Modèles ML d'Ensemble<br>
        <small>Développé par HLDX - Henri Ledoux SAME avec Streamlit, Scikit-learn, Pandas et Matplotlib</small>
    </p>
</div>
""", unsafe_allow_html=True)
