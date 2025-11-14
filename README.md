# 🧠 Projet BIOML — NLP  
### Classifieur de textes basé sur un RNN (PyTorch)  
### Réalisé *dans un cadre universitaire* à l’Université Claude Bernard Lyon 1  
### Projet mené **à trois** :  
- **Corroller Nathan** (p2208035)  
- **ABIDA Youssef** (p2024398 — M2 IA)  
- **Patricio Silva** (p2515195)

---

## 🎯 Objectif du projet
Ce projet universitaire avait pour but de **construire un classifieur de sentiments** basé sur des réseaux
de neurones récurrents (RNN et GRU) sous PyTorch.

Nous avons travaillé à trois pour :

- Prétraiter et nettoyer un corpus de **20 000 phrases annotées**  
- Construire un **RNN** puis un **GRU** pour la classification de sentiments  
- Analyser les performances avec matrices de confusion et visualisation des embeddings  
- Étudier les représentations internes apprises par les modèles  

---

## 📚 Données
Dataset de **20 000 phrases en anglais**, annotées par émotion :

- 16 000 pour l'entraînement  
- 2 000 pour la validation  
- 2 000 pour le test  

Format :  <phrase de longueur variable> <séparateur> <label émotion>

---

## 🛠️ Prétraitement mis en place
Nous avons développé, à trois, un pipeline complet comprenant :

### ✔️ Suppression des stopwords  
Nettoyage via NLTK afin d’éliminer les mots les plus fréquents et sans valeur émotionnelle.

### ✔️ Calcul TF-IDF  
Utilisé pour filtrer les mots trop peu pertinents ou trop rares.

### ✔️ Analyse des longueurs et padding automatique  
- Étude statistique de la longueur des phrases  
- Définition d’un `MAX_LENGTH = 10`  
- Tronquage ou padding via un token spécial `<PAD>`

### ✔️ Construction du vocabulaire  
- Extraction de tous les mots uniques  
- Création des tokens : `<PAD>` et `<UNK>`  
- Correspondance `{mot : id}` pour l’encodage one-hot

### ✔️ One-hot encoding & DataLoaders  
Implémentation d’une classe `TextDataset` gérant :  
- padding  
- troncage  
- conversion mots → IDs  
- conversion IDs → vecteurs one-hot  

### ✔️ Gestion du déséquilibre des classes  
Calcul des poids de classes via `compute_class_weight`, intégrés dans la perte `CrossEntropy`.

---

## 🧩 Architectures développées

### 🔵 Modèle RNN
- Embedding par couche linéaire  
- Cellule RNN unidirectionnelle  
- Couche linéaire finale pour la classification  
- Optimisation : Adam, CrossEntropy, early stopping  

### 🔵 Modèle GRU
- Architecture dérivée du cours avec portes de mise à jour  
- Meilleure gestion du contexte long terme  
- Même procédure d’entraînement que le RNN  

---

## 📊 Résultats

### 🎯 RNN — Meilleur modèle sur le test
- **Accuracy test : 80.05%**  
- Loss : 0.7047  
- Quelques confusions entre émotions proches  
- Matrice de confusion cohérente : diagonale dominante  

### 🎯 GRU
- **Accuracy test : 79.30%**  
- Loss : 0.8834  
- Moins de confusions que le RNN, meilleure stabilité  

### 🧠 Visualisation des embeddings
Un PCA appliqué sur les embeddings (5000×256 → 5000×2) montre :

- regroupements par polarité émotionnelle  
- séparation claire entre termes positifs et négatifs  
- embeddings informatifs pour la classification  

---

## 🧭 Analyse globale
- Les modèles RNN et GRU donnent des performances proches.  
- Le RNN est légèrement meilleur sur le test, mais le GRU est plus stable.  
- Les choix de prétraitement (TF-IDF, padding, vocabulaire filtré) ont un rôle crucial.  
- Les embeddings montrent une structuration sémantique cohérente.  
- Le modèle Skip-Gram a été commencé mais non convergent faute de temps — piste future.

---

## 👥 Auteurs  
Projet réalisé **à trois dans un cadre universitaire** :  
- **Corroller Nathan**  
- **ABIDA Youssef**  
- **Patricio Silva**  
Master 2 Informatique — Intelligence Artificielle  
Université Claude Bernard Lyon 1  
