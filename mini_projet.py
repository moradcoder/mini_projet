import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
import warnings
warnings.filterwarnings('ignore')

# Configuration du style
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.unicode_minus'] = False
sns.set_palette("Set2")

# Chargement des donnees
df = pd.read_csv('updated_pollution_dataset.csv')

print("="*80)
print("PROJET DE CLASSIFICATION DE LA QUALITE DE L'AIR")
print("="*80)
print("\nCREATION DES DIAGRAMMES...\n")

# ============================================================================
# DIAGRAMME 1: STRUCTURE DU PROJET
# ============================================================================
fig, ax = plt.subplots(figsize=(14, 8))
ax.axis('off')
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)

ax.text(5, 9.5, "ARCHITECTURE DU PROJET DE CLASSIFICATION", 
        ha='center', va='center', fontsize=16, fontweight='bold', color='#2c3e50')

def add_rounded_box(ax, x, y, w, h, text, color, alpha=0.9):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                          facecolor=color, edgecolor='white', linewidth=2, alpha=alpha)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', 
            fontsize=9, fontweight='bold', color='white')

add_rounded_box(ax, 0.5, 7.5, 2.5, 1.2, "DONNEES\n9 features\n~5000 echantillons", '#3498db')
add_rounded_box(ax, 3.5, 7.5, 2.5, 1.2, "PREPARATION\nNormalisation\nTrain/Test split", '#2ecc71')
add_rounded_box(ax, 6.5, 7.5, 2.5, 1.2, "MODELES\n6 algorithmes\nOptimisation", '#e74c3c')
add_rounded_box(ax, 0.5, 5.5, 2.5, 1.2, "Decision Tree", '#e67e22')
add_rounded_box(ax, 3.5, 5.5, 2.5, 1.2, "Random Forest", '#e67e22')
add_rounded_box(ax, 6.5, 5.5, 2.5, 1.2, "KNN", '#e67e22')
add_rounded_box(ax, 0.5, 3.5, 2.5, 1.2, "SVM", '#e67e22')
add_rounded_box(ax, 3.5, 3.5, 2.5, 1.2, "Logistic Reg.", '#e67e22')
add_rounded_box(ax, 6.5, 3.5, 2.5, 1.2, "Naive Bayes", '#e67e22')
add_rounded_box(ax, 2, 1.2, 5.5, 1.2, "EVALUATION: Accuracy, F1-Score, Matrice Confusion", '#9b59b6')

arrows = [
    (3, 8.1, 3.5, 7.5), (6, 8.1, 6.5, 7.5), (1.75, 6.3, 1.75, 5.5),
    (4.75, 6.3, 4.75, 5.5), (7.75, 6.3, 7.75, 5.5), (1.75, 4.7, 3.5, 2.5),
    (4.75, 4.7, 4.75, 2.5), (7.75, 4.7, 6.5, 2.5)
]
for x1, y1, x2, y2 in arrows:
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='#7f8c8d', lw=2))

plt.tight_layout()
plt.savefig('1_architecture_projet.png', dpi=150, bbox_inches='tight')
plt.close()
print(" 1_architecture_projet.png sauvegarde")

# ============================================================================
# DIAGRAMME 2: DISTRIBUTION DES CLASSES
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 6))

class_counts = df['Air Quality'].value_counts()
colors_bar = ['#2ecc71', '#f39c12', '#e74c3c', '#9b59b6']
bars = ax.bar(class_counts.index, class_counts.values, color=colors_bar, edgecolor='black', linewidth=1.5)
ax.set_title('Distribution des Classes de Qualite de l\'Air', fontsize=16, fontweight='bold')
ax.set_xlabel('Qualite de l\'Air', fontsize=12)
ax.set_ylabel("Nombre d'echantillons", fontsize=12)
ax.grid(True, alpha=0.3, axis='y')

for bar, val in zip(bars, class_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, 
            str(val), ha='center', va='bottom', fontweight='bold', fontsize=12)

plt.tight_layout()
plt.savefig('2_distribution_classes.png', dpi=150, bbox_inches='tight')
plt.close()
print(" 2_distribution_classes.png sauvegarde")

# ============================================================================
# DIAGRAMME 3: PROPAGATION DES CLASSES (PIE CHART)
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 8))

wedges, texts, autotexts = ax.pie(class_counts.values, labels=class_counts.index, 
                                   autopct='%1.1f%%', colors=colors_bar, explode=[0.05, 0.05, 0.05, 0.05],
                                   shadow=True, startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(11)

ax.set_title('Propagation des Classes de Qualite de l\'Air', fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig('3_propagation_classes.png', dpi=150, bbox_inches='tight')
plt.close()
print(" 3_propagation_classes.png sauvegarde")

# ============================================================================
# DIAGRAMME 4: MATRICE DE CORRELATION
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 10))

corr_matrix = df.drop('Air Quality', axis=1).corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, linewidths=0.5, cbar_kws={'shrink': 0.8, 'label': 'Coefficient de correlation'},
            annot_kws={'size': 9}, ax=ax)
ax.set_title('Matrice de Correlation des Caracteristiques', fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig('4_matrice_correlation.png', dpi=150, bbox_inches='tight')
plt.close()
print(" 4_matrice_correlation.png sauvegarde")

# ============================================================================
# DIAGRAMME 5: DISTRIBUTION DE PM2.5 PAR CLASSE
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 7))

classes_ordre = ['Good', 'Moderate', 'Poor', 'Hazardous']
data_to_plot = [df[df['Air Quality'] == cls]['PM2.5'].values for cls in classes_ordre]

bp = ax.boxplot(data_to_plot, labels=classes_ordre, patch_artist=True, widths=0.6)
for patch, color in zip(bp['boxes'], colors_bar):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

for median in bp['medians']:
    median.set_color('black')
    median.set_linewidth(2)

ax.set_title('Distribution de PM2.5 par Classe de Qualite de l\'Air', fontsize=16, fontweight='bold')
ax.set_ylabel('PM2.5 (microgrammes/m³)', fontsize=12)
ax.set_xlabel('Qualite de l\'Air', fontsize=12)
ax.grid(True, alpha=0.3, axis='y')

stats_text = "Seuils OMS:\nGood < 10 | Moderate < 25 | Poor < 50 | Hazardous > 50"
ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=9,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('5_distribution_pm25_par_classe.png', dpi=150, bbox_inches='tight')
plt.close()
print(" 5_distribution_pm25_par_classe.png sauvegarde")

# ============================================================================
# PREPARATION DES DONNEES POUR LES MODELES
# ============================================================================
le = LabelEncoder()
df['Air Quality_encoded'] = le.fit_transform(df['Air Quality'])
X = df.drop(['Air Quality', 'Air Quality_encoded'], axis=1)
y = df['Air Quality_encoded']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# ============================================================================
# DIAGRAMME 6: NORMALISATION DES DONNEES
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Avant normalisation
ax1 = axes[0]
feature_before = X['PM2.5'].values[:100]
ax1.hist(feature_before, bins=20, color='#3498db', edgecolor='black', alpha=0.7)
ax1.set_title('Avant Normalisation', fontsize=14, fontweight='bold')
ax1.set_xlabel('Valeurs originales (PM2.5)', fontsize=11)
ax1.set_ylabel('Frequence', fontsize=11)
ax1.axvline(np.mean(feature_before), color='red', linestyle='--', linewidth=2, 
            label=f'Moyenne: {np.mean(feature_before):.1f}')
ax1.legend()

# Apres normalisation
ax2 = axes[1]
feature_after = X_scaled[:100, X.columns.get_loc('PM2.5')]
ax2.hist(feature_after, bins=20, color='#2ecc71', edgecolor='black', alpha=0.7)
ax2.set_title('Apres Normalisation (StandardScaler)', fontsize=14, fontweight='bold')
ax2.set_xlabel('Valeurs normalisees (PM2.5)', fontsize=11)
ax2.set_ylabel('Frequence', fontsize=11)
ax2.axvline(np.mean(feature_after), color='red', linestyle='--', linewidth=2,
            label=f'Moyenne: {np.mean(feature_after):.2f}')
ax2.legend()

plt.suptitle('Effet de la Normalisation sur la Distribution des Donnees', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('6_normalisation_donnees.png', dpi=150, bbox_inches='tight')
plt.close()
print(" 6_normalisation_donnees.png sauvegarde")

# ============================================================================
# ENTRAINEMENT DES MODELES
# ============================================================================
print("\nENTRAINEMENT DES MODELES...")

models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=15),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=200, max_depth=20, n_jobs=-1),
    'KNN': KNeighborsClassifier(n_neighbors=5, weights='distance', n_jobs=-1),
    'SVM': SVC(random_state=42, C=10, kernel='rbf', probability=True),
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, n_jobs=-1),
    'Naive Bayes': GaussianNB()
}

results = []
predictions = {}
trained_models = {}

for name, model in models.items():
    print(f"  Entrainement de {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    predictions[name] = y_pred
    trained_models[name] = model
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    results.append({'Model': name, 'Accuracy': acc, 'F1-Score': f1})

results_df = pd.DataFrame(results).sort_values('Accuracy', ascending=False)

# ============================================================================
# DIAGRAMME 7: COMPARAISON DES MODELES (ACCURACY)
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 6))

colors_perf = ['#2ecc71' if i == 0 else '#3498db' for i in range(len(results_df))]
bars = ax.bar(results_df['Model'], results_df['Accuracy'], color=colors_perf, edgecolor='black', linewidth=1.5)
ax.set_ylim(0, 1)
ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax.set_title('Comparaison des Modeles - Accuracy', fontsize=14, fontweight='bold')
ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
ax.grid(True, alpha=0.3, axis='y')

for bar, val in zip(bars, results_df['Accuracy']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
            f'{val:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.savefig('7_comparaison_accuracy.png', dpi=150, bbox_inches='tight')
plt.close()
print(" 7_comparaison_accuracy.png sauvegarde")

# ============================================================================
# DIAGRAMME 8: COMPARAISON DES MODELES (F1-SCORE)
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 6))

bars = ax.bar(results_df['Model'], results_df['F1-Score'], color='#e74c3c', edgecolor='black', linewidth=1.5, alpha=0.8)
ax.set_ylim(0, 1)
ax.set_ylabel('F1-Score', fontsize=12, fontweight='bold')
ax.set_title('Comparaison des Modeles - F1-Score', fontsize=14, fontweight='bold')
ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
ax.grid(True, alpha=0.3, axis='y')

for bar, val in zip(bars, results_df['F1-Score']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
            f'{val:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.savefig('8_comparaison_f1score.png', dpi=150, bbox_inches='tight')
plt.close()
print(" 8_comparaison_f1score.png sauvegarde")

# ============================================================================
# DIAGRAMME 9 A 14: MATRICES DE CONFUSION DES 6 MODELES
# ============================================================================
print("\n  Generation des matrices de confusion...")

# 9: Decision Tree
fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y_test, predictions['Decision Tree'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
            xticklabels=le.classes_, yticklabels=le.classes_,
            annot_kws={'size': 12})
ax.set_title('Matrice de Confusion - Decision Tree', fontsize=14, fontweight='bold')
ax.set_xlabel('Prediction', fontsize=12)
ax.set_ylabel('Reel', fontsize=12)
plt.tight_layout()
plt.savefig('9_matrice_confusion_decision_tree.png', dpi=150, bbox_inches='tight')
plt.close()
print("   9_matrice_confusion_decision_tree.png sauvegarde")

# 10: Random Forest
fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y_test, predictions['Random Forest'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax, 
            xticklabels=le.classes_, yticklabels=le.classes_,
            annot_kws={'size': 12})
ax.set_title('Matrice de Confusion - Random Forest', fontsize=14, fontweight='bold')
ax.set_xlabel('Prediction', fontsize=12)
ax.set_ylabel('Reel', fontsize=12)
plt.tight_layout()
plt.savefig('10_matrice_confusion_random_forest.png', dpi=150, bbox_inches='tight')
plt.close()
print("   10_matrice_confusion_random_forest.png sauvegarde")

# 11: KNN
fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y_test, predictions['KNN'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=ax, 
            xticklabels=le.classes_, yticklabels=le.classes_,
            annot_kws={'size': 12})
ax.set_title('Matrice de Confusion - KNN', fontsize=14, fontweight='bold')
ax.set_xlabel('Prediction', fontsize=12)
ax.set_ylabel('Reel', fontsize=12)
plt.tight_layout()
plt.savefig('11_matrice_confusion_knn.png', dpi=150, bbox_inches='tight')
plt.close()
print("   11_matrice_confusion_knn.png sauvegarde")

# 12: SVM
fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y_test, predictions['SVM'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', ax=ax, 
            xticklabels=le.classes_, yticklabels=le.classes_,
            annot_kws={'size': 12})
ax.set_title('Matrice de Confusion - SVM', fontsize=14, fontweight='bold')
ax.set_xlabel('Prediction', fontsize=12)
ax.set_ylabel('Reel', fontsize=12)
plt.tight_layout()
plt.savefig('12_matrice_confusion_svm.png', dpi=150, bbox_inches='tight')
plt.close()
print("   12_matrice_confusion_svm.png sauvegarde")

# 13: Logistic Regression
fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y_test, predictions['Logistic Regression'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', ax=ax, 
            xticklabels=le.classes_, yticklabels=le.classes_,
            annot_kws={'size': 12})
ax.set_title('Matrice de Confusion - Logistic Regression', fontsize=14, fontweight='bold')
ax.set_xlabel('Prediction', fontsize=12)
ax.set_ylabel('Reel', fontsize=12)
plt.tight_layout()
plt.savefig('13_matrice_confusion_logistic_regression.png', dpi=150, bbox_inches='tight')
plt.close()
print("   13_matrice_confusion_logistic_regression.png sauvegarde")

# 14: Naive Bayes
fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y_test, predictions['Naive Bayes'])
sns.heatmap(cm, annot=True, fmt='d', cmap='RdBu', ax=ax, 
            xticklabels=le.classes_, yticklabels=le.classes_,
            annot_kws={'size': 12})
ax.set_title('Matrice de Confusion - Naive Bayes', fontsize=14, fontweight='bold')
ax.set_xlabel('Prediction', fontsize=12)
ax.set_ylabel('Reel', fontsize=12)
plt.tight_layout()
plt.savefig('14_matrice_confusion_naive_bayes.png', dpi=150, bbox_inches='tight')
plt.close()
print("   14_matrice_confusion_naive_bayes.png sauvegarde")

# ============================================================================
# DIAGRAMME 15: ARBRE DE DECISION VISUALISE
# ============================================================================
dt_model = DecisionTreeClassifier(random_state=42, max_depth=3, min_samples_split=10)
dt_model.fit(X_train, y_train)

plt.figure(figsize=(20, 12))
plot_tree(dt_model, feature_names=X.columns, class_names=le.classes_, 
          filled=True, rounded=True, fontsize=8, precision=2)
plt.title('Arbre de Decision (Profondeur limitee a 3)', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('15_arbre_decision.png', dpi=150, bbox_inches='tight')
plt.close()
print(" 15_arbre_decision.png sauvegarde")

# ============================================================================
# DIAGRAMME 16: IMPORTANCE DES CARACTERISTIQUES
# ============================================================================
rf_model = RandomForestClassifier(random_state=42, n_estimators=200, n_jobs=-1)
rf_model.fit(X_train, y_train)

importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(12, 8))
colors_imp = plt.cm.viridis(np.linspace(0, 1, len(X.columns)))
bars = ax.barh(range(len(X.columns)), importances[indices], color=colors_imp, edgecolor='black')
ax.set_yticks(range(len(X.columns)))
ax.set_yticklabels([X.columns[i] for i in indices])
ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
ax.set_title('Importance des Caracteristiques (Random Forest)', fontsize=16, fontweight='bold')
ax.invert_yaxis()
ax.grid(True, alpha=0.3, axis='x')

for bar, val in zip(bars, importances[indices]):
    ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2, 
            f'{val:.3f}', ha='left', va='center', fontweight='bold')

plt.tight_layout()
plt.savefig('16_importance_caracteristiques.png', dpi=150, bbox_inches='tight')
plt.close()
print(" 16_importance_caracteristiques.png sauvegarde")

# ============================================================================
# DIAGRAMME 17: COURBES ROC (MEILLEUR MODELE)
# ============================================================================
best_model_name = results_df.iloc[0]['Model']
best_model = trained_models[best_model_name]

if hasattr(best_model, 'predict_proba'):
    y_proba = best_model.predict_proba(X_test)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    n_classes = len(le.classes_)
    colors_roc = ['#2ecc71', '#f39c12', '#e74c3c', '#9b59b6']
    
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test == i, y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2.5, color=colors_roc[i], 
                label=f'{le.classes_[i]} (AUC = {roc_auc:.3f})')
    
    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Aleatoire (AUC = 0.5)')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Taux de Faux Positifs', fontsize=12, fontweight='bold')
    ax.set_ylabel('Taux de Vrais Positifs', fontsize=12, fontweight='bold')
    ax.set_title(f'Courbes ROC - {best_model_name}', fontsize=14, fontweight='bold')
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('17_courbes_roc.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(" 17_courbes_roc.png sauvegarde")

# ============================================================================
# DIAGRAMME 18: VALIDATION CROISEE
# ============================================================================
cv_results = {}
for name, model in trained_models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    cv_results[name] = cv_scores

fig, ax = plt.subplots(figsize=(12, 6))
positions = range(len(cv_results))
bp_data = [cv_results[name] for name in cv_results.keys()]
bp = ax.boxplot(bp_data, positions=positions, patch_artist=True, widths=0.6)

colors_cv = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']
for patch, color in zip(bp['boxes'], colors_cv):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

ax.set_xticks(positions)
ax.set_xticklabels(cv_results.keys(), rotation=45, ha='right')
ax.set_ylabel('Accuracy (Validation Croisee 5-fold)', fontsize=12, fontweight='bold')
ax.set_title('Validation Croisee des 6 Modeles', fontsize=14, fontweight='bold')
ax.set_ylim(0.4, 1.0)
ax.grid(True, alpha=0.3, axis='y')

for i, (name, scores) in enumerate(cv_results.items()):
    mean_score = np.mean(scores)
    ax.plot(i, mean_score, 'ro', markersize=10, markeredgecolor='darkred')
    ax.text(i, mean_score + 0.02, f'm={mean_score:.3f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('18_validation_croisee.png', dpi=150, bbox_inches='tight')
plt.close()
print(" 18_validation_croisee.png sauvegarde")

# ============================================================================
# DIAGRAMME 19: RESUME FINAL
# ============================================================================
fig, ax = plt.subplots(figsize=(14, 8))
ax.axis('off')

ax.text(5, 9.2, "RESUME DES RESULTATS", ha='center', va='center', 
        fontsize=18, fontweight='bold', color='#2c3e50')

best_acc = results_df.iloc[0]['Accuracy']
best_model_name = results_df.iloc[0]['Model']
second_acc = results_df.iloc[1]['Accuracy']
worst_acc = results_df.iloc[-1]['Accuracy']

metrics_text = f"""
===============================================================================
                         METRIQUES GLOBALES                                 
===============================================================================

   MEILLEUR MODELE     : {best_model_name:<25}                    
   ACCURACY MAX        : {best_acc:.4f} ({best_acc*100:.2f}%)              
   ACCURACY MOYENNE    : {(best_acc + second_acc)/2:.4f} ({((best_acc + second_acc)/2)*100:.2f}%)
   ECART MAX-MIN       : {(best_acc - worst_acc):.4f}                      

===============================================================================
                     INFORMATIONS DU DATASET                           
===============================================================================

   Echantillons        : {len(df):<30}                               
   Caracteristiques    : {X.shape[1]}                                     
   Classes             : {len(le.classes_)}                               

===============================================================================
"""

ax.text(5, 7.5, metrics_text, ha='center', va='top', fontsize=11, 
        fontfamily='monospace', linespacing=1.5)

plt.tight_layout()
plt.savefig('19_resume_final.png', dpi=150, bbox_inches='tight')
plt.close()
print(" 19_resume_final.png sauvegarde")

# ============================================================================
# DIAGRAMME 20: TABLEAU RECAPITULATIF DES PERFORMANCES
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 4))
ax.axis('off')

table_data = []
for _, row in results_df.iterrows():
    table_data.append([row['Model'], f"{row['Accuracy']:.4f}", f"{row['Accuracy']*100:.2f}%", f"{row['F1-Score']:.4f}"])

table = ax.table(cellText=table_data, colLabels=['Modele', 'Accuracy', 'Pourcentage', 'F1-Score'],
                 cellLoc='center', loc='center', colWidths=[0.3, 0.2, 0.2, 0.2])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.5)

for (i, j), cell in table.get_celld().items():
    if i == 0:
        cell.set_facecolor('#3498db')
        cell.set_text_props(weight='bold', color='white')
    elif i > 0 and j == 0:
        cell.set_facecolor('#ecf0f1')
        cell.set_text_props(weight='bold')

ax.set_title('Tableau Recapitulatif des Performances des 6 Modeles', fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('20_tableau_performances.png', dpi=150, bbox_inches='tight')
plt.close()
print(" 20_tableau_performances.png sauvegarde")

# ============================================================================
# AFFICHAGE DES RESULTATS FINAUX
# ============================================================================
print("\n" + "="*80)
print("RESULTATS FINAUX DES 6 MODELES")
print("="*80)
print(results_df.to_string(index=False))

print("\n" + "="*80)
print(f"MEILLEUR MODELE: {best_model_name} avec Accuracy = {best_acc:.4f} ({best_acc*100:.2f}%)")
print("="*80)

print("\n" + "="*80)
print("20 DIAGRAMMES GENERES")
print("="*80)
diagrams = [
    "1_architecture_projet.png",
    "2_distribution_classes.png",
    "3_propagation_classes.png",
    "4_matrice_correlation.png",
    "5_distribution_pm25_par_classe.png",
    "6_normalisation_donnees.png",
    "7_comparaison_accuracy.png",
    "8_comparaison_f1score.png",
    "9_matrice_confusion_decision_tree.png",
    "10_matrice_confusion_random_forest.png",
    "11_matrice_confusion_knn.png",
    "12_matrice_confusion_svm.png",
    "13_matrice_confusion_logistic_regression.png",
    "14_matrice_confusion_naive_bayes.png",
    "15_arbre_decision.png",
    "16_importance_caracteristiques.png",
    "17_courbes_roc.png",
    "18_validation_croisee.png",
    "19_resume_final.png",
    "20_tableau_performances.png"
]
for d in diagrams:
    print(f"   {d}")

print("\nProjet termine avec succes!")