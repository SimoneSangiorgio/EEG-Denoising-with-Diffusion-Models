import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import joblib
import mne


from signal_functions import signal_spd
from pathinator import BASE_DIR, TASK_FOLDER, NOTASK_FOLDER

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

from pyriemann.tangentspace import TangentSpace
from pyriemann.classification import MDM

#################################################################
print("--- 1. Configurazione del classificatore ---")
useless_channels = [21, 20]
EPOCH_DURATION_S = 4
OVERLAP_S = 1
LABEL_TASK = 1
LABEL_NOTASK = 0

#################################################################
print("\n--- 2. Estrazione e segmentazione dei dati ---")

def extract_segmented_spds(file_list, label):

    all_spds = []
    
    for file_path in tqdm(file_list, desc=f"Processing class '{label}'"):
        try:
            raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)


            if useless_channels:
                ch_names = raw.info['ch_names']
                ch_to_drop = [ch_names[i-1] for i in useless_channels if i <= len(ch_names)]
                raw.drop_channels(ch_to_drop)
            
            events = mne.make_fixed_length_events(raw, duration=EPOCH_DURATION_S, overlap=OVERLAP_S)
            epochs = mne.Epochs(raw, events, tmin=0., tmax=EPOCH_DURATION_S, baseline=None, preload=True, verbose=False)
            

            for epoch_data in epochs.get_data():

                epoch_tensor = np.expand_dims(epoch_data, axis=0)
                
                spd_matrix = signal_spd(epoch_tensor).squeeze(0).numpy()
                all_spds.append(spd_matrix)

        except Exception as e:
            print(f"\nErrore durante l'elaborazione di {file_path.name}: {e}. File saltato.")
            
    return np.array(all_spds)

task_files = sorted(list(TASK_FOLDER.glob('*.edf')))
notask_files = sorted(list(NOTASK_FOLDER.glob('*.edf')))

if not task_files or not notask_files:
    raise FileNotFoundError("Una o entrambe le cartelle non contengono file .edf")

X_task = extract_segmented_spds(task_files, "TASK")
X_notask = extract_segmented_spds(notask_files, "NO_TASK")

X = np.concatenate([X_task, X_notask], axis=0)
y = np.concatenate([
    np.full(X_task.shape[0], LABEL_TASK),
    np.full(X_notask.shape[0], LABEL_NOTASK)
])

print("\n--- Estrazione Completata ---")
print(f"Numero totale di campioni (epoche) generati: {X.shape[0]}")
print(f"Shape di un campione (matrice SPD): {X.shape[1:]}")
print(f"Distribuzione delle classi: {len(X_task)} (Task) vs {len(X_notask)} (No-Task)")


#################################################################
print("\n--- 3. Valutazione dei modelli con Validazione Incrociata ---")
classifiers = {
    "MDM": MDM(metric='riemann'),
    "TangentSpace_SVM": make_pipeline(
        TangentSpace(metric='riemann'),
        StandardScaler(),
        SVC(kernel='rbf', C=1.0, class_weight='balanced', probability=True)
    )
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
for name, clf in classifiers.items():
    print(f"\nValutando il classificatore: {name}...")
    scores = cross_val_score(clf, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
    results[name] = scores
    print(f"Accuratezza per ogni fold: {[f'{s:.2%}' for s in scores]}")
    print(f"Accuratezza Media: {np.mean(scores):.2%} (+/- {np.std(scores) * 2:.2%})")
best_model_name = max(results, key=lambda name: np.mean(results[name]))
print(f"\nIl modello migliore è: {best_model_name} con un'accuratezza media di {np.mean(results[best_model_name]):.2%}")

#################################################################
print(f"\n--- 4. Addestramento finale del modello '{best_model_name}' su tutti i dati ---")
best_clf = classifiers[best_model_name]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
best_clf.fit(X_train, y_train)
y_pred = best_clf.predict(X_test)
print("\n--- Performance sul Test Set di Riserva ---")
print(f"Accuratezza: {accuracy_score(y_test, y_pred):.2%}")
print("\nReport di Classificazione Dettagliato:")
print(classification_report(y_test, y_pred, target_names=['Senza Task', 'Con Task']))
print("\nMatrice di Confusione:")
ConfusionMatrixDisplay.from_estimator(best_clf, X_test, y_test, display_labels=['Senza Task', 'Con Task'], cmap='Blues')
plt.show()

#################################################################
print("\n--- 5. Salvataggio del modello addestrato ---")
final_model = classifiers[best_model_name]
final_model.fit(X, y)
model_path = BASE_DIR / "models" / f"best_model_{best_model_name}.joblib"
model_path.parent.mkdir(exist_ok=True)
joblib.dump(final_model, model_path)
print(f"Modello finale addestrato su {len(X)} campioni e salvato in: {model_path}")