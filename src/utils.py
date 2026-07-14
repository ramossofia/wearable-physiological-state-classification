import pandas as pd
import numpy as np
from datetime import datetime
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from scipy.stats import randint
from imblearn.over_sampling import BorderlineSMOTE
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
from imblearn.over_sampling import BorderlineSMOTE
import warnings
warnings.filterwarnings('ignore')

def load_signal(path, colname=None):
    """
    Carga una señal fisiológica en formato Empatica E4 y reconstruye su eje temporal.
    """
    raw = pd.read_csv(path, header=None)
    
    start_str = str(raw.iloc[0, 0]).strip().replace("\ufeff", "")
    
    try:
        start_ts = float(start_str)
    except ValueError:
        try:
            start_dt = datetime.strptime(start_str, "%Y-%m-%d %H:%M:%S")
            start_ts = start_dt.timestamp()
        except:
            start_dt = datetime.fromisoformat(start_str)
            start_ts = start_dt.timestamp()
    
    raw_freq = str(raw.iloc[1, 0]).strip().replace("\ufeff", "")
    freq = float(raw_freq)
    
    values_raw = raw.iloc[2:].reset_index(drop=True)
    
    if values_raw.shape[1] == 1:
        values = pd.to_numeric(values_raw.iloc[:, 0], errors="coerce").values
    else:
        values = values_raw.apply(pd.to_numeric, errors='coerce').values
    
    n = len(values)
    time = start_ts + np.arange(n) / freq
    
    if colname is not None:
        if values.ndim == 1:
            df = pd.DataFrame({colname: values, 'time': time})
        else:
            df = pd.DataFrame({
                f'{colname}_x': values[:, 0],
                f'{colname}_y': values[:, 1],
                f'{colname}_z': values[:, 2],
                'time': time
            })
        return df, freq
    else:
        return {
            'start_time': start_ts,
            'sampling_rate': freq,
            'values': values,
            'time': time
        }

def load_tags(subject_path):
    """ Carga el archivo tags.csv de un sujeto, manejando múltiples formatos."""    

    if subject_path.endswith('tags.csv'):
        tags_path = subject_path
    else:
        tags_path = os.path.join(subject_path, "tags.csv")
    
    if not os.path.exists(tags_path):
        return []
    
    tags = []
    
    with open(tags_path, 'r') as f:
        for line_num, line in enumerate(f.readlines(), 1):
            line = line.strip()
            
            if not line:
                continue
            
            try:
                tag_ts = float(line)
                tags.append(tag_ts)
                
            except ValueError:
                try:
                    tag_dt = datetime.strptime(line, "%Y-%m-%d %H:%M:%S")
                    tag_ts = tag_dt.timestamp()
                    tags.append(tag_ts)
                    
                except ValueError:
                    try:
                        tag_dt = datetime.fromisoformat(line.replace('T', ' '))
                        tag_ts = tag_dt.timestamp()
                        tags.append(tag_ts)
                        
                    except ValueError:
                        print(f"Línea {line_num} en tags.csv no reconocida: '{line}'")
                        continue
    
    return tags

def _parse_tag_value(raw_value):
    """Parsea un tag que puede ser numérico o fecha en texto."""
    raw_value = raw_value.strip()
    if not raw_value:
        return None
    try:
        return float(raw_value)
    except ValueError:
        try:
            return datetime.strptime(raw_value, "%Y-%m-%d %H:%M:%S").timestamp()
        except ValueError:
            raise ValueError(f"Formato de tag no soportado: {raw_value}")
        
def segment_signal_by_tags(signal_time, signal_values, tags, window_size=60):
    """ Segmenta una señal en ventanas de tamaño fijo entre tags consecutivos.
    """
    
    segments = []

    signal_time = np.asarray(signal_time, dtype=float)
    time_offset = signal_time[0] if len(signal_time) > 0 else 0.0

    if time_offset > 1_000_000_000:
        signal_time_rel = signal_time - time_offset
    else:
        signal_time_rel = signal_time
        time_offset = 0.0

    tags_array = np.asarray(tags, dtype=float)
    if tags_array.size == 0:
        return segments

    if np.nanmin(tags_array) > 1_000_000_000:
        tags_rel = tags_array - time_offset
    else:
        tags_rel = tags_array

    for i in range(len(tags_rel) - 1):
        phase_start = tags_rel[i]
        phase_end = tags_rel[i + 1]

        mask = (signal_time_rel >= phase_start) & (signal_time_rel < phase_end)
        phase_time = signal_time_rel[mask]
        phase_values = signal_values[mask]
        
        if len(phase_values) == 0:
            continue
        
        phase_duration = phase_end - phase_start
        n_windows = int(phase_duration // window_size)
        
        for w in range(n_windows):
            win_start = phase_start + w * window_size
            win_end = win_start + window_size

            win_mask = (phase_time >= win_start) & (phase_time < win_end)
            win_values = phase_values[win_mask]
            win_time = phase_time[win_mask]

            if len(win_values) > 10:
                segments.append({
                    'phase_index': i,
                    'window_index': w,
                    'start_time': win_start + time_offset,
                    'end_time': win_end + time_offset,
                    'start_time_rel': win_start,
                    'end_time_rel': win_end,
                    'time': win_time + time_offset,
                    'time_rel': win_time,
                    'values': win_values,
                    'n_samples': len(win_values)
                })
    
    return segments

def get_phase_label(condition, phase_index, subject_id):
    """ Mapea el índice de fase a una etiqueta según el protocolo experimental. """
    
    if condition == 'STRESS':
        if subject_id.startswith('f'):
            phases = {
                0: 'rest',
                1: 'stress',
                2: 'rest',
                3: 'stress',
                4: 'stress',
                5: 'rest'
            }
        else:
            phases = {
                0: 'rest',
                1: 'stress',
                2: 'rest',
                3: 'stress',
                4: 'rest',
                5: 'stress',
                6: 'stress'
            }
        return phases.get(phase_index, 'unknown')
    
    elif condition == 'AEROBIC':
        return 'rest' if phase_index == 0 else 'aerobic'
    
    elif condition == 'ANAEROBIC':
        if phase_index == 0:
            return 'rest'
        elif phase_index % 2 == 1:
            return 'anaerobic'
        else:
            return 'rest'
    
    return 'unknown'

def load_subject_signals(condition, subject_id, wearable_dir):
    """Carga todas las señales y tags de un sujeto específico desde wearable_dir"""
    subject_path = os.path.join(wearable_dir, condition, subject_id)
    if not os.path.exists(subject_path):
        raise FileNotFoundError(f"Sujeto {subject_id} no encontrado en {condition}")
    
    subject_signals = {}
    
    for sensor_name, sensor_file in [('EDA', 'EDA.csv'), ('BVP', 'BVP.csv'), 
                                       ('TEMP', 'TEMP.csv'), ('ACC', 'ACC.csv'), ('HR', 'HR.csv')]:
        sensor_path = os.path.join(subject_path, sensor_file)
        if os.path.exists(sensor_path):
            subject_signals[sensor_name] = load_signal(sensor_path)
    
    tags_path = os.path.join(subject_path, "tags.csv")
    if os.path.exists(tags_path):
        with open(tags_path, 'r') as f:
            tags = [_parse_tag_value(line) for line in f.readlines() if line.strip()]
        subject_signals['tags'] = tags
    
    if not subject_signals:
        raise ValueError(f"No se encontraron señales para {condition}/{subject_id}")
    
    return subject_signals

def optimize_hyperparameters_per_condition(df_condition, condition_name):
    """
    Optimiza hiperparámetros para una condición específica usando subset de datos
    """    
    feature_cols = [col for col in df_condition.columns 
                   if col not in ['subject_id', 'condition', 'label']]
    
    X = df_condition[feature_cols].values
    y = df_condition['label'].values
    subjects = df_condition['subject_id'].values
    
    unique_subjects = np.unique(subjects)
    n_subjects_train = int(len(unique_subjects) * 0.7)
    subjects_train = np.random.choice(unique_subjects, n_subjects_train, replace=False)
    
    mask_train = np.isin(subjects, subjects_train)
    X_opt = X[mask_train]
    y_opt = y[mask_train]
    
    print(f"   Dataset optimización: {X_opt.shape[0]} muestras de {n_subjects_train} sujetos")
    print(f"   Distribución: {dict(zip(*np.unique(y_opt, return_counts=True)))}")
    
    
    scaler = StandardScaler()
    X_opt_scaled = scaler.fit_transform(X_opt)
    
    min_samples = min(pd.Series(y_opt).value_counts())
    if min_samples < 50:
        k_neighbors = min(5, min_samples - 1) if min_samples > 1 else 1
        if k_neighbors > 0:
            try:
                smote = BorderlineSMOTE(
                    sampling_strategy='auto',
                    k_neighbors=k_neighbors,
                    random_state=42
                )
                X_opt_scaled, y_opt = smote.fit_resample(X_opt_scaled, y_opt)
                print(f"   Después de SMOTE: {X_opt_scaled.shape[0]} muestras")
            except Exception as e:
                print(f" SMOTE falló: {e}")
    
    param_distributions = {
        'n_estimators': randint(100, 300),
        'max_depth': [10, 15, 20, 25, None],
        'min_samples_split': randint(5, 25),
        'min_samples_leaf': randint(5, 15),
        'max_features': ['sqrt', 'log2'],
        'bootstrap': [True, False]
    }
    
    print(f"\nRandomizedSearchCV:")
    print(f"      - 30 iteraciones (balance velocidad/calidad)")
    print(f"      - 3-fold StratifiedKFold CV")
    print(f"      - Métrica: accuracy")
    
    rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)
    random_search = RandomizedSearchCV(
        estimator=rf_base,
        param_distributions=param_distributions,
        n_iter=30,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        scoring='accuracy',
        n_jobs=-1,
        random_state=42,
        verbose=0
    )
    
    random_search.fit(X_opt_scaled, y_opt)
    
    print(f"      Best CV score: {random_search.best_score_:.4f} ({random_search.best_score_*100:.1f}%)")
    print(f"\nMejores hiperparámetros:")
    for param, value in sorted(random_search.best_params_.items()):
        print(f"      {param}: {value}")
    
    return random_search.best_params_

def train_loso_model(X, y, groups, best_params=None, use_smote=True, use_ensemble=False):
    """
    Leave-One-Subject-Out cross-validation con hiperparámetros optimizados

    """
    logo = LeaveOneGroupOut()
    n_folds = logo.get_n_splits(groups=groups)
    
    all_predictions = []
    all_true_labels = []
    fold_accuracies = []
    
    if best_params is None:
        rf_params = {
            'n_estimators': 200,
            'max_depth': 10,
            'min_samples_split': 20,
            'min_samples_leaf': 10,
            'max_features': 'sqrt',
            'random_state': 42,
            'n_jobs': -1
        }
        print(f"Usando hiperparámetros conservadores por defecto")
    else:
        rf_params = {
            'n_estimators': best_params.get('n_estimators', 200),
            'max_depth': best_params.get('max_depth', 10),
            'min_samples_split': best_params.get('min_samples_split', 20),
            'min_samples_leaf': best_params.get('min_samples_leaf', 10),
            'max_features': best_params.get('max_features', 'sqrt'),
            'bootstrap': best_params.get('bootstrap', True),
            'random_state': 42,
            'n_jobs': -1
        }
        print(f"Usando hiperparámetros optimizados:")
        print(f"      n_estimators={rf_params['n_estimators']}, max_depth={rf_params['max_depth']}, "
              f"min_samples_split={rf_params['min_samples_split']}, bootstrap={rf_params['bootstrap']}")
    
    print(f"   Entrenando {n_folds} folds (uno por sujeto)...")
    
    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        if use_smote and len(np.unique(y_train)) > 1:
            min_samples = min(pd.Series(y_train).value_counts())
            k_neighbors = min(5, min_samples - 1) if min_samples > 1 else 1
            
            if k_neighbors > 0:
                try:
                    smote = BorderlineSMOTE(
                        sampling_strategy='auto',
                        k_neighbors=k_neighbors,
                        random_state=42
                    )
                    X_train, y_train = smote.fit_resample(X_train, y_train)
                except Exception:
                    pass  
        
        if use_ensemble and XGBOOST_AVAILABLE:
            rf_model = RandomForestClassifier(**rf_params)
            
            xgb_model = XGBClassifier(
                n_estimators=rf_params['n_estimators'],
                max_depth=8,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbosity=0
            )
            
            model = VotingClassifier(
                estimators=[('rf', rf_model), ('xgb', xgb_model)],
                voting='soft'
            )
        else:
            model = RandomForestClassifier(**rf_params)
        
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        
        all_predictions.extend(y_pred)
        all_true_labels.extend(y_test)
        
        fold_acc = accuracy_score(y_test, y_pred)
        fold_accuracies.append(fold_acc)
        
        if fold_idx % 5 == 0:
            print(f"   Fold {fold_idx}/{n_folds} completado")
    
    overall_accuracy = accuracy_score(all_true_labels, all_predictions)
    
    return {
        'predictions': np.array(all_predictions),
        'true_labels': np.array(all_true_labels),
        'overall_accuracy': overall_accuracy,
        'fold_accuracies': fold_accuracies,
        'mean_fold_accuracy': np.mean(fold_accuracies),
        'std_fold_accuracy': np.std(fold_accuracies)
    }

def train_loso_multiclass(X, y, groups, use_smote=True):
    """LOSO con 7 clases"""
    logo = LeaveOneGroupOut()
    n_folds = logo.get_n_splits(groups=groups)
    
    all_predictions = []
    all_true_labels = []
    fold_accuracies = []
    
    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        if use_smote and len(np.unique(y_train)) > 1:
            try:
                min_samples = min(pd.Series(y_train).value_counts())
                k_neighbors = min(3, min_samples - 1) if min_samples > 1 else 1
                
                if k_neighbors > 0:
                    smote = BorderlineSMOTE(
                        sampling_strategy='auto',
                        k_neighbors=k_neighbors,
                        random_state=42
                    )
                    X_train, y_train = smote.fit_resample(X_train, y_train)
            except Exception:
                pass
        
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        all_predictions.extend(y_pred)
        all_true_labels.extend(y_test)
        
        fold_acc = accuracy_score(y_test, y_pred)
        fold_accuracies.append(fold_acc)
        
        if fold_idx % 10 == 0:
            print(f"  Fold {fold_idx}/{n_folds} completado")
    
    overall_acc = accuracy_score(all_true_labels, all_predictions)
    
    return {
        'predictions': np.array(all_predictions),
        'true_labels': np.array(all_true_labels),
        'accuracy': overall_acc,
        'fold_accuracies': fold_accuracies
    }