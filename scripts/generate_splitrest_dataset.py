"""
Genera dataset con etiquetas 'rest' divididas por condición experimental.
"""

import pandas as pd
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

def get_phase_label_splitrest(condition, phase_index, subject_id):
    """
    Versión modificada de get_phase_label que divide 'rest' por condición.
    """
    if condition == 'STRESS':
        if subject_id.startswith('f'):
            phases = {
                0: 'rest_stress',
                1: 'stress',
                2: 'rest_stress',
                3: 'stress',
                4: 'stress',
                5: 'rest_stress'
            }
        else:
            phases = {
                0: 'rest_stress',
                1: 'stress',
                2: 'rest_stress',
                3: 'stress',
                4: 'rest_stress',
                5: 'stress',
                6: 'stress'
            }
        return phases.get(phase_index, 'unknown')
    
    elif condition == 'AEROBIC':
        return 'rest_aerobic' if phase_index == 0 else 'aerobic'
    
    elif condition == 'ANAEROBIC':
        if phase_index == 0:
            return 'rest_anaerobic'
        elif phase_index % 2 == 1:
            return 'anaerobic'
        else:
            return 'rest_anaerobic'
    
    return 'unknown'


def main():
    metadata_path = REPO_ROOT / "data" / "segments_metadata.csv"
    features_path = REPO_ROOT / "data" / "dataset_features_advanced.csv"
    output_path = REPO_ROOT / "data" / "dataset_features_splitrest.csv"
    
    if not metadata_path.exists():
        print(f"No se encontró {metadata_path}")
        return
    if not features_path.exists():
        print(f"No se encontró {features_path}")
        return
    
    print(f"\nCargando {metadata_path.name}...")
    metadata = pd.read_csv(metadata_path)
    
    print(f"Cargando {features_path.name}...")
    features = pd.read_csv(features_path)
    
    if len(metadata) != len(features):
        print(f"Error: metadata ({len(metadata)} filas) y features ({len(features)} filas) no coinciden")
        return
    
    id_cols = ["subject_id", "condition", "label"]
    if not features[id_cols].equals(metadata[id_cols]):
        print("Error: Las filas de metadata y features no están alineadas")
        return
    
    print(f"Datasets cargados: {len(features)} muestras")
    
    features['label_original'] = features['label'].copy()
    
    print("\nGenerando labels con rest dividido...")
    
    features['label'] = features.apply(
        lambda row: get_phase_label_splitrest(
            row['condition'],
            metadata.loc[row.name, 'phase_index'],
            row['subject_id']
        ),
        axis=1
    )
    
    print("\nDistribución de clases (8 clases con rest dividido):")
    label_counts = features['label'].value_counts().sort_index()
    for label, count in label_counts.items():
        pct = 100 * count / len(features)
        print(f"  {label:18s}: {count:5d} samples ({pct:5.1f}%)")
    
    print(f"\nGuardando dataset en {output_path.name}...")
    features_to_save = features.drop(columns=['label_original'])
    features_to_save.to_csv(output_path, index=False)
    
    print(f"Dataset guardado exitosamente")
    print(f"   Archivo: {output_path}")
    print(f"   Tamaño: {output_path.stat().st_size / 1024:.1f} KB")
    
    print("RESULTADO:")
    print(f"Dataset generado con 8 clases:")
    print(f"   - aerobic, anaerobic, stress")
    print(f"   - rest_aerobic, rest_anaerobic, rest_stress")
    print(f"   - unknown")
    print(f"\nArchivo: {output_path}")
    print(f"Total clases: {features['label'].nunique()}")
    print(f"Total muestras: {len(features)}")

if __name__ == "__main__":
    main()
