import os
import numpy as np
import pandas as pd
from scipy.signal import welch, convolve, windows
from scipy.fftpack import dct
from scipy.stats import entropy
from pathlib import Path
from scipy.signal import butter, filtfilt

def decompose_eda_tonic_phasic(eda_values, fs=4, cutoff=0.05):
    """ Descompone la señal EDA en componentes tónica y fásica usando un filtro pasa bajos."""
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(1, normal_cutoff, btype='low', analog=False)
    tonic = filtfilt(b, a, eda_values)
    phasic = eda_values - tonic
    return tonic, phasic

def cortar_segmento(df, start, end):
    """ Corta el DataFrame df entre los tiempos start y end, y devuelve los valores de la columna 'val'."""
    
    return df[(df["time"] >= start) & (df["time"] <= end)]["val"].values


def fft_features(x, fs):
    """ Calcula características FFT de la señal x con frecuencia de muestreo fs."""
    
    if len(x) < fs:
        return {k: np.nan for k in ["fft_dom", "fft_energy", "fft_centroid", "fft_entropy"]}
    
    freqs, psd = welch(x, fs)
    
    dom = freqs[np.argmax(psd)]
    energy = np.sum(psd)
    centroid = np.sum(freqs * psd) / np.sum(psd)
    P = psd / np.sum(psd)
    spec_entropy = entropy(P)
    
    return {
        "fft_dom": dom,
        "fft_energy": energy,
        "fft_centroid": centroid,
        "fft_entropy": spec_entropy
    }

def conv_features(x):
    """ Calcula características de convolución de la señal x."""
    
    if len(x) < 10:
        return {k: np.nan for k in ["conv_d1", "conv_d2", "conv_gauss"]}

    d1 = np.array([1, -1])
    d2 = np.array([1, -2, 1])
    g = windows.gaussian(51, std=7)

    c1 = convolve(x, d1, mode="same")
    c2 = convolve(x, d2, mode="same")
    cg = convolve(x, g, mode="same")

    return {
        "conv_d1": np.sum(c1**2),
        "conv_d2": np.sum(c2**2),
        "conv_gauss": np.sum(cg**2)
    }

def lct_features(x):
    """ Calcula características LCT (DCT) de la señal x."""
    
    if len(x) < 10:
        return {k: np.nan for k in ["lct_mean", "lct_std", "lct_energy"]}

    c = np.abs(dct(x, norm='ortho'))
    return {
        "lct_mean": np.mean(c),
        "lct_std": np.std(c),
        "lct_energy": np.sum(c**2)
    }

def cargar_senales_sujeto(condition, subject_id):
    """Carga todas las señales de un sujeto específico"""

    BASE_DIR = Path(".." ).resolve()
    DATA_DIR = BASE_DIR / "data"

    env_override = os.environ.get("WEARABLE_DATASET_DIR")
    if env_override:
        dataset_root = Path(env_override).expanduser().resolve()
    else:
        direct_path = DATA_DIR / "Wearable_Dataset"
        if direct_path.is_dir():
            dataset_root = direct_path
        else:
            nested_options = list(DATA_DIR.glob("wearable-device-dataset-*/Wearable_Dataset"))
            dataset_root = nested_options[0] if nested_options else None

    sujeto_dir = dataset_root / condition / subject_id
    
    if not sujeto_dir.is_dir():
        print(f"No existe el directorio para {condition}/{subject_id} en {dataset_root}")
        return None
    
    try:
        eda_path = sujeto_dir / "EDA.csv"
        eda_raw = pd.read_csv(eda_path, header=None)
        eda_start = pd.to_datetime(eda_raw.iloc[0,0]).timestamp()
        eda_freq = float(str(eda_raw.iloc[1,0]).strip())
        eda_signal = eda_raw.iloc[2:,0].astype(float).values
        eda_time = eda_start + np.arange(len(eda_signal)) / eda_freq
        EDA = pd.DataFrame({"time": eda_time, "val": eda_signal})
        
        bvp_path = sujeto_dir / "BVP.csv"
        bvp_raw = pd.read_csv(bvp_path, header=None)
        bvp_start = pd.to_datetime(bvp_raw.iloc[0,0]).timestamp()
        bvp_freq = float(str(bvp_raw.iloc[1,0]).strip())
        bvp_signal = bvp_raw.iloc[2:,0].astype(float).values
        bvp_time = bvp_start + np.arange(len(bvp_signal)) / bvp_freq
        BVP = pd.DataFrame({"time": bvp_time, "val": bvp_signal})
        
        temp_path = sujeto_dir / "TEMP.csv"
        temp_raw = pd.read_csv(temp_path, header=None)
        temp_start = pd.to_datetime(temp_raw.iloc[0,0]).timestamp()
        temp_freq = float(str(temp_raw.iloc[1,0]).strip())
        temp_signal = temp_raw.iloc[2:,0].astype(float).values
        temp_time = temp_start + np.arange(len(temp_signal)) / temp_freq
        TEMP = pd.DataFrame({"time": temp_time, "val": temp_signal})
        
        acc_path = sujeto_dir / "ACC.csv"
        acc_raw = pd.read_csv(acc_path, header=None)
        acc_start = pd.to_datetime(acc_raw.iloc[0,0]).timestamp()
        acc_freq = float(str(acc_raw.iloc[1,0]).strip())
        acc_vals = acc_raw.iloc[2:].astype(float).values
        acc_mag = np.sqrt(acc_vals[:,0]**2 + acc_vals[:,1]**2 + acc_vals[:,2]**2)
        acc_time = acc_start + np.arange(len(acc_mag)) / acc_freq
        ACC = pd.DataFrame({"time": acc_time, "val": acc_mag})
        
        tags_path = sujeto_dir / "tags.csv"
        tags_raw = pd.read_csv(tags_path, header=None)
        tags_unix = pd.to_datetime(tags_raw.iloc[:,0]).astype(int) / 1e9
        tags = tags_unix.values
        
        return {
            'EDA': EDA, 'BVP': BVP, 'TEMP': TEMP, 'ACC': ACC,
            'tags': tags,
            'eda_freq': eda_freq, 'bvp_freq': bvp_freq, 
            'temp_freq': temp_freq, 'acc_freq': acc_freq
        }
    except Exception as e:
        print(f"Error cargando {condition}/{subject_id}: {e}")
        return None
    
def generar_segmentos_ventana(tags, window_size=60, overlap=0):
    """Genera segmentos con ventanas deslizantes entre tags consecutivos"""

    segmentos = []
    step = window_size - overlap
    
    for i in range(len(tags) - 1):
        start_phase = tags[i]
        end_phase = tags[i + 1]
        duration = end_phase - start_phase
        
        n_windows = int((duration - window_size) / step) + 1
        
        for w in range(n_windows):
            start = start_phase + w * step
            end = start + window_size
            
            if end <= end_phase:
                segmentos.append({
                    'phase_index': i,
                    'window_index': w,
                    'start_time': start,
                    'end_time': end
                })
    
    return segmentos


def resample_signal(time_array, signal_array, target_freq):
    """
    Resamplea una señal a una frecuencia objetivo.
    """
    if len(time_array) < 2:
        return time_array, signal_array
    
    t_start = time_array[0]
    t_end = time_array[-1]
    duration = t_end - t_start
    n_samples = int(duration * target_freq)
    
    new_time = np.linspace(t_start, t_end, n_samples)
    
    new_signal = np.interp(new_time, time_array, signal_array)
    
    return new_time, new_signal


def cargar_senales_sujeto_alineadas(condition, subject_id, target_freq=16.0):
    """
    Carga todas las señales de un sujeto y las alinea temporalmente.
    """
    data = cargar_senales_sujeto(condition, subject_id)
    if data is None:
        return None
    
    t_start = max(
        data['EDA']['time'].iloc[0],
        data['BVP']['time'].iloc[0],
        data['TEMP']['time'].iloc[0],
        data['ACC']['time'].iloc[0]
    )
    
    t_end = min(
        data['EDA']['time'].iloc[-1],
        data['BVP']['time'].iloc[-1],
        data['TEMP']['time'].iloc[-1],
        data['ACC']['time'].iloc[-1]
    )
    
    eda_time, eda_signal = resample_signal(
        data['EDA']['time'].values,
        data['EDA']['val'].values,
        target_freq
    )
    
    bvp_time, bvp_signal = resample_signal(
        data['BVP']['time'].values,
        data['BVP']['val'].values,
        target_freq
    )
    
    temp_time, temp_signal = resample_signal(
        data['TEMP']['time'].values,
        data['TEMP']['val'].values,
        target_freq
    )
    
    acc_time, acc_signal = resample_signal(
        data['ACC']['time'].values,
        data['ACC']['val'].values,
        target_freq
    )
    
    def align_to_range(time_arr, signal_arr, t_start, t_end):
        """ Alinea una señal al rango [t_start, t_end]."""
        mask = (time_arr >= t_start) & (time_arr <= t_end)
        return time_arr[mask], signal_arr[mask]
    
    eda_time, eda_signal = align_to_range(eda_time, eda_signal, t_start, t_end)
    bvp_time, bvp_signal = align_to_range(bvp_time, bvp_signal, t_start, t_end)
    temp_time, temp_signal = align_to_range(temp_time, temp_signal, t_start, t_end)
    acc_time, acc_signal = align_to_range(acc_time, acc_signal, t_start, t_end)
    
    # Normalizar todos los arrays a la misma longitud (tomar el mínimo)
    min_len = min(len(eda_time), len(bvp_time), len(temp_time), len(acc_time))
    
    eda_time = eda_time[:min_len]
    eda_signal = eda_signal[:min_len]
    bvp_time = bvp_time[:min_len]
    bvp_signal = bvp_signal[:min_len]
    temp_time = temp_time[:min_len]
    temp_signal = temp_signal[:min_len]
    acc_time = acc_time[:min_len]
    acc_signal = acc_signal[:min_len]
    
    return {
        'EDA_aligned': pd.DataFrame({"time": eda_time, "val": eda_signal}),
        'BVP_aligned': pd.DataFrame({"time": bvp_time, "val": bvp_signal}),
        'TEMP_aligned': pd.DataFrame({"time": temp_time, "val": temp_signal}),
        'ACC_aligned': pd.DataFrame({"time": acc_time, "val": acc_signal}),
        'tags': data['tags'],
        'target_freq': target_freq,
        'aligned_duration': t_end - t_start,
        'n_samples': min_len,
        'time_offset': t_start
    }


def calculate_missing_pct(signal_array):
    """
    Calcula el porcentaje de datos faltantes en una señal.
    """
    if len(signal_array) == 0:
        return 100.0
    
    missing_mask = np.isnan(signal_array) | np.isinf(signal_array)
    n_missing = np.sum(missing_mask)
    
    return (n_missing / len(signal_array)) * 100.0


def impute_signal(signal_array, method='linear', max_gap_samples=None):
    """
    Imputa valores faltantes en una señal.
    """
    signal = signal_array.copy()
    
    nan_mask = np.isnan(signal) | np.isinf(signal)
    
    if not np.any(nan_mask):
        return signal, {
            'n_gaps': 0,
            'max_gap_size': 0,
            'total_imputed': 0,
            'method': method
        }
    
    gap_starts = []
    gap_sizes = []
    in_gap = False
    gap_start = 0
    
    for i, is_nan in enumerate(nan_mask):
        if is_nan and not in_gap:
            gap_start = i
            in_gap = True
        elif not is_nan and in_gap:
            gap_starts.append(gap_start)
            gap_sizes.append(i - gap_start)
            in_gap = False
    
    if in_gap:
        gap_starts.append(gap_start)
        gap_sizes.append(len(signal) - gap_start)
    
    n_gaps = len(gap_starts)
    max_gap = max(gap_sizes) if gap_sizes else 0
    
    if method == 'linear':
        valid_indices = np.where(~nan_mask)[0]
        if len(valid_indices) > 1:
            signal = np.interp(
                np.arange(len(signal)),
                valid_indices,
                signal[valid_indices]
            )
    
    elif method == 'forward':
        last_valid = None
        for i in range(len(signal)):
            if not nan_mask[i]:
                last_valid = signal[i]
            elif last_valid is not None:
                signal[i] = last_valid
    
    elif method == 'backward':
        next_valid = None
        for i in range(len(signal) - 1, -1, -1):
            if not nan_mask[i]:
                next_valid = signal[i]
            elif next_valid is not None:
                signal[i] = next_valid
    
    elif method == 'mean':
        mean_val = np.nanmean(signal)
        signal[nan_mask] = mean_val
    
    if max_gap_samples is not None:
        for start, size in zip(gap_starts, gap_sizes):
            if size > max_gap_samples:
                signal[start:start+size] = np.nan
    
    total_imputed = np.sum(nan_mask) - np.sum(np.isnan(signal))
    
    return signal, {
        'n_gaps': n_gaps,
        'max_gap_size': max_gap,
        'total_imputed': int(total_imputed),
        'method': method
    }