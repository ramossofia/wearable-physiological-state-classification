import numpy as np
from scipy.signal import welch, find_peaks

def calculate_signal_quality_metrics(values, fs, sensor_name):
    """
    Calcula métricas de calidad para una señal.
    """
    metrics = {}
    
    epsilon = 1e-6
    zero_mask = np.abs(values) < epsilon
    metrics['zero_pct'] = (zero_mask.sum() / len(values)) * 100

    window_size = max(int(5 * fs), 10)
    n_windows = len(values) // window_size
    
    constant_windows = 0
    variance_threshold = 1e-4 

    for i in range(n_windows):
        window = values[i * window_size : (i + 1) * window_size]
        if np.var(window) < variance_threshold:
            constant_windows += 1
    
    metrics['constant_pct'] = (constant_windows / n_windows * 100) if n_windows > 0 else 0
    
    diffs = np.diff(values)
    std_diffs = np.std(diffs)
    
    jump_threshold = 3 * std_diffs
    jump_mask = np.abs(diffs) > jump_threshold
    metrics['jump_count'] = jump_mask.sum()
    
    try:
        freqs, psd = welch(values, fs=fs, nperseg=min(256, len(values)))
        
        if sensor_name in ['EDA', 'TEMP']:
            signal_band = (freqs >= 0) & (freqs < 0.5)
            noise_band = (freqs >= 0.5) & (freqs < 2)
        elif sensor_name == 'BVP':
            signal_band = (freqs >= 0.5) & (freqs < 3)
            noise_band = (freqs >= 3) & (freqs < 10)
        elif sensor_name == 'HR':
            signal_band = (freqs >= 0.5) & (freqs < 2.5)
            noise_band = (freqs >= 2.5) & (freqs < 5)
        elif sensor_name == 'ACC':
            signal_band = (freqs >= 0) & (freqs < 5)
            noise_band = (freqs >= 5) & (freqs < 15)
        else:
            signal_band = (freqs >= 0) & (freqs < 2)
            noise_band = (freqs >= 2) & (freqs < 10)
        
        signal_power = np.sum(psd[signal_band])
        noise_power = np.sum(psd[noise_band])
        
        if noise_power > 0:
            snr = signal_power / noise_power
            metrics['snr_db'] = 10 * np.log10(snr)
        else:
            metrics['snr_db'] = 50.0
    
    except:
        metrics['snr_db'] = np.nan
    
    if sensor_name in ['HR', 'BVP']:
        try:
            if sensor_name == 'BVP':
                min_distance = int(fs * 60 / 200)
                peaks, _ = find_peaks(values, distance=min_distance, prominence=np.std(values) * 0.5)
            else:
                valid_hr = values[values > 40]
                peaks = len(valid_hr)
            
            duration_min = len(values) / fs / 60
            metrics['peak_rate'] = len(peaks) / duration_min if duration_min > 0 else 0
        except:
            metrics['peak_rate'] = np.nan
    else:
        metrics['peak_rate'] = np.nan
    
    return metrics


def assign_quality_flag(metrics, sensor_name):
    """
    Asigna flag de calidad basado en las métricas.
    """
    reasons = []
    
    if metrics['zero_pct'] > 10:
        return 'drop', f"Exceso de ceros: {metrics['zero_pct']:.1f}%"
    
    if metrics['snr_db'] < 10:
        return 'drop', f"SNR muy bajo: {metrics['snr_db']:.1f} dB"
    
    if metrics['constant_pct'] > 50:
        return 'drop', f"Señal mayormente constante: {metrics['constant_pct']:.1f}%"
    
    if sensor_name in ['HR', 'BVP'] and not np.isnan(metrics['peak_rate']):
        if metrics['peak_rate'] < 30 or metrics['peak_rate'] > 220:
            return 'drop', f"Peak rate fisiológicamente inválido: {metrics['peak_rate']:.0f} bpm"
    
    if metrics['zero_pct'] > 1:
        reasons.append(f"Ceros: {metrics['zero_pct']:.1f}%")
    
    if 10 <= metrics['snr_db'] < 20:
        reasons.append(f"SNR bajo: {metrics['snr_db']:.1f} dB")
    
    if metrics['jump_count'] > 10:
        reasons.append(f"Artefactos: {metrics['jump_count']} saltos")
    
    if metrics['constant_pct'] > 20:
        reasons.append(f"Señal parcialmente constante: {metrics['constant_pct']:.1f}%")
    
    if reasons:
        return 'poor', '; '.join(reasons)
    
    return 'good', 'Señal de buena calidad'