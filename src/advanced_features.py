"""
Advanced Feature Engineering para Wearable Data
================================================

Features adicionales que mejoran la clasificación:
- HRV (Heart Rate Variability): RMSSD, pNN50, SDNN
- Ratios entre señales: EDA/BVP, ACC/BVP
- Features de tendencia: delta, aceleración
- Features de complejidad: aproximate entropy
"""

import numpy as np
from scipy.stats import skew, kurtosis


def hrv_features(bvp_signal, fs=64):
    """
    Calcula features de Heart Rate Variability (HRV) desde señal BVP
    
    HRV es un indicador clave de:
    - Estrés psicológico
    - Actividad del sistema nervioso autónomo
    - Estado de relajación vs alerta
    
    Parameters:
    -----------
    bvp_signal : array
        Señal de Blood Volume Pulse (BVP)
    fs : int
        Frecuencia de muestreo (default 64Hz)
    
    Returns:
    --------
    dict con features:
        - hrv_rmssd: Root Mean Square of Successive Differences
        - hrv_sdnn: Standard Deviation of NN intervals
        - hrv_pnn50: Percentage of NN intervals > 50ms
        - hrv_mean_hr: Heart rate promedio
        - hrv_std_hr: Desviación estándar del HR
    """
    
    if len(bvp_signal) < fs * 2:  # Mínimo 2 segundos
        return {
            'hrv_rmssd': np.nan,
            'hrv_sdnn': np.nan,
            'hrv_pnn50': np.nan,
            'hrv_mean_hr': np.nan,
            'hrv_std_hr': np.nan
        }
    
    try:
        # Detectar picos (simplificado: buscar máximos locales)
        peaks = detect_peaks(bvp_signal, distance=int(0.4 * fs))  # Min 150 BPM
        
        if len(peaks) < 3:
            return {
                'hrv_rmssd': np.nan,
                'hrv_sdnn': np.nan,
                'hrv_pnn50': np.nan,
                'hrv_mean_hr': np.nan,
                'hrv_std_hr': np.nan
            }
        
        # Calcular intervalos RR (en milisegundos)
        rr_intervals = np.diff(peaks) / fs * 1000
        
        # Filtrar outliers (RR entre 300ms y 2000ms = 30-200 BPM)
        valid_rr = rr_intervals[(rr_intervals > 300) & (rr_intervals < 2000)]
        
        if len(valid_rr) < 2:
            return {
                'hrv_rmssd': np.nan,
                'hrv_sdnn': np.nan,
                'hrv_pnn50': np.nan,
                'hrv_mean_hr': np.nan,
                'hrv_std_hr': np.nan
            }
        
        # 1. RMSSD: Root Mean Square of Successive Differences
        #    Alta variabilidad = buena salud cardiovascular
        successive_diffs = np.diff(valid_rr)
        rmssd = np.sqrt(np.mean(successive_diffs ** 2))
        
        # 2. SDNN: Standard Deviation of NN intervals
        #    Variabilidad total del ritmo cardíaco
        sdnn = np.std(valid_rr)
        
        # 3. pNN50: Percentage of intervals > 50ms difference
        #    Indicador de actividad parasimpática (relajación)
        nn50 = np.sum(np.abs(successive_diffs) > 50)
        pnn50 = (nn50 / len(successive_diffs)) * 100 if len(successive_diffs) > 0 else 0
        
        # 4. Heart Rate promedio y std
        heart_rates = 60000 / valid_rr  # BPM
        mean_hr = np.mean(heart_rates)
        std_hr = np.std(heart_rates)
        
        return {
            'hrv_rmssd': rmssd,
            'hrv_sdnn': sdnn,
            'hrv_pnn50': pnn50,
            'hrv_mean_hr': mean_hr,
            'hrv_std_hr': std_hr
        }
        
    except Exception as e:
        return {
            'hrv_rmssd': np.nan,
            'hrv_sdnn': np.nan,
            'hrv_pnn50': np.nan,
            'hrv_mean_hr': np.nan,
            'hrv_std_hr': np.nan
        }


def detect_peaks(signal, distance=20):
    """
    Detecta picos en la señal
    
    Parameters:
    -----------
    signal : array
        Señal de entrada
    distance : int
        Distancia mínima entre picos
    """
    peaks = []
    for i in range(distance, len(signal) - distance):
        # Un pico es un máximo local
        if signal[i] > signal[i-distance:i].max() and signal[i] > signal[i+1:i+distance+1].max():
            peaks.append(i)
    return np.array(peaks)


def ratio_features(eda_signal, bvp_signal, acc_signal):
    """
    Calcula ratios entre señales
    
    Los ratios capturan relaciones entre señales fisiológicas:
    - EDA/BVP: Relación entre conductancia de piel y ritmo cardíaco
    - ACC/BVP: Relación entre movimiento y ritmo cardíaco
    
    Parameters:
    -----------
    eda_signal : array
    bvp_signal : array
    acc_signal : array
    
    Returns:
    --------
    dict con features de ratios
    """
    
    if len(eda_signal) == 0 or len(bvp_signal) == 0 or len(acc_signal) == 0:
        return {
            'ratio_eda_bvp_mean': np.nan,
            'ratio_eda_bvp_std': np.nan,
            'ratio_acc_bvp_mean': np.nan,
            'ratio_acc_bvp_std': np.nan
        }
    
    try:
        # Normalizar para evitar divisiones por cero
        eda_norm = (eda_signal - np.mean(eda_signal)) / (np.std(eda_signal) + 1e-6)
        bvp_norm = (bvp_signal - np.mean(bvp_signal)) / (np.std(bvp_signal) + 1e-6)
        acc_norm = (acc_signal - np.mean(acc_signal)) / (np.std(acc_signal) + 1e-6)
        
        # Resample para tener la misma longitud (tomar mínimo)
        min_len = min(len(eda_norm), len(bvp_norm), len(acc_norm))
        eda_rs = eda_norm[:min_len]
        bvp_rs = bvp_norm[:min_len]
        acc_rs = acc_norm[:min_len]
        
        # Calcular ratios
        ratio_eda_bvp = eda_rs / (np.abs(bvp_rs) + 1e-6)
        ratio_acc_bvp = acc_rs / (np.abs(bvp_rs) + 1e-6)
        
        return {
            'ratio_eda_bvp_mean': np.mean(ratio_eda_bvp),
            'ratio_eda_bvp_std': np.std(ratio_eda_bvp),
            'ratio_acc_bvp_mean': np.mean(ratio_acc_bvp),
            'ratio_acc_bvp_std': np.std(ratio_acc_bvp)
        }
        
    except Exception as e:
        return {
            'ratio_eda_bvp_mean': np.nan,
            'ratio_eda_bvp_std': np.nan,
            'ratio_acc_bvp_mean': np.nan,
            'ratio_acc_bvp_std': np.nan
        }


def trend_features(signal):
    """
    Calcula features de tendencia temporal
    
    Features:
    - delta: Cambio total (último - primer valor)
    - slope: Pendiente de regresión lineal
    - acceleration: Cambio en la velocidad de cambio
    
    Parameters:
    -----------
    signal : array
        Señal de entrada
    
    Returns:
    --------
    dict con features de tendencia
    """
    
    if len(signal) < 3:
        return {
            'trend_delta': np.nan,
            'trend_slope': np.nan,
            'trend_acceleration': np.nan
        }
    
    try:
        # Delta: cambio total
        delta = signal[-1] - signal[0]
        
        # Slope: pendiente de regresión lineal
        x = np.arange(len(signal))
        slope = np.polyfit(x, signal, 1)[0]
        
        # Acceleration: segunda derivada promedio
        first_deriv = np.diff(signal)
        second_deriv = np.diff(first_deriv)
        acceleration = np.mean(second_deriv)
        
        return {
            'trend_delta': delta,
            'trend_slope': slope,
            'trend_acceleration': acceleration
        }
        
    except Exception as e:
        return {
            'trend_delta': np.nan,
            'trend_slope': np.nan,
            'trend_acceleration': np.nan
        }


def statistical_features(signal):
    """
    Features estadísticos avanzados
    
    Parameters:
    -----------
    signal : array
        Señal de entrada
    
    Returns:
    --------
    dict con features estadísticos
    """
    
    if len(signal) < 4:
        return {
            'stat_skewness': np.nan,
            'stat_kurtosis': np.nan,
            'stat_percentile_25': np.nan,
            'stat_percentile_75': np.nan,
            'stat_iqr': np.nan
        }
    
    try:
        return {
            'stat_skewness': skew(signal),
            'stat_kurtosis': kurtosis(signal),
            'stat_percentile_25': np.percentile(signal, 25),
            'stat_percentile_75': np.percentile(signal, 75),
            'stat_iqr': np.percentile(signal, 75) - np.percentile(signal, 25)
        }
        
    except Exception as e:
        return {
            'stat_skewness': np.nan,
            'stat_kurtosis': np.nan,
            'stat_percentile_25': np.nan,
            'stat_percentile_75': np.nan,
            'stat_iqr': np.nan
        }


def extract_all_advanced_features(eda_signal, bvp_signal, temp_signal, acc_signal, 
                                   eda_fs=4, bvp_fs=64, temp_fs=4, acc_fs=32):
    """
    Extrae TODAS las features avanzadas de todas las señales
    
    Parameters:
    -----------
    eda_signal, bvp_signal, temp_signal, acc_signal : arrays
        Señales fisiológicas
    eda_fs, bvp_fs, temp_fs, acc_fs : int
        Frecuencias de muestreo
    
    Returns:
    --------
    dict con todas las features avanzadas (~30 features nuevas)
    """
    
    features = {}
    
    # 1. HRV desde BVP (5 features)
    hrv = hrv_features(bvp_signal, fs=bvp_fs)
    for k, v in hrv.items():
        features[f'BVP_{k}'] = v
    
    # 2. Ratios entre señales (4 features)
    ratios = ratio_features(eda_signal, bvp_signal, acc_signal)
    features.update(ratios)
    
    # 3. Tendencias por cada señal (3 features × 4 señales = 12 features)
    for signal, name in [(eda_signal, 'EDA'), (bvp_signal, 'BVP'), 
                          (temp_signal, 'TEMP'), (acc_signal, 'ACC')]:
        trends = trend_features(signal)
        for k, v in trends.items():
            features[f'{name}_{k}'] = v
    
    # 4. Estadísticos avanzados por señal (5 features × 4 señales = 20 features)
    for signal, name in [(eda_signal, 'EDA'), (bvp_signal, 'BVP'), 
                          (temp_signal, 'TEMP'), (acc_signal, 'ACC')]:
        stats = statistical_features(signal)
        for k, v in stats.items():
            features[f'{name}_{k}'] = v
    
    return features
