
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import os
import pandas as pd

from src.utils import load_subject_signals, get_phase_label

def plot_windowed_signals(condition, subject_id, wearable_dir, window_start_sec=60, window_duration_sec=90):
    """
    Visualiza ventanas de señales con regiones coloreadas por fase.
    """
    signals = load_subject_signals(condition, subject_id, wearable_dir)
    
    if 'EDA' in signals:
        time_ref = signals['EDA']['start_time']
    else:
        first_key = next(iter(signals))
        time_ref = signals[first_key]['start_time']
    
    fig, axes = plt.subplots(5, 1, figsize=(15, 10), sharex=True)
    
    phase_color_map = {
        'rest': ('#1b998b', 0.2),
        'stress': ('#d1495b', 0.2),
        'aerobic': ("#53e27e", 0.2),
        'anaerobic': ('#7b2cbf', 0.2),
        'unknown': ("#2573b7", 0.2),
        'end': ('#000000', 0.0)
    }
    
    window_end_sec = window_start_sec + window_duration_sec
    
    phase_regions = []
    if 'tags' in signals:
        tags = signals['tags']
        tags_are_relative = all(t < 1_000_000 for t in tags if t is not None)
        
        for idx in range(len(tags) - 1):
            phase_label = get_phase_label(condition, idx, subject_id)
            
            if tags_are_relative:
                phase_start = tags[idx]
                phase_end = tags[idx + 1]
            else:
                phase_start = (tags[idx] - time_ref)
                phase_end = (tags[idx + 1] - time_ref)
            
            if phase_end >= window_start_sec and phase_start <= window_end_sec:
                region_start = max(phase_start, window_start_sec)
                region_end = min(phase_end, window_end_sec)
                phase_regions.append({
                    'start': region_start,
                    'end': region_end,
                    'label': phase_label
                })
    
    if 'EDA' in signals:
        time_abs = signals['EDA']['time'] - time_ref
        mask = (time_abs >= window_start_sec) & (time_abs <= window_end_sec)
        axes[0].plot(time_abs[mask], signals['EDA']['values'][mask], 
                     linewidth=1.2, color='steelblue', label='EDA')
        axes[0].set_ylabel('EDA (μS)', fontweight='bold', fontsize=11)
        axes[0].set_title(f'Inspección Visual de Señales - {condition}/{subject_id} '
                          f'(ventana: {window_start_sec}s - {window_end_sec}s)',
                          fontsize=13, fontweight='bold', pad=15)
        axes[0].grid(alpha=0.3, linestyle='--')
    
    if 'BVP' in signals:
        time_abs = signals['BVP']['time'] - time_ref
        mask = (time_abs >= window_start_sec) & (time_abs <= window_end_sec)
        axes[1].plot(time_abs[mask], signals['BVP']['values'][mask],
                     linewidth=0.6, color='crimson', alpha=0.8, label='BVP')
        axes[1].set_ylabel('BVP', fontweight='bold', fontsize=11)
        axes[1].grid(alpha=0.3, linestyle='--')
    
    if 'TEMP' in signals:
        time_abs = signals['TEMP']['time'] - time_ref
        mask = (time_abs >= window_start_sec) & (time_abs <= window_end_sec)
        axes[2].plot(time_abs[mask], signals['TEMP']['values'][mask],
                     linewidth=1.2, color='darkorange', label='TEMP')
        axes[2].set_ylabel('Temp (°C)', fontweight='bold', fontsize=11)
        axes[2].grid(alpha=0.3, linestyle='--')
    
    if 'ACC' in signals:
        time_abs = signals['ACC']['time'] - time_ref
        mask = (time_abs >= window_start_sec) & (time_abs <= window_end_sec)
        acc_magnitude = np.sqrt(np.sum(signals['ACC']['values']**2, axis=1))
        axes[3].plot(time_abs[mask], acc_magnitude[mask],
                     linewidth=0.8, color='green', alpha=0.8, label='ACC Magnitude')
        axes[3].set_ylabel('ACC Mag', fontweight='bold', fontsize=11)
        axes[3].grid(alpha=0.3, linestyle='--')
    
    if 'HR' in signals:
        time_abs = signals['HR']['time'] - time_ref
        mask = (time_abs >= window_start_sec) & (time_abs <= window_end_sec)
        axes[4].plot(time_abs[mask], signals['HR']['values'][mask],
                     linewidth=1.2, color='purple', label='HR')
        axes[4].set_ylabel('HR (bpm)', fontweight='bold', fontsize=11)
        axes[4].set_xlabel('Tiempo desde inicio (segundos)', fontweight='bold', fontsize=11)
        axes[4].grid(alpha=0.3, linestyle='--')
    
    legend_phases = []
    for region in phase_regions:
        phase_label = region['label']
        color, alpha = phase_color_map.get(phase_label, phase_color_map['unknown'])
        
        for ax in axes:
            ax.axvspan(region['start'], region['end'], 
                      color=color, alpha=alpha, zorder=0)
        
        if phase_label not in legend_phases:
            legend_phases.append(phase_label)
    
    if legend_phases:
        legend_handles = [
            Rectangle((0, 0), 1, 1, 
                     facecolor=phase_color_map.get(label, phase_color_map['unknown'])[0],
                     alpha=phase_color_map.get(label, phase_color_map['unknown'])[1],
                     edgecolor='black', linewidth=1, label=label.capitalize())
            for label in legend_phases
        ]
        axes[0].legend(handles=legend_handles, loc='upper right', 
                      title='Fases', fontsize=9, title_fontsize=10)
    
    plt.tight_layout()
    plt.show()
    
    print(f"Sujeto: {condition}/{subject_id}")
    print(f"Ventana analizada: {window_start_sec}s - {window_end_sec}s ({window_duration_sec}s)")

def load_and_plot_comparison(sensor_name, quality_flag, ax, title_prefix, df_quality, wearable_dir):
    """Carga y plotea un ejemplo de señal según quality flag"""
    df_examples = df_quality[(df_quality['sensor'] == sensor_name) & 
                             (df_quality['quality_flag'] == quality_flag) & 
                             (df_quality['available'])]
    
    if len(df_examples) == 0:
        ax.text(0.5, 0.5, 'Sin ejemplos', ha='center', va='center',
               transform=ax.transAxes, fontsize=12)
        ax.set_title(f'{title_prefix} - No disponible', fontsize=11, fontweight='bold')
        return
    
    example = df_examples.iloc[0]
    sensor_path = os.path.join(wearable_dir, example['condition'], 
                               example['subject_id'], f"{sensor_name}.csv")
    
    try:
        raw = pd.read_csv(sensor_path, header=None)
        fs = float(raw.iloc[1, 0])
        values_raw = raw.iloc[2:].reset_index(drop=True)
        
        if values_raw.shape[1] == 1:
            values = pd.to_numeric(values_raw.iloc[:, 0], errors="coerce").values
        else:
            values_df = values_raw.apply(pd.to_numeric, errors='coerce')
            values = np.sqrt(np.sum(values_df**2, axis=1)).values
        
        values = values[~np.isnan(values)]
        
        window_samples = min(int(30 * fs), len(values))
        values_window = values[:window_samples]
        time_window = np.arange(len(values_window)) / fs
        
        color_map = {'good': '#08519c', 'poor': '#fd8d3c', 'drop': '#d62728'}
        ax.plot(time_window, values_window, linewidth=0.8, 
               color=color_map.get(quality_flag, 'gray'), alpha=0.8)
        
        ax.set_ylabel(f'{sensor_name}', fontsize=10)
        ax.set_xlabel('Tiempo (s)', fontsize=9)
        ax.set_title(f'{title_prefix} ({quality_flag.upper()})', 
                    fontsize=11, fontweight='bold',
                    color=color_map.get(quality_flag, 'gray'))
        ax.grid(alpha=0.3)
        
        
        stats_text = f"{example['condition']}/{example['subject_id']}\nμ={np.mean(values_window):.2f}, σ={np.std(values_window):.2f}"
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               fontsize=8, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
    except Exception as e:
        ax.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center',
               transform=ax.transAxes, fontsize=9)