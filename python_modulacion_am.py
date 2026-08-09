import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. PARÁMETROS GENERALES DE SIMULACIÓN
# ==========================================
Fs = 10000              # Frecuencia de muestreo (10 kHz) para cumplir con Nyquist
t = np.arange(0, 0.1, 1/Fs) # Vector de tiempo de 0 a 0.1 segundos

# ==========================================
# 2. SEÑAL DE MENSAJE (INFORMACIÓN - BAJA FRECUENCIA)
# ==========================================
fm = 50                 # Frecuencia del mensaje = 50 Hz
Am = 1.0                # Amplitud del mensaje
mensaje = Am * np.cos(2 * np.pi * fm * t)

# ==========================================
# 3. SEÑAL PORTADORA (ALTA FRECUENCIA)
# ==========================================
fc = 1000               # Frecuencia de la portadora = 1 kHz (1000 Hz)
Ac = 2.0                # Amplitud de la portadora (Ac > Am para evitar sobremodulación)
portadora = Ac * np.cos(2 * np.pi * fc * t)

# ==========================================
# 4. MODULACIÓN EN AMPLITUD (AM)
# ==========================================
# Fórmula: s(t) = [Ac + m(t)] * cos(2*pi*fc*t)
senal_am = (Ac + mensaje) * np.cos(2 * np.pi * fc * t)

# ==========================================
# 5. SIMULACIÓN DE CANAL REAL (ATENUACIÓN Y RUIDO)
# ==========================================
atenuacion = 0.4                        # Pérdida de potencia en el canal (60%)
ruido = np.random.normal(0, 0.7, len(t)) # Ruido Blanco Gaussiano Aditivo (AWGN)
senal_am_ruidosa = (senal_am * atenuacion) + ruido

# Función auxiliar para calcular la FFT (Dominio de la frecuencia)
def calcular_fft(senal, Fs):
    N = len(senal)
    freqs = np.fft.fftfreq(N, 1/Fs)
    fft_mag = np.abs(np.fft.fft(senal)) / N
    return np.fft.fftshift(freqs), np.fft.fftshift(fft_mag)

# ==========================================
# 6. GENERACIÓN DE GRÁFICAS PARA EL ANÁLISIS
# ==========================================

# Gráfica 1: Señal de Mensaje
plt.figure(figsize=(9, 5))
plt.subplot(2, 1, 1)
plt.plot(t, mensaje, color='#1f77b4')
plt.title('Señal de Mensaje (Baja Frecuencia) - m(t)')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')
plt.xlim(0, 0.06)
plt.grid(True, linestyle='--', alpha=0.5)

freqs_m, mag_m = calcular_fft(mensaje, Fs)
plt.subplot(2, 1, 2)
plt.plot(freqs_m, mag_m, color='#1f77b4')
plt.title('Espectro de Magnitud del Mensaje')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Magnitud')
plt.xlim(-150, 150)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

# Gráfica 2: Señal Modulada AM Ideal
plt.figure(figsize=(9, 6))
plt.subplot(2, 1, 1)
plt.plot(t, senal_am, color='#2ca02c', alpha=0.8, label='Señal AM')
plt.plot(t, Ac + mensaje, 'r--', label='Envolvente (+)')
plt.plot(t, -(Ac + mensaje), 'r--', label='Envolvente (-)')
plt.title('Señal Modulada en Amplitud (AM)')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')
plt.xlim(0, 0.06)
plt.legend(loc='upper right')
plt.grid(True, linestyle='--', alpha=0.5)

freqs_am, mag_am = calcular_fft(senal_am, Fs)
plt.subplot(2, 1, 2)
plt.plot(freqs_am, mag_am, color='#2ca02c')
plt.title('Espectro de Magnitud de la Señal AM (Portadora y Bandas Laterales)')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Magnitud')
plt.xlim(800, 1200)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

# Gráfica 3: Señal AM con Ruido y Atenuación
plt.figure(figsize=(9, 6))
plt.subplot(2, 1, 1)
plt.plot(t, senal_am_ruidosa, color='#d62728', alpha=0.8)
plt.title('Señal AM con Atenuación (60%) y Ruido Blanco (AWGN)')
plt.xlabel('Tiempo (s)')
plt.ylabel('Amplitud')
plt.xlim(0, 0.06)
plt.grid(True, linestyle='--', alpha=0.5)

freqs_r, mag_r = calcular_fft(senal_am_ruidosa, Fs)
plt.subplot(2, 1, 2)
plt.plot(freqs_r, mag_r, color='#d62728')
plt.title('Espectro de la Señal AM con Ruido y Atenuación')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Magnitud')
plt.xlim(800, 1200)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

# Mostrar todas las ventanas de gráficas en la pantalla
plt.show()