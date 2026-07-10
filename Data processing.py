import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, correlate, correlation_lags
import matplotlib.pyplot as plt

def load_file(filepath):
    """
    Recibe el path de un archivo y retorna las señales ch1 y ch2 como tuplas [t, f].
    - filepath: Ruta al archivo CSV (ej. "training/T1/Data/50000/signal_1.csv")
    """
    # Leemos
    df = pd.read_csv(filepath)

    # Extraemos como arrays de numpy 1D
    t = df.iloc[:, 0].values
    ch1 = df.iloc[:, 1].values
    ch2 = df.iloc[:, 2].values

    # Armamos la estructura requerida por el filtro y extractores de features
    S1 = [t, ch1]
    S2 = [t, ch2]
    
    return S1, S2

def filter(S):
    """
    toma los arrays ch, t del par S (signal) y aplica un filtro paso banda entre 100 y 200 kHz. Adicionalmente, un stop band entre 250 y 450 kHz.
    Podría implementarse también un stop band entre 0 y 50Hz.
    ch -> Array con la señal (volt)
    t -> Array de tiempos (seg)

    Retorna los arrays filtrados.
    """
    ch = S[1]
    t = S[0]

    if len(ch)!=len(t):
        raise ValueError("Arrays no se corresponden en largo")

    order = 4 # Orden del filtro
    sr = (t[1]-t[0])**(-1) if t[1]-t[0]!=0 else  2*(t[2]-t[0])**(-1)  # Sampling Rate
    nyq = sr / 2 # Frecuencia de Nyquist

    ## Parámetros filtro 1
    lowcut_1 = 150000.0 # Frecuencia de corte inferior
    highcut_1 = 250000.0 # Frecuencia de corte superior
    cutoff_range_1 = [lowcut_1 / nyq, highcut_1 / nyq]
    filter_type_1 = "bandpass" # Tipo de filtro

    ## Parámetros filtro 2
    lowcut_2 = 250000.0 # Frecuencia de corte inferior
    highcut_2 = 450000.0 # Frecuencia de corte superior
    cutoff_range_2 = [lowcut_2 / nyq, highcut_2 / nyq]
    filter_type_2 = "bandstop" # Tipo de filtro

    # Diseña el filtro de paso de banda (1)
    b, a = butter(order, cutoff_range_1, btype = filter_type_1, analog = False)
    # Diseña el filtro bandstop (2)
    d, c = butter(order, cutoff_range_2, btype = filter_type_2, analog = False)

    # Aplica el filtro hacia adelante y atrás para evitar cambio de fase
    ch_filtered = filtfilt(b, a, filtfilt(d, c, ch))
    S_filtered = [t, ch_filtered]

    # Retorna la señal filtrada
    return S_filtered

def time_window_nodes(S1, S2):
    """
    Calcula los nodos N1, N2, N_burst para poder calcular la ventana de tiempo
    """
    t = S1[0]
    ch1 = S1[1]
    ch2 = S2[1]

    sr = (t[1]-t[0])**(-1) if t[1]-t[0]!=0 else  2*(t[2]-t[0])**(-1)  # Sampling Rate

    # ==================
    # Duración del pulso
    # ==================

    # "The specimens employed in this study have a thickness of
    # 1.6 mm and the central frequency is set to be 200 kHz.
    # A Hamming-windowed sinusoidal tone burst with 3.5 cycles
    # is used as the excitation signal, as shown in figure 1".
    # Para que todas las ventanas tengan el mismo tamaño,
    # usaremos el hecho de que los pulsos emitidos duran
    # exactamente lo mismo entre mediciones. 
    
    T = 5e-6 # Período de oscilación
    T_burst = 3.5*T # Tiempo que dura el pulso
    
    # Agregamos 0.5 para que aproxime al entero más
    # cercano en lugar de hacerlo como Floor(x)
    N_burst = int(T_burst * sr + 0.5)

    # ===========================
    # índice de emisión del pulso
    # ===========================

    # Buscaremos el primer peak para usarlo como T1
    peaks, _ = find_peaks(np.abs(ch1), height=0.3 * np.max(np.abs(ch1)))
    # Promediamos el primero y ultimo para obtener la
    # mitad del pulso, y restamos la mitad de su duracion.
    peaks_mean = np.mean(peaks)
    N1 = int(((peaks_mean)-(N_burst/2)) + 0.5)
   
    # ======================
    # Time of flight teórico
    # ======================

    # "The calculated group velocity of the wave was estimated at 4755.4 m s^-1.""
    group_velocity = 4755.4

    # La distancia entre pzt emisor y sensor es sencilla de calcular a partir de la figura 8
    d = (203.2 - 42.189)/1000

    # Calculamos T2
    T2 = d / group_velocity
    N2 = int(T2 * sr + 0.5)

    return N1, N2, N_burst

def time_window(S1, S2):
    """
    Calcula la ventana de tiempo (en índice de inicio y final) en la cual
    analizaremos ch2, para no detectar rebotes de la onda. El paper señala
    que se usó un pulso de 3.5 oscilaciones a 200 kHz.
    """
    N1, N2, N_burst = time_window_nodes(S1, S2)

    # Calculamos los índices que comforman la ventana de medición
    N_start = N1 + N2
    N_end = N_start + N_burst

    window = [N_start, N_end]
    return window


def plot_signals(S1, S2 = None, S2type = None):
    """
    Grafica la señal con el eje de tiempo riguroso.
    S1: [t, f] señal original o emisión
    S2: [t, f] señal filtrada o recepción
    """
    t = S1[0]
    f1 = S1[1]

    # Configuramos el tamaño del gráfico
    plt.figure(figsize=(12, 5))

    # Verificamos el tipo de señal que es S2 para distintos gráficos
    if S2type == "filtered":
        title="Comparación de señales"
        label1 = "Señal Cruda"
        label2 = "Señal Filtrada"


    elif S2type == "received":
        title="Señal emitida v/s recibida"
        label1 = "ch1 (emitida)"
        label2 = "ch2 (recibida)"
        N1, N2, N_burst =  time_window_nodes(S1, S2)
        T_start_1 = t[N1]
        T_end_1 = t[N1+N_burst]
        T_start_2 = t[N1+N2]
        T_end_2 = t[N1+N2+N_burst]
        window = t[N1+N2 : N1+N2+N_burst]
        
        # Sombreado gris para la ventana de emisión
        plt.axvspan(T_start_1, T_end_1, color='gray', alpha=0.3, label='Ventana Emisión')
        
        # Sombreado verde para la ventana de extracción de features
        plt.axvspan(T_start_2, T_end_2, color='green', alpha=0.3, label='Ventana Recepción')
    else:
        title = "Señal v/s t"
        S2 = None
        label1 = "Señal"

    
    # Graficamos S1 en gris
    plt.plot(t, f1, label=label1, color='lightgray')
    
    # Graficamos S2 en azul
    if S2 is not None:
        f2 = S2[1]
        plt.plot(t, f2, label=label2, color='blue', alpha=0.8)
        
    # Etiquetas y diseño
    plt.title(title)
    plt.xlabel("Tiempo (Segundos)")
    plt.ylabel("Amplitud (Volts)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Formatear el eje X para que no use notación científica si no quieres
    plt.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
    
    plt.tight_layout()
    plt.show()

def crop(window, S):
    """
    Recorta la señal S de acuerdo a window.
    """
    N_start = window[0]
    N_end = window[1]

    t = S[0]
    ch = S[1]

    ch_crop = ch[N_start : N_end + 1]
    t_crop = t[N_start : N_end + 1]

    S_crop = [t_crop, ch_crop]

    return S_crop


def get_features_and_crop(S1, S2, idx_peak_ref = None):
    """
    Filtra la señal y calcula:
    -   Amplitud máxima de la onda al pasar por la zona de grieta (la predicción es que la amplitud cae más con una grieta más grande (la onda debe rodear
        una grieta mas grande, tomando un camino más largo y disipando más energía).
    -   Tiempo cuando ocurre este máximo.

    S1 -> Emisión
    S2 -> Recepción
    """
    # Filtramos
    S1_f = filter(S1)
    S2_f = filter(S2)

    # Primero, recortamos la señal y extraemos el array de valores y tiempo
    S2_crop = crop(time_window(S1_f, S2_f), S2_f)
    t_crop = S2_crop[0]
    ch2_crop = S2_crop[1]

    if idx_peak_ref is None: # Referencia
        # Calculamos el índice en el cual se da el máximo.
        idx = np.argmax(np.abs(ch2_crop))
    else:
        # buscaremos localmente, en +/- 2 microsegundos para evitar cambiar de peak
        sr = (t_crop[1]-t_crop[0])**(-1) if t_crop[1]-t_crop[0]!= 0 else 2*(t_crop[2]-t_crop[0])**(-1)
        T = 1/200000 # Período de la onda

        # Definimos la cantidad de nodos que constituirán el radio de busqueda.
        radio_busqueda = int((T/4) * sr)

        start = -min(0, -(idx_peak_ref - radio_busqueda))
        end = min(len(ch2_crop), (idx_peak_ref + radio_busqueda))
        # Buscamos el máximo en esta región
        idx = np.argmax(np.abs(ch2_crop[start:end])) + start
        # agregamos start porque argmax da un indice relativo al array argumento,
        # que es un subarray del original.
    
    max = np.abs(ch2_crop[idx])
    time_max = t_crop[idx]
    return max, time_max, idx, S2_crop

def plot_window(S1, S2):
    """
    Grafica la señal en la ventana de interés.
    S1: [t, f] señal emisión
    S2: [t, f] señal recepción
    """
    t = S1[0]
    f1 = S1[1]

    # Configuramos el tamaño del gráfico
    plt.figure(figsize=(12, 5))

    title="Señal emitida v/s recibida"
    label1 = "ch1 (emitida)"
    label2 = "ch2 (recibida)"
    N1, N2, N_burst =  time_window_nodes(S1, S2)
    T_start_1 = t[N1]
    T_end_1 = t[N1+N_burst]
    T_start_2 = t[N1+N2]
    T_end_2 = t[N1+N2+N_burst]
    window = t[N1+N2 : N1+N2+N_burst]
    print(f"Ventana des {(t[N1+N2+N_burst]-t[N1+N_burst])*1000000} microsegundos")
        
        
    # Graficamos S2 en azul

    f2 = S2[1][N1+N2 : N1+N2+N_burst]
    plt.plot(window, f2, label=label2, color='blue', alpha=0.8)
        
    # Etiquetas y diseño
    plt.title(title)
    plt.xlabel("Tiempo (Segundos)")
    plt.ylabel("Amplitud (Volts)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Formatear el eje X para que no use notación científica si no quieres
    plt.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
    
    plt.tight_layout()
    plt.show()

"""---------------------------------------------------------------------------"""

################################
# LOOP DE EXTRACCION DE FEATURES
################################

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
training_dir = os.path.join(BASE_DIR, "training")
table = []

specimen_folders = sorted([d for d in os.listdir(training_dir) if os.path.isdir(os.path.join(training_dir, d))])
print(f"Carpetas detectadas en training: {specimen_folders}")
for specimen in specimen_folders:
    data_dir = os.path.join(training_dir, specimen, "Data")
    excel_path = os.path.join(training_dir, specimen, f"Description_{specimen}.xlsx")

    # Saltar si no existe la carpeta Data
    if not os.path.exists(data_dir):
        continue

    # en el excel, leer la fila 5 como encabezado y convertirlo a un diccionario rápido {ciclo: tamaño_grieta}
    df_desc = pd.read_excel(excel_path, header=5)
    df_desc.columns = df_desc.columns.str.strip()
    df_desc = df_desc.dropna(subset=['Number of cycle'])
    crack_lengths = dict(zip(df_desc['Number of cycle'].astype(int), df_desc['Crack length (mm)'].astype(float)))

    # Configurar gráfico para checkear si cambia de peak
    plt.figure(figsize=(12, 6))
    plt.title(f"Señales Recortadas y Peaks - {specimen}")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud (V)")

    # Extraer y ordenar las carpetas de ciclos como enteros para mantener el orden cronológico
    cycle_folders = sorted([f for f in os.listdir(data_dir) if f.isdigit()], key=int)
    idx_ant = None

    # Color
    cmap = plt.get_cmap('jet')
    num_ciclos = len(cycle_folders)

    # Iteramos sobre c/ carpeta de ciclo
    for i, folder_name in enumerate(cycle_folders):

        signal = "signal_2.csv" if specimen == "T5" else "signal_1.csv"
        filepath = os.path.join(data_dir, folder_name, signal)
        # Saltar si falta algún archivo
        if not os.path.exists(filepath):
            continue
        S1, S2 = load_file(filepath)
        cycles = int(folder_name)
        
        # Calcular métricas
        A, t, idx, S2_crop = get_features_and_crop(S1, S2, idx_peak_ref = idx_ant)

        # Setear referencia si aplica
        if idx_ant is None:
            A_ref = A 
            t_ref = t
            idx_ref = idx
            S2_ref = S2_crop
            t_ref = S2_ref[0]
            t_ref_rel = t_ref-t_ref[0]
        
        ch2_crop = S2_crop[1]
        t_crop = S2_crop[0]
        sr = 1/(t_crop[1] - t_crop[0]) if t_crop[1] - t_crop[0] != 0 else 2/(t_crop[2] - t_crop[0]) # Sampling rate
        T = 1/200000 # Periodo a 200kHz
        ch2_ref = S2_ref[1]
        

        # Seteamos el índice de referencia para que
        # la siguiente búsqueda sea en la vecindad
        # de ESTE índice
        idx_ant = idx
        t_rel = t_crop - t_crop[0]

        # Color actual
        color_actual = cmap(i / max(1, num_ciclos - 1))
        # Graficamos la onda completa semitransparente
        plt.plot(t_rel, ch2_crop, alpha=0.5, label=f"Ciclos: {cycles}", color = color_actual)
        
        # Marcar el peak real (ch2_crop[idx] mantiene el signo positivo o negativo de la onda)
        plt.plot(t_rel[idx], ch2_crop[idx], marker='o', markerfacecolor=color_actual, markeredgecolor='black', zorder=5)
        


        # Igualamos tamaños por si hay 1 muestra de diferencia
        min_len = min(len(ch2_crop), len(ch2_ref))
        sig_ref = ch2_ref[:min_len]
        sig_crop = ch2_crop[:min_len]

        # 1. Calcular la Correlación Cruzada completa
        cross_corr = correlate(sig_crop, sig_ref, mode='full')
        lags = correlation_lags(len(sig_crop), len(sig_ref), mode='full')

        # 2. Restringimos la búsqueda del lag en +- T/4 para evitar saltarnos oscilaciones
        max_lag_muestras = int((T/4) * sr) # Numero máximo de indices que nos podemos mover

        # Buscamos el centro del array (índice de desfase 0)
        zero_lag_idx = np.where(lags == 0)[0][0] 

        # Limitar la búsqueda al entorno local (+- T/4)
        start_idx = zero_lag_idx - max_lag_muestras
        end_idx = zero_lag_idx + max_lag_muestras + 1

        # Extraemos el máximo de correlación cruzada solo en esta ventana
        local_corr = cross_corr[start_idx:end_idx]
        local_max_idx = np.argmax(local_corr)

        # Recuperar índice global
        idx_max_corr = local_max_idx + start_idx
        best_lag = lags[idx_max_corr]  # Desfase en cantidad de muestras (nodos)


        # 3. Calcular Correlación Cruzada Normalizada (NCC)
        # Se divide por la raíz del producto de las energías para acotarla entre [-1, 1]
        energy_ref = np.sum(sig_ref**2)
        energy_crop = np.sum(sig_crop**2)
        r = cross_corr[idx_max_corr] / np.sqrt(energy_ref * energy_crop)

        # Calcular deltas
        delta_A = (A - A_ref)*1e4
        delta_t = (t_rel[idx] - t_ref_rel[idx_ref])*1e7
        delta_t = (best_lag / sr) * 1e7



        # Obtener tamaño de grieta
        current_crack = crack_lengths.get(cycles, None)
        row_data = [specimen, cycles, current_crack, r, delta_A, delta_t]
        table.append(row_data)

    # Mostrar el gráfico de todas las señales una vez que todos los ciclos del espécimen fueron procesados
    plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

    # Separar filas de tabla
    table.append(["","","","","",""])






# ==================
# Mostrar Resultados
# ==================
# Usando pandas dataframe
df_resultados = pd.DataFrame(table, columns=["Specimen", "Cycles", "Crack length [mm]", "r", "Delta A [10^-4 Volts]", "ToF [10^-7 s]"])

print("\nResultados de Extracción de Features:")
print("-" * 75)
print(df_resultados.to_string(index=False))





# Ejemplo particular para 1 archivo
specimen = "T5"
cycles = "56000"
signal = "signal_1.csv"
S1, S2 = load_file(os.path.join(training_dir, specimen, "Data", cycles, signal))

# plot_signals(S1, filter(S1), S2type = "filtered")
# plot_signals(S2, filter(S2), S2type = "filtered")
# plot_signals(filter(S1), filter(S2), S2type = "received")


df_resultados.to_csv(os.path.join(BASE_DIR, "features_dataset.csv"), index=False)