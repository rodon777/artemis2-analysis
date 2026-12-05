import os
import spiceypy as spice
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from matplotlib.widgets import Slider, Button
from datetime import datetime

# ============================================================
# CONFIGURACION (rutas relativas al directorio del script)
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_FILE = os.path.join(BASE_DIR, "data", "telemetria_final.csv")
OEM_FILE = os.path.join(BASE_DIR, "data", "Artemis_II_OEM.csv")
KERNEL_TLS = os.path.join(BASE_DIR, "kernels", "naif0012.tls")
KERNEL_BSP = os.path.join(BASE_DIR, "kernels", "de440.bsp")

# Colores
COLOR_TRAYECTORIA = '#00FF88'
COLOR_PLAN_VUELO = '#FFAA00'
COLOR_TIERRA = '#3399FF'
COLOR_LUNA = '#AAAAAA'
COLOR_ACTUAL = '#FF3366'

# ============================================================
# RADIOS PARA CORRECCION DE SUPERFICIE (en km)
# ============================================================
RADIO_TIERRA_KM = 6371.0
RADIO_LUNA_KM = 1737.4

def distancia_a_superficie(distancia_centro_km, radio_km):
    """Resta el radio para obtener distancia a la superficie"""
    return max(0, distancia_centro_km - radio_km)

# ============================================================
# 1. CARGAR DATOS CSV (TELEMETRIA REAL)
# ============================================================
df = pd.read_csv(DATA_FILE)
print("=" * 70)
print("ANALISIS DE TRAYECTORIA - ARTEMIS II")
print("=" * 70)

# Detectar columnas de posicion
if 'X_km' in df.columns:
    x = df['X_km'].values
    y = df['Y_km'].values
    z = df['Z_km'].values
    print("Usando columnas: X_km, Y_km, Z_km")
elif 'X' in df.columns:
    x = df['X'].values
    y = df['Y'].values
    z = df['Z'].values
    print("Usando columnas: X, Y, Z")
else:
    raise KeyError("No se encontraron columnas de posicion")

# ============================================================
# 1.5 CARGAR PLAN DE VUELO NASA (OEM)
# ============================================================
print("\nCargando plan de vuelo NASA...")

x_plan = []
y_plan = []
z_plan = []
timestamps_plan = []

with open(OEM_FILE, 'r') as f:
    for line in f:
        line = line.strip()
        if line and (line[0].isdigit() or (line[0] == '-' and line[1].isdigit())):
            partes = line.split(',')
            if len(partes) >= 7:
                try:
                    ts_str = partes[0]
                    ts = datetime.fromisoformat(ts_str)
                    timestamps_plan.append(ts)
                    x_plan.append(float(partes[1]))
                    y_plan.append(float(partes[2]))
                    z_plan.append(float(partes[3]))
                except:
                    continue

x_plan = np.array(x_plan)
y_plan = np.array(y_plan)
z_plan = np.array(z_plan)

if len(timestamps_plan) > 0:
    print(f"Plan de vuelo: {len(timestamps_plan)} puntos cargados")
    print(f"Rango temporal: {timestamps_plan[0]} a {timestamps_plan[-1]}")
else:
    print("No se pudieron cargar datos del plan de vuelo")

# ============================================================
# 2. CALCULAR VELOCIDAD POR DIFERENCIA DE POSICION
# ============================================================
timestamps = []
for ts in df['Timestamp_ISO']:
    ts_clean = str(ts).replace('T', ' ')
    if '.' not in ts_clean:
        ts_clean = ts_clean + '.000000'
    elif len(ts_clean.split('.')[-1]) < 6:
        parts = ts_clean.split('.')
        parts[1] = parts[1].ljust(6, '0')
        ts_clean = '.'.join(parts)
    timestamps.append(ts_clean)

df['datetime'] = pd.to_datetime(timestamps, format='%Y-%m-%d %H:%M:%S.%f')

v_total = np.zeros(len(x))
vx_calc = np.zeros(len(x))
vy_calc = np.zeros(len(x))
vz_calc = np.zeros(len(x))

for i in range(1, len(x)):
    dt = (df['datetime'].iloc[i] - df['datetime'].iloc[i-1]).total_seconds()
    if dt > 0:
        vx_calc[i] = (x[i] - x[i-1]) / dt
        vy_calc[i] = (y[i] - y[i-1]) / dt
        vz_calc[i] = (z[i] - z[i-1]) / dt
        v_total[i] = np.sqrt(vx_calc[i]**2 + vy_calc[i]**2 + vz_calc[i]**2)
    else:
        vx_calc[i] = vx_calc[i-1]
        vy_calc[i] = vy_calc[i-1]
        vz_calc[i] = vz_calc[i-1]
        v_total[i] = v_total[i-1]

v_total[0] = v_total[1]
vx_calc[0] = vx_calc[1]
vy_calc[0] = vy_calc[1]
vz_calc[0] = vz_calc[1]

distancia_centro = np.sqrt(x**2 + y**2 + z**2)

# ============================================================
# 3. CARGAR KERNELS SPICE
# ============================================================
spice.furnsh(KERNEL_TLS)
spice.furnsh(KERNEL_BSP)

def get_state_geocentric(target, et):
    """Obtiene posicion geocentrica (Tierra como centro)"""
    state, _ = spice.spkezr(target, et, "J2000", "NONE", "EARTH")
    return state[:3]

# ============================================================
# 4. POSICION DE LA LUNA EN COORDENADAS GEOCENTRICAS
# ============================================================
print("\nCalculando posiciones geocentricas de la Luna para cada punto...")
moon_positions = []
for i in range(len(df)):
    et = spice.str2et(df["Timestamp_ISO"].iloc[i])
    moon_pos_at_et = get_state_geocentric("MOON", et)
    moon_positions.append(moon_pos_at_et)
moon_positions = np.array(moon_positions)
print(f"OK. {len(moon_positions)} posiciones lunares calculadas.")

# ============================================================
# 5. POSICION DE ORION (YA ESTA EN COORDENADAS GEOCENTRICAS)
# ============================================================
orion_positions = np.column_stack((x, y, z))
orion_positions_plan = np.column_stack((x_plan, y_plan, z_plan)) if len(x_plan) > 0 else np.array([])

# ============================================================
# 6. DATOS DEL ULTIMO PUNTO (CON CORRECCION DE SUPERFICIE)
# ============================================================
x_actual = x[-1]
y_actual = y[-1]
z_actual = z[-1]
distancia_centro_km = distancia_centro[-1]
distancia_superficie_km = distancia_a_superficie(distancia_centro_km, RADIO_TIERRA_KM)
distancia_millas = distancia_superficie_km / 1.60934
v_actual_km_s = v_total[-1]
v_actual_mph = v_actual_km_s * 2236.94

# ============================================================
# 7. MOSTRAR RESULTADOS EN CONSOLA
# ============================================================
print("\n" + "-" * 70)
print("DATOS DE LA POSICION ACTUAL")
print("-" * 70)
print(f"Posicion (km): X={x_actual:,.0f} Y={y_actual:,.0f} Z={z_actual:,.0f} km")
print(f"Distancia al centro de la Tierra: {distancia_centro_km:,.0f} km")
print(f"Distancia a la superficie terrestre: {distancia_superficie_km:,.0f} km ({distancia_millas:,.0f} millas)")
print(f"Velocidad: {v_actual_km_s:.2f} km/s ({v_actual_mph:,.0f} mph)")

# ============================================================
# 8. GRAFICO 3D CON SLIDER - SISTEMA GEOCENTRICO
# ============================================================
fig = plt.figure(figsize=(7, 5.5))
ax = fig.add_subplot(111, projection='3d')

fig.patch.set_facecolor('black')
ax.set_facecolor('black')

if len(orion_positions_plan) > 0:
    ax.plot(orion_positions_plan[:,0], orion_positions_plan[:,1], orion_positions_plan[:,2],
            color=COLOR_PLAN_VUELO, linewidth=0.8, linestyle='--', alpha=0.6, label='Plan de Vuelo (NASA)')

ax.plot(orion_positions[:,0], orion_positions[:,1], orion_positions[:,2],
        color=COLOR_TRAYECTORIA, linewidth=1.5, label='Trayectoria Orion')
ax.scatter(orion_positions[:,0], orion_positions[:,1], orion_positions[:,2],
           color='#00FFAA', s=2, alpha=0.3)

ax.scatter(0, 0, 0,
           color=COLOR_TIERRA, s=120, edgecolors='white', linewidth=1.5, label='Tierra')

luna_punto = ax.scatter(moon_positions[-1,0], moon_positions[-1,1], moon_positions[-1,2],
                        color=COLOR_LUNA, s=40, edgecolors='white', linewidth=0.8, label='Luna')

punto_actual = ax.scatter(orion_positions[-1,0], orion_positions[-1,1], orion_positions[-1,2],
                          color=COLOR_ACTUAL, s=80, edgecolors='white', linewidth=1.5,
                          label='Orion', zorder=10)

linea_tierra, = ax.plot([0, orion_positions[-1,0]],
                        [0, orion_positions[-1,1]],
                        [0, orion_positions[-1,2]],
                        color='white', linewidth=0.8, linestyle='--', alpha=0.5)

linea_luna, = ax.plot([moon_positions[-1,0], orion_positions[-1,0]],
                      [moon_positions[-1,1], orion_positions[-1,1]],
                      [moon_positions[-1,2], orion_positions[-1,2]],
                      color='#AAAAAA', linewidth=0.8, linestyle='--', alpha=0.5)

ax.legend(loc='upper left', fontsize=6, facecolor='black', edgecolor='gray', 
          labelcolor='white', framealpha=0.8, markerscale=0.6)

ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
ax.set_xlabel('')
ax.set_ylabel('')
ax.set_zlabel('')
ax.set_title('')
ax.xaxis.line.set_visible(False)
ax.yaxis.line.set_visible(False)
ax.zaxis.line.set_visible(False)
ax.xaxis.pane.fill = False
ax.yaxis.pane.fill = False
ax.zaxis.pane.fill = False
ax.xaxis.pane.set_edgecolor('black')
ax.yaxis.pane.set_edgecolor('black')
ax.zaxis.pane.set_edgecolor('black')
ax.grid(False)

ax.view_init(elev=20, azim=-65)

centro_x = np.mean(orion_positions[:,0])
centro_y = np.mean(orion_positions[:,1])
centro_z = np.mean(orion_positions[:,2])
rango_x = (orion_positions[:,0].max() - orion_positions[:,0].min()) * 0.8
rango_y = (orion_positions[:,1].max() - orion_positions[:,1].min()) * 0.8
rango_z = (orion_positions[:,2].max() - orion_positions[:,2].min()) * 0.8
rango_max = max(rango_x, rango_y, rango_z) * 0.6
ax.set_xlim([centro_x - rango_max, centro_x + rango_max])
ax.set_ylim([centro_y - rango_max, centro_y + rango_max])
ax.set_zlim([centro_z - rango_max, centro_z + rango_max])

# ============================================================
# SLIDER
# ============================================================
plt.subplots_adjust(left=0.1, right=0.9, top=0.92, bottom=0.18)
ax_slider = plt.axes([0.15, 0.08, 0.7, 0.03])
slider = Slider(ax_slider, 'Punto', 0, len(x)-1, valinit=len(x)-1, valfmt='%d')

text_box = fig.text(0.98, 0.95, '', transform=fig.transFigure, 
                    fontsize=7, color='white', ha='right', va='top',
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.8, edgecolor='#333333'))

def update(val):
    idx = int(slider.val)
    
    punto_actual._offsets3d = ([orion_positions[idx,0]], 
                                [orion_positions[idx,1]], 
                                [orion_positions[idx,2]])
    
    luna_punto._offsets3d = ([moon_positions[idx,0]], 
                              [moon_positions[idx,1]], 
                              [moon_positions[idx,2]])
    
    linea_tierra.set_data([0, orion_positions[idx,0]], 
                          [0, orion_positions[idx,1]])
    linea_tierra.set_3d_properties([0, orion_positions[idx,2]])
    
    linea_luna.set_data([moon_positions[idx,0], orion_positions[idx,0]], 
                        [moon_positions[idx,1], orion_positions[idx,1]])
    linea_luna.set_3d_properties([moon_positions[idx,2], orion_positions[idx,2]])
    
    fecha = df['datetime'].iloc[idx].strftime('%Y-%m-%d %H:%M:%S')
    vel_mph = v_total[idx] * 2236.94
    
    dist_luna_centro_km = np.sqrt((orion_positions[idx,0] - moon_positions[idx,0])**2 +
                                  (orion_positions[idx,1] - moon_positions[idx,1])**2 +
                                  (orion_positions[idx,2] - moon_positions[idx,2])**2)
    
    dist_tierra_centro = distancia_centro[idx]
    dist_tierra_superficie = distancia_a_superficie(dist_tierra_centro, RADIO_TIERRA_KM)
    dist_luna_superficie = distancia_a_superficie(dist_luna_centro_km, RADIO_LUNA_KM)
    
    dist_tierra_millas = dist_tierra_superficie / 1.60934
    dist_luna_millas = dist_luna_superficie / 1.60934
    
    info = f"{fecha} UTC\n"
    info += "-" * 30 + "\n"
    info += f"X {x[idx]:>10.0f} km\n"
    info += f"Y {y[idx]:>10.0f} km\n"
    info += f"Z {z[idx]:>10.0f} km\n"
    info += "-" * 30 + "\n"
    info += f"Dist Tierra (centro) {dist_tierra_centro:>8.0f} km\n"
    info += f"Dist Tierra (sup)    {dist_tierra_superficie:>8.0f} km\n"
    info += f"                     {dist_tierra_millas:>8.0f} mi\n"
    info += "-" * 30 + "\n"
    info += f"Dist Luna (centro)   {dist_luna_centro_km:>8.0f} km\n"
    info += f"Dist Luna (sup)      {dist_luna_superficie:>8.0f} km\n"
    info += f"                     {dist_luna_millas:>8.0f} mi\n"
    info += "-" * 30 + "\n"
    info += f"Vel  {v_total[idx]:>9.2f} km/s\n"
    info += f"     {vel_mph:>10.0f} mph\n"
    info += "-" * 30 + "\n"
    info += f"Punto {idx+1:>3d} / {len(x)}"
    
    text_box.set_text(info)
    fig.canvas.draw_idle()

slider.on_changed(update)

ax_button = plt.axes([0.42, 0.02, 0.16, 0.04])
button = Button(ax_button, 'Ultimo punto', color='black', hovercolor='#333333')

def reset(event):
    slider.set_val(len(x)-1)

button.on_clicked(reset)

# ============================================================
# ZOOM CON RUEDA DEL RATON
# ============================================================
def on_scroll(event):
    if event.inaxes != ax:
        return
    zoom_factor = 1.2 if event.button == 'up' else 0.8
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    zlim = ax.get_zlim()
    xc = (xlim[0] + xlim[1]) / 2
    yc = (ylim[0] + ylim[1]) / 2
    zc = (zlim[0] + zlim[1]) / 2
    xr = (xlim[1] - xlim[0]) / zoom_factor
    yr = (ylim[1] - ylim[0]) / zoom_factor
    zr = (zlim[1] - zlim[0]) / zoom_factor
    ax.set_xlim([xc - xr / 2, xc + xr / 2])
    ax.set_ylim([yc - yr / 2, yc + yr / 2])
    ax.set_zlim([zc - zr / 2, zc + zr / 2])
    fig.canvas.draw_idle()

fig.canvas.mpl_connect('scroll_event', on_scroll)

update(len(x)-1)
plt.show()

# ============================================================
# 9. RESUMEN FINAL
# ============================================================
print("\n" + "=" * 70)
print("RESUMEN DE LA MISION")
print("=" * 70)
print(f"Total de puntos registrados: {len(df)}")
distancia_max_centro = distancia_centro.max()
distancia_max_superficie = distancia_a_superficie(distancia_max_centro, RADIO_TIERRA_KM)
print(f"Distancia maxima al centro de la Tierra: {distancia_max_centro:,.0f} km")
print(f"Distancia maxima a la superficie terrestre: {distancia_max_superficie:,.0f} km")
print(f"Velocidad maxima: {v_total.max():.2f} km/s ({v_total.max()*2236.94:.0f} mph)")
print(f"Rango X: {x.min():,.0f} a {x.max():,.0f} km")
print(f"Rango Y: {y.min():,.0f} a {y.max():,.0f} km")
print(f"Rango Z: {z.min():,.0f} a {z.max():,.0f} km")

if len(x_plan) > 0:
    print(f"\nPlan de vuelo NASA: {len(x_plan)} puntos cargados")
print("=" * 70)