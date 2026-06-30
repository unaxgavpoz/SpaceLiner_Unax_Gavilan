import sys
import os
import tempfile
import numpy as np
import pandas as pd
import folium
import plotly.graph_objects as go

from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QComboBox, QPushButton, QLabel,
                               QRadioButton, QGroupBox, QTextBrowser, QSplitter, 
                               QMessageBox, QCompleter, QButtonGroup, QTabWidget, QSlider)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWebEngineCore import QWebEngineSettings
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtCore import QUrl, Qt, QObject, Slot, Signal
from PySide6.QtGui import QCursor

# ---------------------------------------------------------
# IMPORTACIONES MODULARES (BACKEND Y LOGÍSTICA)
# ---------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from route_generator_spaceliner import run_full_analysis
from ground_validation import cargar_eco_index, simular_terrestre, calcular_distancia

# ==========================================
# GESTIÓN DE RUTAS Y VALIDACIÓN ESTRICTA
# ==========================================
def get_db_path(filename):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.abspath(os.path.join(base_dir, "..", "Database", filename))
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"CRITICAL ERROR: Database file '{filename}' not found.\nExpected path: {db_path}")
    return db_path

# ==========================================
# DATOS DE INTERFAZ
# ==========================================
def cargar_spaceports():
    db_path = get_db_path("spaceports_evaluated.csv")
    try:
        df = pd.read_csv(db_path, sep=';')
        df = df.dropna(subset=['Name', 'Lat', 'Lon'])
        for col in ['Scenario_Actual', 'Scenario_Optimista', 'Can_Takeoff_Vertical', 'Can_Land_Horizontal']:
            if col in df.columns: 
                df[col] = df[col].astype(str).str.strip().str.upper()
        df['Display'] = df['Name']
        return df
    except Exception as e:
        raise RuntimeError(f"CRITICAL ERROR: Failed to parse '{db_path}'. Ensure valid CSV. Details: {e}")

def cargar_ciudades():
    db_path = get_db_path("worldcities.csv")
    try:
        df = pd.read_csv(db_path)
        df = df.dropna(subset=['city_ascii', 'lat', 'lng', 'country'])
        df['Display'] = df['city_ascii'] + ", " + df['country']
        return df
    except Exception as e:
        raise RuntimeError(f"CRITICAL ERROR: Failed to parse '{db_path}'. Ensure valid CSV. Details: {e}")

class WebBridge(QObject):
    map_clicked = Signal(float, float)
    @Slot(float, float)
    def receiveClick(self, lat, lng): 
        self.map_clicked.emit(lat, lng)

# ==========================================
# APLICACIÓN NATIVA QT (GUI)
# ==========================================
class SpaceLinerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SpaceLiner Mission Designer - Desktop Edition")
        self.resize(1450, 850)
        self.temp_dir = tempfile.gettempdir()
        
        self.spaceports_df = cargar_spaceports()
        self.ciudades_df = cargar_ciudades()
        self.eco_index_dict = cargar_eco_index()
        self.lista_ciudades = sorted(self.ciudades_df['Display'].tolist())
        
        self.current_scenario = 'Scenario_Actual'
        self.is_door = True
        self.origen_coord = None
        self.destino_coord = None
        
        self.bridge = WebBridge()
        self.bridge.map_clicked.connect(self.on_map_clicked)
        self.channel = QWebChannel()
        self.channel.registerObject("backend", self.bridge)

        self.setup_ui()
        self.apply_dark_theme()
        
        self.refresh_spaceport_lists()
        self.toggle_mode()
        self.update_map()
        # Initial placeholder for the booster tab — actual map is drawn after
        # the user computes a route.
        self._set_booster_placeholder()
        
        self._booster_data_cache = None
        from PySide6.QtCore import QTimer
        QTimer.singleShot(300, self._precompute_booster_data)

    def apply_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #0b0f19; color: #f3f4f6; font-family: 'Segoe UI', sans-serif; }
            QGroupBox { border: 1px solid #374151; margin-top: 15px; border-radius: 4px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px 0 3px; color: #93c5fd; }
            QLabel { color: #9ca3af; font-size: 13px; }
            QRadioButton { color: #f3f4f6; font-size: 14px; }
            QComboBox { background-color: #1f2937; color: white; border: 1px solid #374151; padding: 6px; border-radius: 4px; }
            QComboBox::drop-down { border: 0px; }
            QComboBox:disabled { background-color: #374151; color: #9ca3af; }
            QPushButton { background-color: #3b82f6; color: white; font-weight: bold; border-radius: 4px; padding: 10px; font-size: 14px; }
            QPushButton:hover { background-color: #2563eb; }
            QTextBrowser { background-color: #111827; border: 1px solid #374151; border-radius: 4px; padding: 10px; }
            QSplitter::handle { background-color: #1f2937; margin: 2px; border-radius: 2px;}
            #switch_left, #switch_right { background-color: #1f2937; color: #9ca3af; border: 1px solid #374151; padding: 10px 16px; font-weight: bold; margin: 0px; text-align: center; }
            #switch_left { border-top-left-radius: 6px; border-bottom-left-radius: 6px; border-right: none; }
            #switch_right { border-top-right-radius: 6px; border-bottom-right-radius: 6px; border-left: none; }
            #switch_left::indicator, #switch_right::indicator { width: 0px; height: 0px; background: none; border: none; }
            #switch_left:checked, #switch_right:checked { background-color: #3b82f6; color: white; }
            QTabWidget::pane { border: 1px solid #374151; border-radius: 4px; }
            QTabBar::tab { background: #1f2937; color: #9ca3af; border: 1px solid #374151; padding: 8px 15px; border-top-left-radius: 4px; border-top-right-radius: 4px; }
            QTabBar::tab:selected { background: #3b82f6; color: white; font-weight: bold; }
            QSlider::groove:horizontal { background: #374151; height: 6px; border-radius: 3px; }
            QSlider::handle:horizontal { background: #3b82f6; width: 14px; height: 14px; margin: -4px 0; border-radius: 7px; }
            QSlider::sub-page:horizontal { background: #3b82f6; border-radius: 3px; }
        """)

    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        splitter = QSplitter(Qt.Vertical)
        
        self.map_view = QWebEngineView()
        self.tabs_visuals = QTabWidget()
        
        self.top5_browser = QTextBrowser()
        self.top5_browser.setHtml("<p style='color: #9ca3af; padding: 10px;'>Top 5 Pareto routes summary will appear here...</p>")
        
        self.plot_view = QWebEngineView()   # Spaceport selection map (2D, bottom)
        self.dash_view = QWebEngineView() 
        self.abort_view = QWebEngineView()   # 4a pestaña: analisis de aborto punto a punto
        self.booster_view = QWebEngineView() # 5a pestaña: retorno del booster (IAC)
        
        for view in [self.map_view, self.plot_view, self.dash_view, self.abort_view, self.booster_view]:
            view.settings().setAttribute(QWebEngineSettings.LocalContentCanAccessRemoteUrls, True)
            view.settings().setAttribute(QWebEngineSettings.LocalContentCanAccessFileUrls, True)
            
        self.plot_view.page().setWebChannel(self.channel)

        # Placeholder for the upper (Top 5) map until a route is computed
        self.map_view.setHtml(
            "<body style='background:#0f172a;color:#94a3b8;font-family:sans-serif;"
            "display:flex;align-items:center;justify-content:center;height:100%;margin:0'>"
            "<div style='text-align:center'>🛰️ Compute a route to see the <b>Top 5</b><br>"
            "<span style='font-size:12px'>the optimal one is shown with abort coverage</span></div></body>")
        
        self.tabs_visuals.addTab(self.plot_view, "🛰️ Spaceport Selection")
        self.tabs_visuals.addTab(self.top5_browser, "🏆 Top 5 Summary")
        self.tabs_visuals.addTab(self.dash_view, "📊 Telemetry")
        self.tabs_visuals.addTab(self.abort_view, "🛟 Abort Analysis")
        self.tabs_visuals.addTab(self.booster_view, "🚀 Booster Return")
        
        splitter.addWidget(self.map_view)
        splitter.addWidget(self.tabs_visuals)
        splitter.setSizes([450, 350])
        main_layout.addWidget(splitter, stretch=2)
        
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        control_layout.setAlignment(Qt.AlignTop)
        
        title = QLabel("SpaceLiner Mission Designer")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #ffffff; margin-bottom: 10px;")
        control_layout.addWidget(title)
        
        top_options_layout = QHBoxLayout()
        
        scenario_group = QGroupBox("Infrastructure Scenario")
        scenario_layout = QHBoxLayout(scenario_group)
        scenario_layout.setSpacing(0) 
        scenario_layout.setContentsMargins(15, 15, 15, 15)
        
        self.radio_actual = QRadioButton("🌍 Actual Scenario")
        self.radio_actual.setObjectName("switch_left")
        self.radio_optimista = QRadioButton("🔮 Optimistic Scenario")
        self.radio_optimista.setObjectName("switch_right")
        self.radio_actual.setChecked(True)
        
        self.scenario_btn_group = QButtonGroup(self)
        self.scenario_btn_group.addButton(self.radio_actual)
        self.scenario_btn_group.addButton(self.radio_optimista)
        self.scenario_btn_group.buttonClicked.connect(self.on_scenario_changed)
        
        scenario_layout.addWidget(self.radio_actual)
        scenario_layout.addWidget(self.radio_optimista)
        top_options_layout.addWidget(scenario_group)

        mode_group = QGroupBox("Analysis Mode")
        mode_layout = QHBoxLayout(mode_group)
        mode_layout.setSpacing(0) 
        mode_layout.setContentsMargins(15, 15, 15, 15)
        
        self.radio_door = QRadioButton("🏙️ Door-to-Door")
        self.radio_door.setObjectName("switch_left")
        self.radio_port = QRadioButton("🚀 Port-to-Port")
        self.radio_port.setObjectName("switch_right")
        self.radio_door.setChecked(True)
        
        self.mode_btn_group = QButtonGroup(self)
        self.mode_btn_group.addButton(self.radio_door)
        self.mode_btn_group.addButton(self.radio_port)
        self.mode_btn_group.buttonClicked.connect(self.toggle_mode)
        
        mode_layout.addWidget(self.radio_door)
        mode_layout.addWidget(self.radio_port)
        top_options_layout.addWidget(mode_group)
        
        control_layout.addLayout(top_options_layout)
        
        route_group = QGroupBox("Route Configuration (Click on map to select)")
        route_layout = QVBoxLayout(route_group)
        self.legend_label = QLabel(
            "<div style='font-size: 13px; margin-bottom: 8px; margin-top: 5px; text-align: center;'>"
            "<span style='color: #10b981;'>●</span> Both &nbsp;&nbsp;"
            "<span style='color: #ef4444;'>●</span> Launch Only &nbsp;&nbsp;"
            "<span style='color: #3b82f6;'>●</span> Land Only"
            "</div>"
        )
        route_layout.addWidget(self.legend_label)

        self.label_origen = QLabel("Origin City:")
        self.label_destino = QLabel("Destination City:")
        
        self.combo_origen = QComboBox()
        self.combo_destino = QComboBox()
        for combo in [self.combo_origen, self.combo_destino]:
            combo.setEditable(True)
            combo.setInsertPolicy(QComboBox.NoInsert)
            comp = combo.completer()
            comp.setCompletionMode(QCompleter.PopupCompletion)
            comp.setFilterMode(Qt.MatchContains)
            comp.setCaseSensitivity(Qt.CaseInsensitive)
        
        self.combo_origen.currentTextChanged.connect(self.on_origen_changed)
        self.combo_destino.currentTextChanged.connect(self.on_destino_changed)
        
        route_layout.addWidget(self.label_origen)
        route_layout.addWidget(self.combo_origen)
        route_layout.addWidget(self.label_destino)
        route_layout.addWidget(self.combo_destino)
        
        transport_layout = QHBoxLayout()
        transport_layout.setContentsMargins(0, 10, 0, 0)
        
        layout_trans_ori = QVBoxLayout()
        self.label_trans_ori = QLabel("Origin Transport:")
        self.combo_trans_ori = QComboBox()
        self.combo_trans_ori.addItems(["Economy Class (Baseline)", "Business Class", "First Class (Premium)"])
        self.combo_trans_ori.setCurrentIndex(2)
        layout_trans_ori.addWidget(self.label_trans_ori)
        layout_trans_ori.addWidget(self.combo_trans_ori)
        
        layout_trans_des = QVBoxLayout()
        self.label_trans_des = QLabel("Destination Transport:")
        self.combo_trans_des = QComboBox()
        self.combo_trans_des.addItems(["Economy Class (Baseline)", "Business Class", "First Class (Premium)"])
        self.combo_trans_des.setCurrentIndex(2)
        layout_trans_des.addWidget(self.label_trans_des)
        layout_trans_des.addWidget(self.combo_trans_des)
        
        transport_layout.addLayout(layout_trans_ori)
        transport_layout.addLayout(layout_trans_des)
        
        route_layout.addLayout(transport_layout)
        control_layout.addWidget(route_group)
        
        weights_group = QGroupBox("Pareto Optimization Weights")
        weights_layout = QVBoxLayout(weights_group)
        weights_layout.setContentsMargins(15, 10, 15, 10)
        weights_layout.setSpacing(5)

        self.sliders = {}
        weight_params = [
            ("pop", "Pop. Disturbance (EPD):", 8),
            ("time", "Travel Time:", 2),
            ("heat", "Peak Heat Flux:", 1),
            ("fuel", "Propellant (Energy):", 1)
        ]

        for key, label_text, default_val in weight_params:
            row_layout = QHBoxLayout()
            lbl = QLabel(label_text)
            lbl.setFixedWidth(140)
            
            slider = QSlider(Qt.Horizontal)
            slider.setMinimum(0)
            slider.setMaximum(10)
            slider.setValue(default_val)
            slider.setTickPosition(QSlider.TicksBelow)
            slider.setTickInterval(1)
            
            val_lbl = QLabel(str(default_val))
            val_lbl.setFixedWidth(20)
            val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            
            slider.valueChanged.connect(lambda val, l=val_lbl: l.setText(str(val)))
            
            row_layout.addWidget(lbl)
            row_layout.addWidget(slider)
            row_layout.addWidget(val_lbl)
            
            weights_layout.addLayout(row_layout)
            self.sliders[key] = slider
            
        control_layout.addWidget(weights_group)
        
        self.btn_calc = QPushButton("Calculate Trajectory & Physics")
        self.btn_calc.clicked.connect(self.run_simulation)
        control_layout.addWidget(self.btn_calc)
        
        results_group = QGroupBox("Optimal Mission Profile")
        results_layout = QVBoxLayout(results_group)
        self.results_browser = QTextBrowser()
        self.results_browser.setMinimumHeight(300) 
        self.results_browser.setHtml("<p style='color: #9ca3af; padding: 5px;'>Results will appear here...</p>")
        results_layout.addWidget(self.results_browser)
        control_layout.addWidget(results_group, stretch=1)
        main_layout.addWidget(control_panel, stretch=1)

    def refresh_spaceport_lists(self):
        valid_df = self.spaceports_df[self.spaceports_df[self.current_scenario] == 'YES']
        self.lista_origenes = valid_df[valid_df['Can_Takeoff_Vertical'] == 'YES'].sort_values('Display')['Display'].tolist()
        self.lista_destinos = valid_df[valid_df['Can_Land_Horizontal'] == 'YES'].sort_values('Display')['Display'].tolist()

    def clear_results(self):
        self.results_browser.setHtml("<p style='color: #9ca3af; padding: 5px;'>Results will appear here...</p>")
        self.top5_browser.setHtml("<p style='color: #9ca3af; padding: 10px;'>Top 5 Pareto routes summary will appear here...</p>")
        self.init_plotly_placeholder()

    def on_scenario_changed(self, *args):
        self.current_scenario = 'Scenario_Actual' if self.radio_actual.isChecked() else 'Scenario_Optimista'
        self.refresh_spaceport_lists()
        self.toggle_mode() 
        self.update_map()
        self.clear_results()

    def toggle_mode(self, *args):
        self.is_door = self.radio_door.isChecked()
        
        if self.is_door:
            self.label_origen.setText("Origin City (Door-to-Door):")
            self.label_destino.setText("Destination City (Door-to-Door):")
            self.combo_trans_ori.setEnabled(True)
            self.combo_trans_des.setEnabled(True)
        else:
            self.label_origen.setText("Origin Spaceport (Requires Vertical Launch):")
            self.label_destino.setText("Destination Spaceport (Requires Horizontal Landing):")
            self.combo_trans_ori.setEnabled(False)
            self.combo_trans_des.setEnabled(False)
        
        self.combo_origen.blockSignals(True)
        self.combo_destino.blockSignals(True)
        
        self.combo_origen.clear()
        self.combo_destino.clear()
        
        if self.is_door:
            self.combo_origen.addItems([""] + self.lista_ciudades)
            self.combo_destino.addItems([""] + self.lista_ciudades) 
        else:
            self.combo_origen.addItems([""] + self.lista_origenes)
            self.combo_destino.addItems([""] + self.lista_destinos)
            
        self.combo_origen.setCurrentIndex(0)
        self.combo_destino.setCurrentIndex(0)
        
        self.combo_origen.setCurrentText("")
        self.combo_destino.setCurrentText("")
        
        self.origen_coord = None
        self.destino_coord = None
        
        self.combo_origen.blockSignals(False)
        self.combo_destino.blockSignals(False)
        
        self.update_map()
        self.clear_results()

    def get_closest_location(self, lat, lng, is_origin):
        if self.is_door:
            lats = np.radians(self.ciudades_df['lat'].values)
            lons = np.radians(self.ciudades_df['lng'].values)
            lat_r = np.radians(lat)
            lon_r = np.radians(lng)
            
            dlat = lats - lat_r
            dlon = lons - lon_r
            a = np.sin(dlat/2)**2 + np.cos(lats) * np.cos(lat_r) * np.sin(dlon/2)**2
            c = 2 * np.arcsin(np.sqrt(a))
            return self.ciudades_df.iloc[np.argmin(c)]['Display']
        else:
            constraint = 'Can_Takeoff_Vertical' if is_origin else 'Can_Land_Horizontal'
            valid_df = self.spaceports_df[
                (self.spaceports_df[constraint] == 'YES') & 
                (self.spaceports_df[self.current_scenario] == 'YES')
            ]
            if valid_df.empty: return ""
            dist = (valid_df['Lat'] - lat)**2 + (valid_df['Lon'] - lng)**2
            return valid_df.loc[dist.idxmin()]['Display']

    def on_map_clicked(self, lat, lng):
        if self.origen_coord is None:
            self.combo_origen.setCurrentText(self.get_closest_location(lat, lng, True))
        elif self.destino_coord is None:
            self.combo_destino.setCurrentText(self.get_closest_location(lat, lng, False))
        else:
            self.combo_destino.blockSignals(True)
            self.combo_destino.setCurrentIndex(-1)
            self.destino_coord = None
            self.combo_destino.blockSignals(False)
            self.combo_origen.setCurrentText(self.get_closest_location(lat, lng, True))

    def on_origen_changed(self, name=None):
        if not name: name = self.combo_origen.currentText()
        if not name: 
            self.origen_coord = None
        else:
            if self.is_door:
                matches = self.ciudades_df[self.ciudades_df['Display'] == name]
                if not matches.empty:
                    self.origen_coord = (matches.iloc[0]['lat'], matches.iloc[0]['lng'])
                else: return 
            else:
                try:
                    row = self.spaceports_df[self.spaceports_df['Display'] == name].iloc[0]
                except IndexError:
                    return
                if str(row['Can_Takeoff_Vertical']).upper() != 'YES':
                    snapped = self.get_closest_location(row['Lat'], row['Lon'], True)
                    if snapped:
                        self.combo_origen.blockSignals(True)
                        self.combo_origen.setCurrentText(snapped)
                        self.combo_origen.blockSignals(False)
                        row = self.spaceports_df[self.spaceports_df['Display'] == snapped].iloc[0]
                    else:
                        QMessageBox.warning(self, "Invalid spaceport",
                            f"'{name}' cannot launch vertically and no compatible "
                            "spaceport is available in the active scenario.")
                        self.origen_coord = None
                        return
                self.origen_coord = (row['Lat'], row['Lon'])
        self.update_map()
        self.clear_results()

    def on_destino_changed(self, name=None):
        if not name: name = self.combo_destino.currentText()
        if not name:
            self.destino_coord = None
        else:
            if self.is_door:
                matches = self.ciudades_df[self.ciudades_df['Display'] == name]
                if not matches.empty:
                    self.destino_coord = (matches.iloc[0]['lat'], matches.iloc[0]['lng'])
                else: return
            else:
                try:
                    row = self.spaceports_df[self.spaceports_df['Display'] == name].iloc[0]
                except IndexError:
                    return
                if str(row['Can_Land_Horizontal']).upper() != 'YES':
                    snapped = self.get_closest_location(row['Lat'], row['Lon'], False)
                    if snapped:
                        self.combo_destino.blockSignals(True)
                        self.combo_destino.setCurrentText(snapped)
                        self.combo_destino.blockSignals(False)
                        row = self.spaceports_df[self.spaceports_df['Display'] == snapped].iloc[0]
                    else:
                        QMessageBox.warning(self, "Invalid spaceport",
                            f"'{name}' cannot land horizontally and no compatible "
                            "spaceport is available in the active scenario.")
                        self.destino_coord = None
                        return
                self.destino_coord = (row['Lat'], row['Lon'])
        self.update_map()
        self.clear_results()

    # ======================================================================
    #  MAPA 2D "PLANO 3D" (Plotly geo) — SOLO ruta elegida + cobertura aborto
    # ======================================================================
    @staticmethod
    def _split_antimeridian(lats, lons):
        """Inserta NaN donde la longitud cruza el antimeridiano (evita la
        linea horizontal que cruza el mapa)."""
        out_lat, out_lon = [], []
        for i in range(len(lats)):
            if i > 0 and abs(float(lons[i]) - float(lons[i-1])) > 180.0:
                out_lat.append(float("nan")); out_lon.append(float("nan"))
            out_lat.append(float(lats[i])); out_lon.append(float(lons[i]))
        return out_lat, out_lon

    @staticmethod
    def _abort_segments(lats, lons, covered):
        """Parte la ruta en segmentos CUBIERTO / BLACKOUT (con cortes NaN y
        rompiendo en el antimeridiano)."""
        cov_lat, cov_lon, bl_lat, bl_lon = [], [], [], []
        for i in range(1, len(lats)):
            if abs(float(lons[i]) - float(lons[i-1])) > 180.0:
                continue  # no dibujar el segmento que cruza el antimeridiano
            seg_cov = True if covered is None else (bool(covered[i-1]) and bool(covered[i]))
            tl, to = (cov_lat, cov_lon) if seg_cov else (bl_lat, bl_lon)
            tl.extend([float(lats[i-1]), float(lats[i]), float("nan")])
            to.extend([float(lons[i-1]), float(lons[i]), float("nan")])
        return cov_lat, cov_lon, bl_lat, bl_lon

    def render_route_map_2d(self, top_5, eval_trajectories, telemetry_batch):
        name0 = top_5[0][0]
        traj = eval_trajectories[name0]
        tel = telemetry_batch[name0]
        lats = traj['Lat'].to_numpy(float)
        lons = traj['Lon'].to_numpy(float)

        covered = tel.get('Abort_Covered_Array', None)
        has_abort = covered is not None and len(covered) == len(lats)

        fig = go.Figure()

        # --- las OTRAS rutas del top 5 (líneas secundarias, debajo de la mejor) ---
        for k in range(1, len(top_5)):
            try:
                tj = eval_trajectories[top_5[k][0]]
                s2_lat, s2_lon = self._split_antimeridian(tj['Lat'].to_numpy(float), tj['Lon'].to_numpy(float))
                fig.add_trace(go.Scattergeo(lat=s2_lat, lon=s2_lon, mode='lines',
                    line=dict(width=1.5, color='rgba(148,163,184,0.55)'),
                    name='Other routes (top 5)', showlegend=(k == 1), hoverinfo='skip'))
            except Exception:
                pass

        # --- ruta elegida, coloreada por cobertura de aborto ---
        if has_abort:
            cov_lat, cov_lon, bl_lat, bl_lon = self._abort_segments(lats, lons, covered)
            fig.add_trace(go.Scattergeo(lat=cov_lat, lon=cov_lon, mode='lines',
                line=dict(width=4, color='#22c55e'), name='Abort covered', hoverinfo='skip'))
            if bl_lat:
                fig.add_trace(go.Scattergeo(lat=bl_lat, lon=bl_lon, mode='lines',
                    line=dict(width=4, color='#ef4444'), name='No coverage (blackout)', hoverinfo='skip'))
            import numpy as _np
            cov_pct = float(_np.mean(covered)) * 100.0
            gap = tel.get('Abort_MaxGap_Total_km', tel.get('Abort_MaxGap_Runway_km', 0.0))
            title = f"Top 5 routes · optimal: abort coverage {cov_pct:.0f}%  (max blackout {gap:.0f} km)"
        else:
            s_lat, s_lon = self._split_antimeridian(lats, lons)
            fig.add_trace(go.Scattergeo(lat=s_lat, lon=s_lon, mode='lines',
                line=dict(width=4, color='#f59e0b'), name='Selected route', hoverinfo='skip'))
            title = "Top 5 routes (optimal highlighted)"

        # --- transporte terrestre (door-to-door) ---
        if self.is_door and self.origen_coord and self.destino_coord:
            fig.add_trace(go.Scattergeo(lat=[self.origen_coord[0], float(lats[0])],
                lon=[self.origen_coord[1], float(lons[0])], mode='lines',
                line=dict(width=2, color='#cbd5e1', dash='dash'), name='Ground transport', hoverinfo='skip'))
            fig.add_trace(go.Scattergeo(lat=[float(lats[-1]), self.destino_coord[0]],
                lon=[float(lons[-1]), self.destino_coord[1]], mode='lines',
                line=dict(width=2, color='#cbd5e1', dash='dash'), showlegend=False, hoverinfo='skip'))

        # --- marcadores ---
        def _mk(lat, lon, text, color, size=9, symbol='circle'):
            fig.add_trace(go.Scattergeo(lat=[lat], lon=[lon], mode='markers',
                marker=dict(size=size, color=color, symbol=symbol, line=dict(width=1, color='#0f172a')),
                text=[text], hoverinfo='text', showlegend=False))

        if self.origen_coord: _mk(self.origen_coord[0], self.origen_coord[1], 'Origin', '#f87171')
        if self.destino_coord: _mk(self.destino_coord[0], self.destino_coord[1], 'Destination', '#60a5fa')
        _mk(float(lats[0]), float(lons[0]), 'Launch spaceport', '#ef4444', 12, 'triangle-up')
        _mk(float(lats[-1]), float(lons[-1]), 'Landing spaceport', '#3b82f6', 12, 'triangle-down')
        try:
            bi, mi = int(tel['Beco_Idx']), int(tel['Meco_Idx'])
            _mk(float(lats[bi]), float(lons[bi]), f"BECO  {traj['Alt_km'].iloc[bi]:.0f} km", '#f59e0b', 10, 'triangle-up')
            _mk(float(lats[mi]), float(lons[mi]), f"MECO  {traj['Alt_km'].iloc[mi]:.0f} km, {traj['Vel_mps'].iloc[mi]/1000.0:.1f} km/s", '#a855f7', 10, 'triangle-up')
        except Exception:
            pass
        try:
            import numpy as _np2
            ih = int(_np2.argmax(tel['Heat_Array']))
            _mk(float(lats[ih]), float(lons[ih]), f"Max heat {tel['Max_HeatFlux_MWm2']:.2f} MW/m2", '#fb7185', 10)
        except Exception:
            pass

        # --- estilo "plano 3D": Natural Earth, tema oscuro ---
        fig.update_geos(
            projection_type='natural earth',
            showcoastlines=True, coastlinecolor='#334155',
            showland=True, landcolor='#1e293b',
            showocean=True, oceancolor='#0b1220',
            showcountries=True, countrycolor='#243043',
            showframe=False, bgcolor='rgba(0,0,0,0)',
            lataxis=dict(showgrid=True, gridcolor='#1f2937'),
            lonaxis=dict(showgrid=True, gridcolor='#1f2937'),
        )
        # Rótulo de autodiagnóstico: indica SIEMPRE el estado de la cobertura de aborto
        if has_abort:
            status = f"✔ Abort coverage active — green=covered · red=blackout"
            status_color = '#22c55e'
        else:
            status = "⚠ Abort coverage NOT available (abort_analysis.py missing in Code/ or not computed?)"
            status_color = '#f59e0b'
        fig.add_annotation(text=status, xref='paper', yref='paper', x=0.99, y=0.99,
                           xanchor='right', yanchor='top', showarrow=False,
                           font=dict(color=status_color, size=11),
                           bgcolor='rgba(15,23,42,0.75)', bordercolor=status_color, borderwidth=1)

        fig.update_layout(
            title=dict(text=title, font=dict(color='#e5e7eb', size=14), x=0.02),
            paper_bgcolor='#0f172a', geo=dict(bgcolor='rgba(0,0,0,0)'),
            margin=dict(l=0, r=0, t=34, b=0),
            legend=dict(font=dict(color='#e5e7eb', size=11), bgcolor='rgba(15,23,42,0.65)',
                        x=0.01, y=0.02, xanchor='left', yanchor='bottom'),
        )

        path = os.path.join(self.temp_dir, "map2d_route.html")
        fig.write_html(path, include_plotlyjs=True, full_html=True)
        self.map_view.setUrl(QUrl.fromLocalFile(path))

    @staticmethod
    def _dest_point(lat, lon, bearing_deg, dist_km):
        """Punto destino sobre la esfera dados rumbo y distancia (para dibujar huellas)."""
        import math as _m
        R = 6371.0
        d = dist_km / R
        br = _m.radians(bearing_deg); la1 = _m.radians(lat); lo1 = _m.radians(lon)
        la2 = _m.asin(_m.sin(la1) * _m.cos(d) + _m.cos(la1) * _m.sin(d) * _m.cos(br))
        lo2 = lo1 + _m.atan2(_m.sin(br) * _m.sin(d) * _m.cos(la1),
                             _m.cos(d) - _m.sin(la1) * _m.sin(la2))
        return _m.degrees(la2), (_m.degrees(lo2) + 540.0) % 360.0 - 180.0

    @staticmethod
    def _heading(lat1, lon1, lat2, lon2):
        """Rumbo inicial (grados) del gran círculo de 1 a 2."""
        import math as _m
        p1, p2 = _m.radians(lat1), _m.radians(lat2)
        dl = _m.radians(lon2 - lon1)
        x = _m.sin(dl) * _m.cos(p2)
        y = _m.cos(p1) * _m.sin(p2) - _m.sin(p1) * _m.cos(p2) * _m.cos(dl)
        return (_m.degrees(_m.atan2(x, y)) + 360.0) % 360.0

    def render_abort_map(self, top_5, eval_trajectories, telemetry_batch):
        """4a pestaña: ruta elegida + analisis de aborto punto a punto (huellas de
        alcance muestreadas y sitio de aterrizaje marcado cuando lo hay)."""
        import math as _m
        name0 = top_5[0][0]
        traj = eval_trajectories[name0]; tel = telemetry_batch[name0]
        lats = traj['Lat'].to_numpy(float); lons = traj['Lon'].to_numpy(float)
        n = len(lats)

        covered = tel.get('Abort_Covered_Array', None)
        reach = tel.get('Abort_Reach_km_Array', None)
        site_lat = tel.get('Abort_NearestSite_Lat', None)
        site_lon = tel.get('Abort_NearestSite_Lon', None)
        nearest = tel.get('Abort_NearestSite', None)
        has_abort = covered is not None and reach is not None and len(covered) == n

        fig = go.Figure()

        # --- huellas de cobertura en puntos muestreados ---
        n_samples = 14
        drew_site_legend = False
        if has_abort:
            idxs = np.linspace(1, n - 2, n_samples).astype(int)
            for k in idxs:
                rmax = float(reach[k])
                if rmax <= 1.0:
                    continue
                rd = min(rmax, 2500.0)                 # cap visual para legibilidad
                ac = max(rd * 0.25, 30.0)              # semieje cross-range (crossrange_ratio)
                j = min(k + 1, n - 1)
                hdg = self._heading(lats[k], lons[k], lats[j], lons[j])
                cov = bool(covered[k])
                elat, elon = [], []
                for t in np.linspace(0, 2 * _m.pi, 37):
                    along = rd * _m.cos(t); cross = ac * _m.sin(t)
                    brg = hdg + _m.degrees(_m.atan2(cross, along))
                    dist = _m.hypot(along, cross)
                    pla, plo = self._dest_point(lats[k], lons[k], brg, dist)
                    elat.append(pla); elon.append(plo)
                fill = 'rgba(34,197,94,0.10)' if cov else 'rgba(245,158,11,0.10)'
                line = 'rgba(34,197,94,0.55)' if cov else 'rgba(245,158,11,0.55)'
                fig.add_trace(go.Scattergeo(lat=elat, lon=elon, mode='lines',
                    line=dict(width=1, color=line), fill='toself', fillcolor=fill,
                    hoverinfo='text', text=[f"Reach {rmax:.0f} km — {'cubierto' if cov else 'sin sitio'}"],
                    showlegend=False))
                # punto muestreado
                fig.add_trace(go.Scattergeo(lat=[lats[k]], lon=[lons[k]], mode='markers',
                    marker=dict(size=5, color='#e5e7eb'), hoverinfo='skip', showlegend=False))
                # sitio de aterrizaje + linea (si lo hay)
                if cov and site_lat is not None and not np.isnan(site_lat[k]):
                    fig.add_trace(go.Scattergeo(lat=[lats[k], site_lat[k]], lon=[lons[k], site_lon[k]],
                        mode='lines', line=dict(width=1.2, color='#22c55e', dash='dot'),
                        hoverinfo='skip', showlegend=False))
                    site_name = (nearest[k] if nearest is not None and k < len(nearest) and nearest[k] else "Landing site")
                    fig.add_trace(go.Scattergeo(lat=[site_lat[k]], lon=[site_lon[k]], mode='markers',
                        marker=dict(size=10, color='#22c55e', symbol='star', line=dict(width=1, color='#0f172a')),
                        name='Landing site',
                        text=[f"<b>{site_name}</b><br>reach from abort: {float(reach[k]):.0f} km"],
                        hoverinfo='text',
                        showlegend=(not drew_site_legend)))
                    drew_site_legend = True

        # --- ruta coloreada por cobertura (encima) ---
        if has_abort:
            cov_lat, cov_lon, bl_lat, bl_lon = self._abort_segments(lats, lons, covered)
            fig.add_trace(go.Scattergeo(lat=cov_lat, lon=cov_lon, mode='lines',
                line=dict(width=3.5, color='#22c55e'), name='Abort covered', hoverinfo='skip'))
            if bl_lat:
                fig.add_trace(go.Scattergeo(lat=bl_lat, lon=bl_lon, mode='lines',
                    line=dict(width=3.5, color='#ef4444'), name='No coverage (blackout)', hoverinfo='skip'))
            cov_pct = float(np.mean(covered)) * 100.0
            gap = tel.get('Abort_MaxGap_Total_km', 0.0)
            title = f"Abort analysis — coverage {cov_pct:.0f}%  (max blackout {gap:.0f} km)"
            status = "✔ Per-point abort footprints (green=site reachable, orange=blackout)"
            scolor = '#22c55e'
        else:
            s_lat, s_lon = self._split_antimeridian(lats, lons)
            fig.add_trace(go.Scattergeo(lat=s_lat, lon=s_lon, mode='lines',
                line=dict(width=3.5, color='#f59e0b'), name='Selected route', hoverinfo='skip'))
            title = "Abort analysis"
            status = "⚠ Abort coverage data not available for this route"
            scolor = '#f59e0b'

        fig.update_geos(projection_type='natural earth',
            showcoastlines=True, coastlinecolor='#334155', showland=True, landcolor='#1e293b',
            showocean=True, oceancolor='#0b1220', showcountries=True, countrycolor='#243043',
            showframe=False, bgcolor='rgba(0,0,0,0)',
            lataxis=dict(showgrid=True, gridcolor='#1f2937'), lonaxis=dict(showgrid=True, gridcolor='#1f2937'))
        fig.add_annotation(text=status, xref='paper', yref='paper', x=0.99, y=0.99,
            xanchor='right', yanchor='top', showarrow=False, font=dict(color=scolor, size=11),
            bgcolor='rgba(15,23,42,0.75)', bordercolor=scolor, borderwidth=1)
        fig.update_layout(title=dict(text=title, font=dict(color='#e5e7eb', size=14), x=0.02),
            paper_bgcolor='#0f172a', geo=dict(bgcolor='rgba(0,0,0,0)'), margin=dict(l=0, r=0, t=34, b=0),
            legend=dict(font=dict(color='#e5e7eb', size=11), bgcolor='rgba(15,23,42,0.65)',
                        x=0.01, y=0.02, xanchor='left', yanchor='bottom'))

        path = os.path.join(self.temp_dir, "map_abort.html")
        fig.write_html(path, include_plotlyjs=True, full_html=True)
        self.abort_view.setUrl(QUrl.fromLocalFile(path))

    def _precompute_booster_data(self):
        """Pre-computa analyze_all_launch_sites() y lo cachea. Llamado desde
        __init__ con un QTimer para no bloquear el arranque de la ventana."""
        try:
            import booster_return as br
            self._booster_data_cache = br.analyze_all_launch_sites()
        except Exception as e:
            print(f"Booster precompute failed: {e}")
            self._booster_data_cache = None

    def _set_booster_placeholder(self, summary_text: str = ""):
        """Instruction screen for the Booster Return tab when no route is yet computed."""
        body = f"""
        <body style='background:#0f172a;color:#e2e8f0;font-family:-apple-system,system-ui,sans-serif;
                     display:flex;align-items:center;justify-content:center;height:100%;margin:0'>
          <div style='text-align:center;max-width:560px;padding:30px'>
            <div style='font-size:56px;margin-bottom:14px'>🚀</div>
            <h2 style='margin:0 0 10px 0;font-weight:600;color:#e5e7eb'>Booster return analysis</h2>
            <p style='color:#94a3b8;font-size:14px;line-height:1.55;margin:0 0 22px 0'>
              Compute a route first. Once a route is selected, this tab shows the
              ascent track, the BECO (separation) point, the booster's reachable
              footprint and the recommended landing runway (RTLS or remote
              airport) via in-air capturing.
            </p>
            {summary_text}
          </div>
        </body>"""
        self.booster_view.setHtml(body)

    def render_booster_map(self, top_5=None, eval_trajectories=None, telemetry_batch=None):
        """5th tab: booster return via in-air capturing (IAC).

        Shows, for the selected (top-1) route: the SpaceLiner ascent ground track
        coloured in cyan, the BECO point (booster separation), the booster's
        return footprint as a circle of radius f_p around BECO, and the
        recommended landing runway — RTLS to the launch site if possible, or a
        remote IATA airport reached via in-air capturing otherwise.

        Without a computed route the tab shows an instruction screen with a
        short global-coverage summary in text form, instead of a busy map.
        """
        import math as _m
        try:
            import booster_return as br
        except ImportError:
            self.booster_view.setHtml(
                "<body style='background:#0f172a;color:#94a3b8;font-family:sans-serif;"
                "display:flex;align-items:center;justify-content:center;height:100%;margin:0'>"
                "<div style='text-align:center'>🚀 <b>Booster Return</b> module not available<br>"
                "<span style='font-size:12px'>booster_return.py missing in Code/</span></div></body>")
            return

        # Use cached result if available; otherwise compute now (first run).
        if self._booster_data_cache is not None:
            data = self._booster_data_cache
        else:
            try:
                data = br.analyze_all_launch_sites()
                self._booster_data_cache = data
            except Exception as e:
                self.booster_view.setHtml(
                    f"<body style='background:#0f172a;color:#94a3b8;font-family:sans-serif;padding:20px'>"
                    f"<h3 style='color:#f59e0b'>🚀 Booster Return — error</h3><pre>{e}</pre></body>")
                return

        results = data["results"]
        nR = sum(1 for r in results if r["rtls"])
        nN = sum(1 for r in results if r["landing_name"] is None)
        nA = len(results) - nR - nN

        # ---------- No route yet: clean instruction screen ----------
        if not (top_5 and eval_trajectories):
            summary = (f"<div style='display:inline-block;background:#1e293b;border:1px solid #334155;"
                       f"border-radius:8px;padding:14px 18px;text-align:left;font-size:13px;"
                       f"color:#cbd5e1;line-height:1.7'>"
                       f"<div style='color:#94a3b8;font-size:11px;text-transform:uppercase;"
                       f"letter-spacing:1px;margin-bottom:6px'>Global coverage of IAC</div>"
                       f"<div><span style='color:#22c55e;font-weight:600'>● {nR}</span> launch sites with RTLS</div>"
                       f"<div><span style='color:#f59e0b;font-weight:600'>● {nA}</span> with a remote runway in footprint</div>"
                       f"<div><span style='color:#ef4444;font-weight:600'>● {nN}</span> with no runway in footprint</div>"
                       f"<div style='margin-top:8px;color:#64748b;font-size:11px'>(total: {len(results)} launch sites)</div>"
                       f"</div>")
            self._set_booster_placeholder(summary)
            return

        # ---------- Route is computed: build the route-centric map ----------
        # 1) Identify the launch site by COORDINATES of the first point of the
        #    top-1 trajectory (robust: doesn't depend on string matching).
        traj_name = top_5[0][0]
        if traj_name not in eval_trajectories:
            traj_name = next(iter(eval_trajectories))
        traj = eval_trajectories[traj_name]
        tlat = traj["Lat"].to_numpy(float)
        tlon = traj["Lon"].to_numpy(float)
        launch_lat = float(tlat[0])
        launch_lon = float(tlon[0])

        # Find the closest launch site in the booster_return database.
        def _gc_dist_km(lat1, lon1, lat2, lon2):
            R = 6371.0
            d2r = _m.pi / 180.0
            la1, la2 = lat1 * d2r, lat2 * d2r
            dla = (lat2 - lat1) * d2r
            dlo = (lon2 - lon1) * d2r
            a = (_m.sin(dla / 2) ** 2
                 + _m.cos(la1) * _m.cos(la2) * _m.sin(dlo / 2) ** 2)
            return 2 * R * _m.asin(min(1.0, _m.sqrt(a)))

        chosen, best_d = None, float("inf")
        for r in results:
            d = _gc_dist_km(launch_lat, launch_lon, r["launch_lat"], r["launch_lon"])
            if d < best_d:
                best_d, chosen = d, r
        # The match must be within ~50 km (the launch coordinate is the
        # spaceport itself, so the distance should be essentially zero).
        if chosen is None or best_d > 50.0:
            self._set_booster_placeholder(
                f"<div style='color:#f59e0b;font-size:13px'>"
                f"Could not match launch coordinates "
                f"({launch_lat:.2f}, {launch_lon:.2f}) to a known spaceport "
                f"(closest: {chosen['launch_name'] if chosen else 'n/a'}, "
                f"{best_d:.0f} km away).</div>")
            return

        cat = "rtls" if chosen["rtls"] else ("nosite" if chosen["landing_name"] is None else "remote")
        cat_color = {"rtls": "#22c55e", "remote": "#f59e0b", "nosite": "#ef4444"}
        col = cat_color[cat]
        cat_text = {"rtls":   f"RTLS — booster returns to launch site ({len(chosen.get('reachable_runways', []))} runways inside footprint)",
                    "remote": f"Remote landing — {chosen['landing_name']} ({chosen['landing_distance_km']:.0f} km from BECO), {len(chosen.get('reachable_runways', []))} reachable runways",
                    "nosite": "No runway in footprint — needs longer tow or marine recovery"}[cat]

        slat, slon, fp = chosen["separation_lat"], chosen["separation_lon"], chosen["footprint_km"]
        lat0, lon0 = chosen["launch_lat"], chosen["launch_lon"]

        fig = go.Figure()

        # ---- (a) booster return footprint = circle of radius fp around BECO --
        flat, flon = [], []
        for brg in np.linspace(0, 360, 73):
            la, lo = self._dest_point(slat, slon, float(brg), float(fp))
            flat.append(la); flon.append(lo)
        # convert hex colour to rgba string for fill
        rr, gg, bb = int(col[1:3], 16), int(col[3:5], 16), int(col[5:7], 16)
        fig.add_trace(go.Scattergeo(
            lat=flat, lon=flon, mode="lines",
            line=dict(width=1.8, color=col),
            fill="toself", fillcolor=f"rgba({rr},{gg},{bb},0.14)",
            hoverinfo="text",
            text=[f"Booster return footprint — radius {fp:.0f} km from BECO"] * len(flat),
            name=f"Return footprint (radius {fp:.0f} km)",
            showlegend=True))

        # ---- (b) SpaceLiner ascent ground track --------------------------------
        cuts = np.where(np.abs(np.diff(tlon)) > 180.0)[0] + 1
        segs = np.split(np.arange(len(tlon)), cuts) if len(cuts) else [np.arange(len(tlon))]
        first = True
        for sg in segs:
            if len(sg) < 2:
                continue
            fig.add_trace(go.Scattergeo(
                lat=tlat[sg], lon=tlon[sg], mode="lines",
                line=dict(width=3.0, color="#22d3ee"),
                hoverinfo="text",
                text=[f"SpaceLiner ground track ({traj_name})"] * len(sg),
                name="SpaceLiner ground track", showlegend=first))
            first = False

        # ---- (c.0) ALL OTHER reachable runways as small cyan dots ------------
        # The launch site is the "best" one when RTLS; the "best" remote is the
        # cyan star added later. Everything else inside the footprint is shown
        # here as a small dot so the user sees every alternative landing.
        others = chosen.get("reachable_runways", [])
        # filter out the runway already picked as "best" (and the launch site if RTLS)
        other_lats, other_lons, other_text = [], [], []
        skip_names = {chosen["launch_name"]}
        if chosen.get("landing_name"):
            skip_names.add(chosen["landing_name"])
        for rw in others:
            if rw["name"] in skip_names:
                continue
            other_lats.append(rw["lat"]); other_lons.append(rw["lon"])
            other_text.append(
                f"<b>{rw['name']}</b><br>{rw['country']} ({rw['code']})<br>"
                f"{rw['kind']} — {rw['distance_km']:.0f} km from BECO")
        if other_lats:
            fig.add_trace(go.Scattergeo(
                lat=other_lats, lon=other_lons, mode="markers",
                marker=dict(size=5, color="#06b6d4", opacity=0.55,
                            line=dict(width=0.5, color="#0f172a")),
                hoverinfo="text", text=other_text,
                name=f"Other reachable runways ({len(other_lats)})",
                showlegend=True))

        # ---- (c) BECO→landing connector (only for remote landings) -----------
        if cat == "remote":
            fig.add_trace(go.Scattergeo(
                lat=[slat, chosen["landing_lat"]],
                lon=[slon, chosen["landing_lon"]],
                mode="lines", line=dict(width=2.0, color=col, dash="dot"),
                hoverinfo="skip", showlegend=False))

        # ---- (d) Launch site marker -------------------------------------------
        fig.add_trace(go.Scattergeo(
            lat=[lat0], lon=[lon0], mode="markers+text",
            marker=dict(size=18, color="#10b981", symbol="square",
                        line=dict(width=2, color="#0f172a")),
            text=[f"  LAUNCH · {chosen['launch_name']}"],
            textposition="top right",
            textfont=dict(color="#10b981", size=12, family="Arial Black"),
            hoverinfo="text",
            hovertext=[f"<b>Launch site</b><br>{chosen['launch_name']}<br>"
                       f"ascent azimuth: {chosen['ascent_azimuth_deg']:.0f}°"],
            name="Launch site", showlegend=True))

        # ---- (e) BECO (separation) marker --------------------------------------
        fig.add_trace(go.Scattergeo(
            lat=[slat], lon=[slon], mode="markers+text",
            marker=dict(size=14, color="#fbbf24", symbol="diamond",
                        line=dict(width=2, color="#0f172a")),
            text=["  BECO"], textposition="bottom right",
            textfont=dict(color="#fbbf24", size=12, family="Arial Black"),
            hoverinfo="text",
            hovertext=[f"<b>BECO — Booster Engine Cut-Off</b><br>"
                       f"separation point of the first stage<br>"
                       f"distance from launch: ~80 km along ascent azimuth"],
            name="BECO (separation point)", showlegend=True))

        # ---- (f) Landing-runway marker ----------------------------------------
        if cat == "remote":
            fig.add_trace(go.Scattergeo(
                lat=[chosen["landing_lat"]], lon=[chosen["landing_lon"]],
                mode="markers+text",
                marker=dict(size=18, color="#06b6d4", symbol="star",
                            line=dict(width=2, color="#0f172a")),
                text=[f"  LAND · {chosen['landing_name'][:32]}"],
                textposition="top right",
                textfont=dict(color="#06b6d4", size=12, family="Arial Black"),
                hoverinfo="text",
                hovertext=[f"<b>Landing runway</b><br>{chosen['landing_name']}<br>"
                           f"{chosen['landing_country']}<br>"
                           f"distance from BECO: {chosen['landing_distance_km']:.0f} km<br>"
                           f"({chosen['landing_kind']})"],
                name=f"Landing runway", showlegend=True))
        elif cat == "rtls":
            # green ring around the launch site for emphasis
            fig.add_trace(go.Scattergeo(
                lat=[lat0], lon=[lon0], mode="markers",
                marker=dict(size=34, color="rgba(0,0,0,0)", symbol="circle",
                            line=dict(width=2.5, color="#22c55e")),
                hoverinfo="skip", showlegend=False))

        # ---- Auto-zoom: fit the route + BECO + landing + footprint ------------
        all_lats = list(tlat) + [lat0, slat]
        all_lons = list(tlon) + [lon0, slon]
        if cat == "remote":
            all_lats += [chosen["landing_lat"]]
            all_lons += [chosen["landing_lon"]]
        # pad by half the footprint radius (in degrees) and a 6° minimum
        pad_lat = max(6.0, fp / 222.0)
        pad_lon = max(8.0, fp / 222.0)
        lat_min = max(min(all_lats) - pad_lat, -85.0)
        lat_max = min(max(all_lats) + pad_lat,  85.0)
        lon_min = max(min(all_lons) - pad_lon, -180.0)
        lon_max = min(max(all_lons) + pad_lon,  180.0)

        # ---- Geo styling: HIGH contrast so the map reads cleanly --------------
        fig.update_geos(
            projection_type="equirectangular",
            lataxis=dict(range=[lat_min, lat_max], showgrid=True,
                         gridcolor="#1e293b", dtick=10),
            lonaxis=dict(range=[lon_min, lon_max], showgrid=True,
                         gridcolor="#1e293b", dtick=15),
            showcoastlines=True, coastlinecolor="#cbd5e1", coastlinewidth=1.2,
            showland=True,       landcolor="#475569",
            showocean=True,      oceancolor="#0b1220",
            showcountries=True,  countrycolor="#64748b", countrywidth=0.6,
            showframe=False, bgcolor="#0f172a")

        # ---- Title + subtitle banner ------------------------------------------
        title = f"Booster return — {chosen['launch_name']}"
        fig.add_annotation(
            text=cat_text, xref="paper", yref="paper",
            x=0.5, y=1.02, xanchor="center", yanchor="bottom", showarrow=False,
            font=dict(color=col, size=12),
            bgcolor="rgba(15,23,42,0.92)", bordercolor=col, borderwidth=1, borderpad=6)

        fig.update_layout(
            title=dict(text=title, font=dict(color="#e5e7eb", size=15), x=0.02, y=0.98),
            paper_bgcolor="#0f172a",
            margin=dict(l=0, r=0, t=68, b=0),
            legend=dict(font=dict(color="#e5e7eb", size=11),
                        bgcolor="rgba(15,23,42,0.85)",
                        bordercolor="#334155", borderwidth=1,
                        x=0.01, y=0.02, xanchor="left", yanchor="bottom"))

        path = os.path.join(self.temp_dir, "map_booster.html")
        fig.write_html(path, include_plotlyjs=True, full_html=True)
        self.booster_view.setUrl(QUrl.fromLocalFile(path))



    def update_map(self, top_5=None, eval_trajectories=None, telemetry_batch=None):
        # Si hay una ruta calculada: mapa plano (Plotly geo) con SOLO la ruta elegida
        if top_5 and eval_trajectories and telemetry_batch:
            try:
                self.render_route_map_2d(top_5, eval_trajectories, telemetry_batch)
                return
            except Exception as _e:
                print('Mapa 2D Plotly fallo, uso folium:', _e)
        m = folium.Map(location=[30, 0], zoom_start=2, tiles="CartoDB dark_matter")
        
        valid_spaceports = self.spaceports_df[self.spaceports_df[self.current_scenario] == 'YES']
        
        for _, row in valid_spaceports.iterrows():
            can_takeoff = row['Can_Takeoff_Vertical'] == 'YES'
            can_land = row['Can_Land_Horizontal'] == 'YES'
            
            if can_takeoff and can_land:
                color = "#10b981" 
                cap_text = "Vertical Launch & Horizontal Land"
            elif can_takeoff:
                color = "#ef4444" 
                cap_text = "Vertical Launch Only"
            elif can_land:
                color = "#3b82f6" 
                cap_text = "Horizontal Land Only"
            else:
                continue 
                
            tooltip_html = f"<div style='font-family: sans-serif;'><b>{row['Name']}</b><br><span style='color:{color}; font-weight:bold;'>{cap_text}</span></div>"

            folium.CircleMarker(
                location=[row['Lat'], row['Lon']], radius=5, color=color, 
                fill=True, fill_color=color, fill_opacity=0.9, tooltip=tooltip_html
            ).add_to(m)

        if self.origen_coord:
            icon_ori = "building" if self.is_door else "rocket"
            folium.Marker(self.origen_coord, popup="Origin", icon=folium.Icon(color="red", icon=icon_ori, prefix="fa")).add_to(m)
        if self.destino_coord:
            icon_des = "building" if self.is_door else "plane"
            folium.Marker(self.destino_coord, popup="Destination", icon=folium.Icon(color="blue", icon=icon_des, prefix="fa")).add_to(m)
            
        if top_5 and eval_trajectories and telemetry_batch:
            if self.is_door and self.origen_coord and self.destino_coord:
                best_traj = eval_trajectories[top_5[0][0]]
                sp_ori_coord = (best_traj['Lat'].iloc[0], best_traj['Lon'].iloc[0])
                sp_des_coord = (best_traj['Lat'].iloc[-1], best_traj['Lon'].iloc[-1])
                
                lon_o, lon_spo = self.origen_coord[1], sp_ori_coord[1]
                if lon_spo - lon_o > 180: lon_spo -= 360
                elif lon_o - lon_spo > 180: lon_spo += 360
                
                folium.PolyLine(
                    locations=[self.origen_coord, (sp_ori_coord[0], lon_spo)],
                    color="#cbd5e1", weight=2.5, dash_array='5, 5',
                    tooltip="Conventional Transport (Origin to Spaceport)"
                ).add_to(m)
                
                lon_spd, lon_d = sp_des_coord[1], self.destino_coord[1]
                if lon_d - lon_spd > 180: lon_d -= 360
                elif lon_spd - lon_d > 180: lon_d += 360
                
                folium.PolyLine(
                    locations=[(sp_des_coord[0], lon_spd), (self.destino_coord[0], lon_d)],
                    color="#cbd5e1", weight=2.5, dash_array='5, 5',
                    tooltip="Conventional Transport (Spaceport to Destination)"
                ).add_to(m)

                folium.Marker(sp_ori_coord, tooltip="Launch Spaceport", icon=folium.Icon(color="red", icon="rocket", prefix="fa")).add_to(m)
                folium.Marker(sp_des_coord, tooltip="Landing Spaceport", icon=folium.Icon(color="blue", icon="plane", prefix="fa")).add_to(m)

            colors = ['#ef4444', '#3b82f6', '#10b981', '#f59e0b', '#8b5cf6']
            for i in reversed(range(len(top_5))):
                name, cost = top_5[i]
                traj = eval_trajectories[name]
                tel = telemetry_batch[name]
                c = colors[i % len(colors)]
                
                coords = list(zip(traj['Lat'].values, traj['Lon'].values))
                
                fixed_coords = []
                for j, (lat, lon) in enumerate(coords):
                    if j > 0:
                        prev_lon = fixed_coords[-1][1]
                        if lon - prev_lon > 180:
                            lon -= 360
                        elif prev_lon - lon > 180:
                            lon += 360
                    fixed_coords.append((lat, lon))
                
                weight = 4 if i == 0 else 2
                opacity = 1.0 if i == 0 else 0.5
                
                folium.PolyLine(
                    locations=fixed_coords, color=c, weight=weight, opacity=opacity,
                    tooltip=f"Rank {i+1}: {name}"
                ).add_to(m)
                
                if i == 0:
                    idx_heat = np.argmax(tel['Heat_Array'])
                    folium.Marker(
                        [traj['Lat'].iloc[idx_heat], traj['Lon'].iloc[idx_heat]],
                        tooltip=f"🔥 Max Heat Flux: {tel['Max_HeatFlux_MWm2']:.2f} MW/m²",
                        icon=folium.Icon(color='red', icon='fire', prefix='fa')
                    ).add_to(m)
                    
                    idx_q = np.argmax(tel['Q_Array'])
                    folium.Marker(
                        [traj['Lat'].iloc[idx_q], traj['Lon'].iloc[idx_q]],
                        tooltip=f"💥 Max Dynamic Pressure: {tel['Max_Q_kPa']:.1f} kPa",
                        icon=folium.Icon(color='orange', icon='tachometer', prefix='fa')
                    ).add_to(m)

                    beco_idx = tel['Beco_Idx']
                    meco_idx = tel['Meco_Idx']
                    
                    beco_lon = traj['Lon'].iloc[beco_idx]
                    meco_lon = traj['Lon'].iloc[meco_idx]
                    
                    if beco_lon - fixed_coords[0][1] > 180: beco_lon -= 360
                    elif fixed_coords[0][1] - beco_lon > 180: beco_lon += 360
                        
                    if meco_lon - fixed_coords[0][1] > 180: meco_lon -= 360
                    elif fixed_coords[0][1] - meco_lon > 180: meco_lon += 360
                    
                    folium.Marker(
                        [traj['Lat'].iloc[beco_idx], beco_lon],
                        tooltip=f"🚀 <b>BECO (Booster Separation)</b><br>Altitude: {traj['Alt_km'].iloc[beco_idx]:.1f} km",
                        icon=folium.Icon(color='orange', icon='rocket', prefix='fa')
                    ).add_to(m)
                    
                    folium.Marker(
                        [traj['Lat'].iloc[meco_idx], meco_lon],
                        tooltip=f"🛑 <b>MECO (Main Engine Cut-Off)</b><br>Altitude: {traj['Alt_km'].iloc[meco_idx]:.1f} km<br>Velocity: {traj['Vel_mps'].iloc[meco_idx]/1000.0:.1f} km/s<br>Max Axial Load (n_x): {tel['Nx_Array'][meco_idx]:.1f}g",
                        icon=folium.Icon(color='purple', icon='power-off', prefix='fa')
                    ).add_to(m)
            
        html_string = m.get_root().render()
        
        js_injection = """
        <script src="qrc:///qtwebchannel/qwebchannel.js"></script>
        <script>
        document.addEventListener("DOMContentLoaded", function() {
            if (typeof qt !== 'undefined' && qt.webChannelTransport) {
                new QWebChannel(qt.webChannelTransport, function(channel) {
                    window.backend = channel.objects.backend;
                    for (var key in window) {
                        if (key.startsWith("map_")) {
                            var leafletMap = window[key];
                            if (leafletMap && typeof leafletMap.on === 'function') {
                                leafletMap.on('click', function(e) {
                                    backend.receiveClick(e.latlng.lat, e.latlng.lng);
                                });
                            }
                        }
                    }
                });
            } else { console.error("QWebChannel Error"); }
        });
        </script>
        """
        html_string = html_string.replace('</body>', js_injection + '</body>')
        self.plot_view.setHtml(html_string, QUrl("qrc:/"))

    def init_plotly_placeholder(self):
        fig = go.Figure()
        fig.update_layout(
            height=400, margin={"r":0,"t":0,"l":0,"b":0},
            geo=dict(projection_type='orthographic', bgcolor='#0b0f19', showland=True, landcolor='#1f2937'),
            paper_bgcolor='#0b0f19', font=dict(color='#9ca3af'),
            showlegend=False
        )
        plot_path = os.path.join(self.temp_dir, "plot_ui.html")
        fig.write_html(plot_path, include_plotlyjs='cdn')

        # plot_view (mapa inferior) es ahora el mapa 2D de SELECCIÓN de spaceports,
        # gestionado por update_map(); aquí solo se inicializa el dashboard.
        self.dash_view.setUrl(QUrl.fromLocalFile(plot_path))
        self.update_map()

    def run_simulation(self):
        if not self.origen_coord or not self.destino_coord:
            QMessageBox.warning(self, "Warning", "Please select origin and destination first.")
            return

        raw_w_pop = self.sliders["pop"].value()
        raw_w_time = self.sliders["time"].value()
        raw_w_heat = self.sliders["heat"].value()
        raw_w_fuel = self.sliders["fuel"].value()
        
        total_weight = raw_w_pop + raw_w_time + raw_w_heat + raw_w_fuel
        if total_weight == 0:
            w_pop = w_time = w_heat = w_fuel = 0.25
        else:
            w_pop = raw_w_pop / total_weight
            w_time = raw_w_time / total_weight
            w_heat = raw_w_heat / total_weight
            w_fuel = raw_w_fuel / total_weight

        QApplication.setOverrideCursor(QCursor(Qt.WaitCursor))
        self.results_browser.setHtml("<p style='color: #fbbf24;'>Computing physics & trajectory in backend... Please wait.</p>")
        self.top5_browser.setHtml("<p style='color: #fbbf24; padding: 10px;'>Computing Pareto front...</p>")
        QApplication.processEvents()
        
        try:
            lat_o, lon_o = self.origen_coord
            lat_d, lon_d = self.destino_coord
            active_ports = self.spaceports_df[self.spaceports_df[self.current_scenario] == 'YES']
            
            pais_origen = "United States"
            pais_destino = "United States"
            cabin_class_ori = self.combo_trans_ori.currentText()
            cabin_class_des = self.combo_trans_des.currentText()
            
            if self.is_door:
                if self.combo_origen.currentText():
                    pais_origen = self.combo_origen.currentText().split(", ")[-1]
                if self.combo_destino.currentText():
                    pais_destino = self.combo_destino.currentText().split(", ")[-1]
                
                valid_oris = active_ports[active_ports['Can_Takeoff_Vertical'] == 'YES']
                valid_des = active_ports[active_ports['Can_Land_Horizontal'] == 'YES']
                sp_ori = valid_oris.loc[((valid_oris['Lat'] - lat_o)**2 + (valid_oris['Lon'] - lon_o)**2).idxmin()]
                sp_des = valid_des.loc[((valid_des['Lat'] - lat_d)**2 + (valid_des['Lon'] - lon_d)**2).idxmin()]
                
                dist_o = calcular_distancia(lat_o, lon_o, sp_ori['Lat'], sp_ori['Lon'])
                dist_d = calcular_distancia(lat_d, lon_d, sp_des['Lat'], sp_des['Lon'])
            else:
                valid_oris = active_ports[active_ports['Can_Takeoff_Vertical'] == 'YES']
                valid_des  = active_ports[active_ports['Can_Land_Horizontal'] == 'YES']
                try:
                    sp_ori = valid_oris[(valid_oris['Lat'] == lat_o) & (valid_oris['Lon'] == lon_o)].iloc[0]
                    sp_des = valid_des[(valid_des['Lat'] == lat_d) & (valid_des['Lon'] == lon_d)].iloc[0]
                except IndexError:
                    QApplication.restoreOverrideCursor()
                    QMessageBox.critical(self, "Invalid spaceports",
                        "Origin must support vertical launch and destination must "
                        "support horizontal landing in the active scenario.")
                    return
                dist_o, dist_d = 0.0, 0.0

            cost_o, time_o = simular_terrestre(dist_o, pais_origen, cabin_class_ori, self.eco_index_dict)
            cost_d, time_d = simular_terrestre(dist_d, pais_destino, cabin_class_des, self.eco_index_dict)

            top_5, telemetry_batch, eval_trajectories, map_html_path, dash_html_path, dist_orto = run_full_analysis(
                sp_ori.to_dict(), sp_des.to_dict(), lat_o, lon_o, lat_d, lon_d, self.is_door, self.temp_dir,
                w_pop=w_pop, w_time=w_time, w_heat=w_heat, w_fuel=w_fuel
            )
            
            best_tel = telemetry_batch[top_5[0][0]]
            
            self.render_results(best_tel, sp_ori, sp_des, dist_o, dist_d, cost_o, cost_d, time_o, time_d, cabin_class_ori, cabin_class_des, dist_orto)
            self.render_top5_summary(top_5, telemetry_batch)
            
            # El mapa de ABAJO (plot_view) es ahora el mapa 2D de selección de spaceports;
            # ya no se carga el globo 3D. El mapa de ARRIBA (map_view) muestra el Top 5.
            # (map_html_path se sigue generando en el backend pero no se usa aquí.)
            self.dash_view.setUrl(QUrl.fromLocalFile(dash_html_path))
            self.update_map(top_5, eval_trajectories, telemetry_batch)
            try:
                self.render_abort_map(top_5, eval_trajectories, telemetry_batch)
            except Exception as _ae:
                print('Mapa de aborto fallo:', _ae)
            try:
                self.render_booster_map(top_5, eval_trajectories, telemetry_batch)
            except Exception as _be:
                print('Mapa de retorno del booster fallo:', _be)
            
        except Exception as e:
            self.results_browser.setHtml(f"<p style='color: #ef4444;'><b>ERROR:</b><br>{str(e)}</p>")
            self.top5_browser.setHtml(f"<p style='color: #ef4444; padding: 10px;'>Simulation failed.</p>")
            
        finally:
            QApplication.restoreOverrideCursor()

    def render_top5_summary(self, top_5, telemetry_batch):
        html = "<div style='font-family: Arial, sans-serif; color: #e2e8f0; padding: 5px;'><h3 style='color: #93c5fd; margin-top: 0; margin-bottom: 12px; font-size: 15px;'>Top 5 Pareto Routes</h3>"
        colors = ['#ef4444', '#3b82f6', '#10b981', '#f59e0b', '#8b5cf6']
        for i, (name, cost) in enumerate(top_5):
            tel = telemetry_batch[name]
            c = colors[i % len(colors)]
            html += f"""
            <div style='background-color: #1e293b; border-left: 4px solid {c}; padding: 10px; margin-bottom: 10px; border-radius: 4px;'>
                <div style='margin-bottom: 6px;'>
                    <span style='color: {c}; font-size: 16px; vertical-align: middle;'>●</span>
                    <b style='color: white; font-size: 14px; vertical-align: middle;'> Rank {i+1}</b>
                </div>
                <table style='width: 100%; font-size: 13px; margin-top: 5px; color: #cbd5e1;'>
                    <tr><td style='padding-bottom: 2px;'><b>EPD:</b></td><td style='text-align: right;'>{tel['Population_Disturbance']:,.0f} ppl</td></tr>
                    <tr><td style='padding-bottom: 2px;'><b>Time:</b></td><td style='text-align: right;'>{tel['Travel_Time_min']:.1f} min</td></tr>
                    <tr><td style='padding-bottom: 2px;'><b>Heat Flux:</b></td><td style='text-align: right;'>{tel['Max_HeatFlux_MWm2']:.2f} MW/m²</td></tr>
                    <tr><td style='padding-bottom: 2px;'><b>Max Q:</b></td><td style='text-align: right;'>{tel['Max_Q_kPa']:.1f} kPa</td></tr>
                    <tr><td><b>Propellant:</b></td><td style='text-align: right;'>{tel['Propellant_tons']:.1f} t</td></tr>
                </table>
            </div>
            """
        self.top5_browser.setHtml(html + "</div>")

    def render_results(self, tel, sp_ori, sp_des, dist_o, dist_d, cost_o, cost_d, time_o, time_d, cabin_class_ori, cabin_class_des, dist_orto):
        short_ori = sp_ori['Name'].split(' (')[0] if ' (' in sp_ori['Name'] else sp_ori['Name']
        short_des = sp_des['Name'].split(' (')[0] if ' (' in sp_des['Name'] else sp_des['Name']
        
        space_flight_cost = 80000.00
        ground_logistics_cost = cost_o + cost_d
        total_mission_price = space_flight_cost + ground_logistics_cost
        
        total_mission_time = time_o + tel['Travel_Time_min'] + time_d
        if total_mission_time >= 60:
            h = int(total_mission_time // 60)
            m = int(total_mission_time % 60)
            time_formatted = f"{h}h {m}min"
        else:
            time_formatted = f"{total_mission_time:.1f} min"
            
        html = f"""
        <div style="font-family: 'Segoe UI', Arial, sans-serif; color: #e2e8f0; padding: 2px;">
            
            <div style="border: 1px solid #3b82f6; border-radius: 6px; padding: 12px; background-color: #1e293b;">
                <div style="color: #93c5fd; font-size: 11px; font-weight: bold; text-transform: uppercase; margin-bottom: 4px;">Phase 1: Access to departure spaceport</div>
                <div style="font-size: 15px; font-weight: bold; color: #ffffff; margin-bottom: 6px;">🚀 {short_ori}</div>
                <div style="font-size: 13px; color: #cbd5e1; margin-bottom: 4px;">
                    <b>Transfer to:</b> {sp_ori['Name']}<br>
                    <b>Radial Distance:</b> {dist_o:.1f} km
                </div>
                <div style="font-size: 13px; color: #cbd5e1; background-color: #0f172a; padding: 6px; border-radius: 4px; border: 1px dashed #475569;">
                    <b>Logistics ({cabin_class_ori}):</b> {cost_o:.2f} € | ⏱️ {time_o:.1f} min
                </div>
            </div>
            
            <div style="display: flex; align-items: center; justify-content: center; margin: 12px 0;">
                <div style="flex-grow: 1; height: 2px; background-color: #475569; border-radius: 2px;"></div>
                <div style="padding: 0 10px; color: #94a3b8; font-size: 14px;">▼</div>
                <div style="flex-grow: 1; height: 2px; background-color: #475569; border-radius: 2px;"></div>
            </div>
            
            <div style="border: 1px solid #ef4444; border-radius: 6px; padding: 12px; background-color: #1e293b;">
                <div style="color: #fca5a5; font-size: 11px; font-weight: bold; text-transform: uppercase; margin-bottom: 4px;">Phase 2: Hypersonic Flight</div>
                <div style="font-size: 15px; font-weight: bold; color: #ffffff; margin-bottom: 2px;">☄️ SpaceLiner Class {tel['Mission_Class']} Configuration</div>
                <div style="font-size: 12px; color: #94a3b8; margin-bottom: 8px;">{tel['PAX']} Passengers | Orthodromic Distance: {dist_orto:,.0f} km</div>
                <table width="100%" style="font-size: 13px; color: #cbd5e1; margin-bottom: 10px;">
                    <tr><td style="padding-bottom: 4px;"><b>Propellant Consumed:</b></td><td style="text-align:right;">{tel['Propellant_tons']:.1f} t / {tel['Max_Prop_tons']:.1f} t</td></tr>
                    
                    <!-- NUEVAS FILAS DE EMISIONES GEI -->
                    <tr><td style="padding-bottom: 2px; padding-left: 10px; font-size: 12px; color: #94a3b8;">↳ Stratospheric H₂O Emission:</td><td style="text-align:right; font-size: 12px; color: #94a3b8;">{tel['H2O_Emission_tons']:.1f} t</td></tr>
                    <tr><td style="padding-bottom: 6px; padding-left: 10px; font-size: 12px; color: #94a3b8;">↳ Unburned H₂ Gas:</td><td style="text-align:right; font-size: 12px; color: #94a3b8;">{tel['H2_Emission_tons']:.1f} t</td></tr>
                    
                    <tr><td style="padding-bottom: 4px;"><b>Gross Lift-Off Weight:</b></td><td style="text-align:right;">{tel['GLOW_tons']:.1f} t</td></tr>
                    <tr><td style="padding-bottom: 4px;"><b>Block Time:</b></td><td style="text-align:right;">{tel['Travel_Time_min']:.1f} min</td></tr>
                    <tr><td style="padding-bottom: 4px;"><b>Pop. Disturbed:</b></td><td style="text-align:right;">{tel['Population_Disturbance']:,.0f} EPD</td></tr>
                    <tr><td style="padding-bottom: 4px;"><b>Max Q:</b></td><td style="text-align:right; color:#10b981;">{tel['Max_Q_kPa']:.1f} kPa</td></tr>
                    <tr><td style="padding-bottom: 4px;"><b>Max Heat:</b></td><td style="text-align:right; color:#10b981;">{tel['Max_HeatFlux_MWm2']:.2f} MW/m²</td></tr>
                    <tr><td style="padding-bottom: 4px;"><b>Max Axial G ($n_x$):</b></td><td style="text-align:right; color:#10b981;">{tel['Max_Nx']:.1f} g</td></tr>
                    <tr><td style="padding-bottom: 4px;"><b>Max Normal G ($n_z$):</b></td><td style="text-align:right; color:#10b981;">{tel['Max_Nz']:.1f} g</td></tr>
                    <tr><td style="padding-bottom: 4px;"><b>Stage 2 Burn Time:</b></td><td style="text-align:right; color:#3b82f6;">{tel['Stage2_Burn_s']:.1f} s</td></tr>
                </table>
                <div style="text-align: center; background-color: #064e3b; color: #10b981; font-weight: bold; font-size: 12px; padding: 6px; border-radius: 4px; border: 1px solid #10b981;">
                    STATUS: APPROVED FOR FLIGHT
                </div>
            </div>
            
            <div style="display: flex; align-items: center; justify-content: center; margin: 12px 0;">
                <div style="flex-grow: 1; height: 2px; background-color: #475569; border-radius: 2px;"></div>
                <div style="padding: 0 10px; color: #94a3b8; font-size: 14px;">▼</div>
                <div style="flex-grow: 1; height: 2px; background-color: #475569; border-radius: 2px;"></div>
            </div>
            
            <div style="border: 1px solid #10b981; border-radius: 6px; padding: 12px; background-color: #1e293b;">
                <div style="color: #6ee7b7; font-size: 11px; font-weight: bold; text-transform: uppercase; margin-bottom: 4px;">Phase 3: Access to final destination</div>
                <div style="font-size: 15px; font-weight: bold; color: #ffffff; margin-bottom: 6px;">🛬 {short_des}</div>
                <div style="font-size: 13px; color: #cbd5e1; margin-bottom: 4px;">
                    <b>Transfer from:</b> {sp_des['Name']}<br>
                    <b>Radial Distance:</b> {dist_d:.1f} km
                </div>
                <div style="font-size: 13px; color: #cbd5e1; background-color: #0f172a; padding: 6px; border-radius: 4px; border: 1px dashed #475569;">
                    <b>Logistics ({cabin_class_des}):</b> {cost_d:.2f} € | ⏱️ {time_d:.1f} min
                </div>
            </div>
            
            <div style="margin-top: 15px; padding: 12px; background-color: #0b0f19; border-radius: 6px; border: 1px solid #f59e0b;">
                <div style="font-size: 14px; font-weight: bold; color: #fcd34d; margin-bottom: 6px;">💳 Commercial Package Summary</div>
                <table width="100%" style="font-size: 13px; color: #cbd5e1;">
                    <tr><td style="padding-bottom: 4px;">Space Flight Ticket Allocation:</td><td style="text-align:right;">{space_flight_cost:,.2f} €</td></tr>
                    <tr><td style="padding-bottom: 6px; border-bottom: 1px solid #334155;">Ground Logistics Allocation:</td><td style="text-align:right; border-bottom: 1px solid #334155; padding-bottom: 6px;">{ground_logistics_cost:,.2f} €</td></tr>
                    <tr><td style="padding-top: 6px;"><b>Total Door-to-Door Time:</b></td><td style="text-align:right; color:#3b82f6; font-weight:bold; font-size: 15px; padding-top: 6px;">{time_formatted}</td></tr>
                    <tr><td style="padding-top: 4px;"><b>Total Door-to-Door Cost:</b></td><td style="text-align:right; color:#10b981; font-weight:bold; font-size: 15px; padding-top: 4px;">{total_mission_price:,.2f} €</td></tr>
                </table>
            </div>
            
        </div>
        """
        self.results_browser.setHtml(html)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SpaceLinerApp()
    window.show()
    sys.exit(app.exec())