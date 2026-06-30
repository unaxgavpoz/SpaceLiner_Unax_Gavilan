"""
===============================================================================
Spaceport Database Builder & Azimuth Validator
===============================================================================
Author: Unax
Date: April 2026
Description: 
This script evaluates a global database of spaceports to determine their 
suitability for suborbital SpaceLiner operations. It employs a geographic 
ray-casting algorithm to calculate valid launch azimuth corridors based on 
population density (using the GHS-POP dataset). 
It also categorizes each node's capabilities (vertical takeoff / horizontal 
landing) and evaluates them against Current (Realistic) and Future (Optimistic) 
operational scenarios, enforcing a strict >= 15-degree azimuth corridor rule.
Finally, it generates comprehensive validation plots and interactive maps.
===============================================================================
"""

# Code/generar_db_spaceliner.py
import pandas as pd
import numpy as np
import math
import rasterio
import matplotlib.pyplot as plt
import os
import plotly.express as px
from matplotlib.offsetbox import AnchoredText
from matplotlib.colors import ListedColormap
from global_land_mask import globe
from sklearn.metrics import r2_score


# --- DIRECTORY CONFIGURATION ---
# Sets up relative directories for inputs (Database) and outputs (Images)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_DIR = os.path.join(BASE_DIR, '..', 'Database')
IMAGES_DIR = os.path.join(BASE_DIR, '..', 'Images')

# Ensure output directories exist
os.makedirs(DATABASE_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

# Define paths for required datasets and outputs
POP_FILE_PATH = os.path.join(DATABASE_DIR, 'GHS_POP_E2030_GLOBE_R2023A_4326_30ss_V1_0.tif')
RAW_FILE = os.path.join(DATABASE_DIR, 'SpacePorts_DB.csv')
OUTPUT_FILE = os.path.join(DATABASE_DIR, 'spaceports_evaluated.csv')

# --- VALIDATION DATA ---
# Ground truth azimuth data (min, max) extracted from reference literature
VALIDATION_DATA = {
    "Nordholz": (260, 350),
    "Rockhampton": (325, 140),
    "Cape Canaveral": (35, 120),
    "Vandenberg": (140, 301),
    "Wallops": (90, 160),
    "Noto": (245, 30),
    "Shengsi": (340, 180),
    "Kulasekarapattinam": (140, 225),
    "Overberg": (110, 290),
    "Campos dos Goytacazes": (30, 210),
    "Guiana": (355, 95)
}

# --- POPULATION DATASET LOADING ---
# Attempts to load the high-resolution Gridded Population dataset
try:
    pop_dataset = rasterio.open(POP_FILE_PATH)
    banda_poblacion = pop_dataset.read(1)
    nodata_value = pop_dataset.nodata if pop_dataset.nodata is not None else -200
    print(f"Population database uploaded: {os.path.basename(POP_FILE_PATH)}")
except Exception as e:
    print(f"Error Loading Population Dataset: {e}. Using basic estimation.")
    pop_dataset = None

def get_pop_density(lat, lon):
    """Retrieves population density for a given latitude and longitude."""
    if pop_dataset is None:
        # Fallback logic if the GeoTIFF dataset is missing
        return 200.0 if globe.is_land(lat, lon) else 0.0
    try:
        # Extract pixel indices corresponding to coordinates
        row, col = pop_dataset.index(lon, lat)
        densidad = banda_poblacion[row, col]
        # Return density, or 0.0 if pixel has no data (negative values)
        return 0.0 if densidad == nodata_value or densidad < 0 or np.isnan(densidad) else float(densidad)
    except IndexError:
        # Return 0 density if coordinates fall out of dataset bounds
        return 0.0

# --- KINEMATICS AND RAY-CASTING ---
def calculate_target_coordinate(lat, lon, bearing, distance_km):
    """Calculates the destination coordinate based on starting point, bearing, and distance."""
    R = 6371.0 # Earth's radius in km
    # Convert inputs to radians for spherical trigonometry
    lat_rad, lon_rad, bearing_rad = map(math.radians, [lat, lon, bearing])
    
    # Calculate target latitude
    target_lat = math.asin(math.sin(lat_rad) * math.cos(distance_km / R) +
                           math.cos(lat_rad) * math.sin(distance_km / R) * math.cos(bearing_rad))
    # Calculate target longitude
    target_lon = lon_rad + math.atan2(math.sin(bearing_rad) * math.sin(distance_km / R) * math.cos(lat_rad),
                                      math.cos(distance_km / R) - math.sin(lat_rad) * math.sin(target_lat))
    # Return coordinates in degrees, normalizing longitude to [-180, 180]
    return math.degrees(target_lat), (math.degrees(target_lon) + 180) % 360 - 180

def calculate_azimuth_limits(lat, lon, max_dist_km=550, min_width=15, buffer_km=50, pop_threshold=120):
    """
    Executes a 360-degree geographic ray-casting algorithm.
    It rejects headings where the trajectory overflies land with population density 
    exceeding the threshold.
    """
    valid_azimuths = []
    
    # Evaluate each integer degree heading
    for az in range(360):
        is_clear = True
        start_step = int(max(10, buffer_km))
        
        # Step through the trajectory up to max_dist_km
        for d in range(start_step, int(max_dist_km) + 1, 10):
            t_lat, t_lon = calculate_target_coordinate(lat, lon, az, d)
            
            # Check population only if the point lies on land
            if globe.is_land(t_lat, t_lon):
                if get_pop_density(t_lat, t_lon) > pop_threshold:
                    # Trajectory exceeds safety threshold, mark as unsafe
                    is_clear = False
                    break
                    
        # Append heading if no safety violations occurred
        if is_clear:
            valid_azimuths.append(az)
            
    if not valid_azimuths: return None, None
        
    # Group the valid individual degree headings into contiguous blocks
    blocks = []
    current_block = [valid_azimuths[0]]
    for i in range(1, len(valid_azimuths)):
        if valid_azimuths[i] == valid_azimuths[i-1] + 1:
            current_block.append(valid_azimuths[i])
        else:
            blocks.append(current_block)
            current_block = [valid_azimuths[i]]
    blocks.append(current_block)
    
    # Handle the 360-degree to 0-degree True North wrap-around
    if len(blocks) > 1 and blocks[0][0] == 0 and blocks[-1][-1] == 359:
        blocks[-1].extend(blocks[0])
        blocks.pop(0)
        
    # Filter out corridors narrower than the minimum allowable width
    valid_blocks = [b for b in blocks if len(b) >= min_width]
    if not valid_blocks: return None, None
        
    # Select the most eastward block to optimize for Earth's rotation (boost)
    best_block = min(valid_blocks, key=lambda b: min([abs(90 - (az % 360)) for az in b]))
    return best_block[0] % 360, best_block[-1] % 360

# --- SELECTION LOGIC AND CAPABILITIES ---
def evaluate_scenarios_and_caps(row, min_az, max_az):
    """
    Evaluates spaceport operational capabilities and defines future scenarios.
    Enforces a strict rule: Azimuth range must be >= 15 degrees.
    """
    state = str(row['State']).strip().lower()
    stype = str(row['Type']).strip().lower()
    func = str(row['Function']).strip().lower()
    
    # 1. Operational Capabilities (Vertical Takeoff / Horizontal Landing)
    can_takeoff = "YES" if ("vertical" in func) else "NO"
    can_land = "YES" if ("horizontal" in func) else "NO"
    
    # 2. Scenario Logic Initialization
    es_actual = "NO"
    es_optimista = "NO"
    
    # 3. Strict 15-degree Azimuth Range Check (handling 360 wrap-around)
    has_valid_azimuth = False
    if min_az is not None and max_az is not None:
        rango = (max_az - min_az) % 360
        if rango == 0: 
            rango = 360 # If it wrapped perfectly to the same degree, it's fully open (360)
        
        if rango >= 15.0:
            has_valid_azimuth = True

    # Base check: Inactive or insufficient safety azimuth invalidates node for both scenarios
    if not has_valid_azimuth or state == "inactive":
        return es_actual, es_optimista, can_takeoff, can_land

    # Current Scenario: Active and Commercial (includes Commercial and Government)
    if state == "active" and "commercial" in stype:
        es_actual = "YES"
        
    # Optimistic Scenario: Active, In Development or Proposed (Any type)
    if state in ["active", "in development", "proposed"]:
        es_optimista = "YES"
        
    return es_actual, es_optimista, can_takeoff, can_land

def print_summary_table(df):
    """Generates and prints a summary table in English."""
    print("\n" + "="*70)
    print(f"{'SCENARIO SUMMARY':^70}")
    print("="*70)
    print(f"{'Scenario':<20} | {'Total':<8} | {'Vertical':<10} | {'Horizontal':<10} | {'Both (V&H)':<10}")
    print("-"*70)
    
    # Iterate through both evaluated scenarios and compile statistics
    for label, col in [("Current (Realistic)", "Scenario_Actual"), ("Future (Optimistic)", "Scenario_Optimista")]:
        subset = df[df[col] == "YES"]
        total = len(subset)
        v_only = len(subset[(subset['Can_Takeoff_Vertical'] == "YES") & (subset['Can_Land_Horizontal'] == "NO")])
        h_only = len(subset[(subset['Can_Takeoff_Vertical'] == "NO") & (subset['Can_Land_Horizontal'] == "YES")])
        both = len(subset[(subset['Can_Takeoff_Vertical'] == "YES") & (subset['Can_Land_Horizontal'] == "YES")])
        
        print(f"{label:<20} | {total:<8} | {v_only:<10} | {h_only:<10} | {both:<10}")
    
    print("="*70 + "\n")

def generate_spaceport_map(df, output_dir):
    """Generates a geographic map of spaceports colored by operational state."""
    print("Generating Global Spaceport Map...")
    
    # Standardize the 'State' column for clean mapping labels
    df['State_Clean'] = df['State'].astype(str).str.strip().str.title()
    
    # Custom color palette mapping based on operational readiness
    color_map = {
        'Active': '#2ca02c',          # Green
        'In Development': '#1f77b4',  # Blue
        'Proposed': '#ff7f0e',        # Orange
        'Planned': '#ff7f0e',         # Grouped with Proposed
        'Inactive': '#d62728'         # Red
    }
    
    # Initialize the Plotly scatter geographic figure
    fig = px.scatter_geo(
        df,
        lat='Lat',
        lon='Lon',
        color='State_Clean',
        color_discrete_map=color_map,
        hover_name='Name',
        hover_data=['Region', 'Function', 'Type'],
        title='Global Suborbital Infrastructure by Operational State',
        projection='natural earth'
    )
    
    # Style the map aesthetics
    fig.update_geos(
        showcoastlines=True, coastlinecolor="Black",
        showland=True, landcolor="#EAEAEA",
        showocean=True, oceancolor="#E0F2F7",
        showcountries=True, countrycolor="#D0D0D0"
    )
    
    fig.update_traces(marker=dict(size=8, line=dict(width=1, color='DarkSlateGrey')))
    fig.update_layout(legend_title_text='Operational State', margin={"r":0,"t":40,"l":0,"b":0})

    # Save Interactive HTML Map
    html_path = os.path.join(output_dir, 'spaceports_map.html')
    fig.write_html(html_path)
    print(f" -> Interactive Map saved to: {html_path}")
    
    # Save Static PNG Map
    try:
        png_path = os.path.join(output_dir, 'spaceports_map.png')
        fig.write_image(png_path, width=1400, height=800, scale=3) # High Res for LaTeX
        print(f" -> Static Map Image saved to: {png_path}")
    except ValueError:
        print("\n[!] Could not save map as PNG. The 'kaleido' package is missing.")
        print("[!] Please run: pip install -U kaleido")

# --- SCENARIO MAPS (CURRENT & FUTURE) ---
def generate_scenario_maps(df, output_dir):
    """Generates two geographic maps for Current and Future scenarios, colored by capabilities."""
    print("Generating Scenario Maps (Current and Future)...")
    
    # 1. Create a Capability column for the legend
    def get_capability(row):
        v = str(row.get('Can_Takeoff_Vertical', 'NO')).strip().upper() == 'YES'
        h = str(row.get('Can_Land_Horizontal', 'NO')).strip().upper() == 'YES'
        if v and not h: return 'Vertical'
        if not v and h: return 'Horizontal'
        if v and h: return 'Both (V&H)'
        return 'None'
        
    df['Capability'] = df.apply(get_capability, axis=1)
    
    # 2. Color mapping for operational capabilities
    cap_color_map = {
        'Vertical': '#d62728',     # Red
        'Horizontal': '#1f77b4',   # Blue
        'Both (V&H)': '#9467bd'    # Purple
    }
    
    scenarios = [
        ("Current (Realistic) Scenario", "Scenario_Actual", "spaceports_current_map"),
        ("Future (Optimistic) Scenario", "Scenario_Optimista", "spaceports_future_map")
    ]
    
    for title_prefix, col_filter, filename in scenarios:
        # Filter the dataframe for the specific scenario
        df_filtered = df[df[col_filter] == 'YES'].copy()
        
        if df_filtered.empty:
            print(f" -> No data for {title_prefix}, skipping map.")
            continue
            
        # Draw the scattered geographic plot
        fig = px.scatter_geo(
            df_filtered,
            lat='Lat',
            lon='Lon',
            color='Capability',
            color_discrete_map=cap_color_map,
            hover_name='Name',
            hover_data=['State', 'Region', 'Function'],
            title=f'{title_prefix} Suborbital Infrastructure',
            projection='natural earth'
        )
        
        # Style the map aesthetics
        fig.update_geos(
            showcoastlines=True, coastlinecolor="Black",
            showland=True, landcolor="#EAEAEA",
            showocean=True, oceancolor="#E0F2F7",
            showcountries=True, countrycolor="#D0D0D0"
        )
        
        fig.update_traces(marker=dict(size=8, line=dict(width=1, color='DarkSlateGrey')))
        fig.update_layout(legend_title_text='Node Capability', margin={"r":0,"t":40,"l":0,"b":0})

        # Save Interactive HTML Map
        html_path = os.path.join(output_dir, f'{filename}.html')
        fig.write_html(html_path)
        
        # Save Static PNG Map
        try:
            png_path = os.path.join(output_dir, f'{filename}.png')
            fig.write_image(png_path, width=1400, height=800, scale=3)
            print(f" -> Static Map Image saved to: {png_path}")
        except ValueError:
            print(f"\n[!] Could not save map {filename}.png. The 'kaleido' package is missing.")

def generate_gridded_safety_map(port_lat, port_lon, name="Cape Canaveral"):
    """
    Generates a localized heatmap showing safe (green) and unsafe (red) trajectory 
    cells based on population density evaluation.
    """
    MIN_R = 10.0
    MAX_R = 550.0
    STEP = 10.0
    THRESHOLD = 120.0
    MIN_WIDTH = 15.0

    print(f"Building grid and evaluating density matrix for {name}...")

    # 1. Define the geometric grid edges
    az_edges = np.arange(0, 361, 1)      
    r_edges = np.arange(MIN_R, MAX_R + STEP + 1, STEP) 
    
    Lats = np.zeros((len(az_edges), len(r_edges)))
    Lons = np.zeros((len(az_edges), len(r_edges)))
    
    # Calculate coordinate for every point on the evaluation grid
    for i, az in enumerate(az_edges):
        for j, r in enumerate(r_edges):
            lat, lon = calculate_target_coordinate(port_lat, port_lon, az, r)
            Lats[i, j] = lat
            Lons[i, j] = lon

    # 2. Evaluate the matrix (1s for Safe, 0s for Unsafe)
    Z_matrix = np.zeros((len(az_edges) - 1, len(r_edges) - 1))
    valid_azimuths = []

    for i in range(len(az_edges) - 1):
        az_center = az_edges[i] + 0.5
        ray_terminated = False
        ray_fully_safe = True
        
        for j in range(len(r_edges) - 1):
            if ray_terminated:
                Z_matrix[i, j] = 0 # 0 = RED (Terminated early)
                continue
                
            r_center = r_edges[j] + (STEP / 2.0)
            t_lat, t_lon = calculate_target_coordinate(port_lat, port_lon, az_center, r_center)
            density = get_pop_density(t_lat, t_lon)
            
            # Reject cell if population density breaches safety limit
            if density > THRESHOLD:
                Z_matrix[i, j] = 0 # 0 = RED 
                ray_terminated = True
                ray_fully_safe = False
            else:
                Z_matrix[i, j] = 1 # 1 = GREEN (Safe cell)
                
        # Only retain azimuth if it fully reached the target limit without crossing populated zones
        if ray_fully_safe:
            valid_azimuths.append(az_edges[i])

    # 3. Find the optimal valid operational sector
    min_az, max_az = None, None
    if valid_azimuths:
        # Re-apply the grouping logic implemented in calculate_azimuth_limits
        blocks = []
        current_block = [valid_azimuths[0]]
        for k in range(1, len(valid_azimuths)):
            if valid_azimuths[k] == valid_azimuths[k-1] + 1:
                current_block.append(valid_azimuths[k])
            else:
                blocks.append(current_block)
                current_block = [valid_azimuths[k]]
        blocks.append(current_block)
        
        # Merge True North splits
        if len(blocks) > 1 and blocks[0][0] == 0 and blocks[-1][-1] == 359:
            blocks[-1].extend(blocks[0])
            blocks.pop(0)
            
        # Verify corridor safety widths
        valid_blocks = [b for b in blocks if len(b) >= MIN_WIDTH]
        if valid_blocks:
            best_block = min(valid_blocks, key=lambda b: min([abs(90 - (az % 360)) for az in b]))
            min_az, max_az = best_block[0], best_block[-1]

    # --- PLOTTING ---
    plt.figure(figsize=(14, 12), dpi=200)
    
    # Custom colormap reflecting Go/No-Go zones
    cmap = ListedColormap(['#ff4d4d', '#2ecc71'])
    
    # Draw the spatial mesh map overlay
    plt.pcolormesh(Lons, Lats, Z_matrix, cmap=cmap, alpha=0.4, 
                   edgecolors='gray', linewidth=0.2)

    # Highlight Initial (Buffer) and Final (Range) boundaries
    plt.plot(Lons[:, 0], Lats[:, 0], 'k-', lw=1.5, label='10km Exclusion Zone')
    plt.plot(Lons[:, -1], Lats[:, -1], 'k-', lw=2, label='550km Limit')

    # Superimpose the final Decision Azimuth Lines
    if min_az is not None and max_az is not None:
        line_r = np.linspace(MIN_R, MAX_R, 100)
        
        min_line_lats, min_line_lons = zip(*[calculate_target_coordinate(port_lat, port_lon, min_az, r) for r in line_r])
        max_line_lats, max_line_lons = zip(*[calculate_target_coordinate(port_lat, port_lon, max_az, r) for r in line_r])
        
        plt.plot(min_line_lons, min_line_lats, color='blue', lw=3, label=f'Min Azimuth ({min_az}°)')
        plt.plot(max_line_lats, max_line_lons, color='blue', lw=3, label=f'Max Azimuth ({max_az}°)')

    # Overall Aesthetics
    plt.title(f"Gridded Population Density Analysis: {name}\n"
              f"Threshold: {THRESHOLD} pax/km² | Grid: 1° x {int(STEP)}km", 
              fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    
    # Adjust aspect ratio based on projection distortion
    plt.gca().set_aspect(1 / np.cos(math.radians(port_lat)))
    
    # Setup custom legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='s', color='w', label='Safe Cell (1)', markerfacecolor='#2ecc71', markersize=12, alpha=0.6),
        Line2D([0], [0], marker='s', color='w', label='Unsafe/Terminated Cell (0)', markerfacecolor='#ff4d4d', markersize=12, alpha=0.6),
        Line2D([0], [0], color='blue', lw=3, label='Valid Sector Bounds (≥15°)'),
        Line2D([0], [0], color='black', lw=1.5, label='10km / 550km Limits')
    ]
    plt.legend(handles=legend_elements, loc='lower right', framealpha=0.9)

    # Save directly to Images directory and close figure (no plt.show)
    save_path = os.path.join(IMAGES_DIR, f"{name.lower().replace(' ', '_')}_gridded_map.png")
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close() 
    print(f"Map saved successfully as {save_path}")

# --- SCRIPT EXECUTION ---
if __name__ == "__main__":
    print(f"Uploading database from {RAW_FILE}...")
    # Using Latin-1 encoding to bypass irregular text entries in database
    df = pd.read_csv(RAW_FILE, sep=';', encoding='latin-1')
    
    min_azs, max_azs = [], []
    act_list, opt_list, takeoff_list, land_list = [], [], [], []
    
    total = len(df)
    # Iterate through all configured spaceport nodes
    for idx, row in df.iterrows():
        print(f"Processing {idx+1}/{total}: {row['Name']}")
        
        # Calculate public safety constrained Azimuths
        min_az, max_az = calculate_azimuth_limits(row['Lat'], row['Lon'])
        min_azs.append(min_az)
        max_azs.append(max_az)
        
        # Evaluate temporal Scenarios and structural Capabilities enforcing the 15 degree rule
        act, opt, toff, lnd = evaluate_scenarios_and_caps(row, min_az, max_az)
        
        act_list.append(act)
        opt_list.append(opt)
        takeoff_list.append(toff)
        land_list.append(lnd)

    # Append processed analytics as new DataFrame columns
    df['Min_Azimuth'] = pd.Series(min_azs, dtype='Int64')
    df['Max_Azimuth'] = pd.Series(max_azs, dtype='Int64')
    df['Scenario_Actual'] = act_list
    df['Scenario_Optimista'] = opt_list
    df['Can_Takeoff_Vertical'] = takeoff_list
    df['Can_Land_Horizontal'] = land_list
    
    # Export final structured data matrix
    df.to_csv(OUTPUT_FILE, index=False, sep=';')
    print(f"\nCompleted. Database saved at {OUTPUT_FILE}.")
    
    # Trigger final output generations (Tables and Maps)
    print_summary_table(df)
    generate_spaceport_map(df, IMAGES_DIR)
    generate_scenario_maps(df, IMAGES_DIR)

    # ==========================================
    # VALIDATION AND PLOTTING MODULE
    # ==========================================
    print("\nInitializing Validation against Reference Data...")
    
    ref_mins, calc_mins = [], []
    ref_maxs, calc_maxs = [], []
    nombres_val = []

    def ajustar_angulo_lineal(ref, calc):
        """Resolves 360-to-0 degree wrap-around issues for linear comparison."""
        if abs(ref - calc) > 180:
            if calc < ref: return calc + 360
            else: return calc - 360
        return float(calc)

    # Match computed algorithm azimuths against ground-truth validation targets
    for idx, row in df.iterrows():
        nombre_db = str(row['Name'])
        for clave, (ref_min, ref_max) in VALIDATION_DATA.items():
            if clave in nombre_db:
                calc_min = row['Min_Azimuth']
                calc_max = row['Max_Azimuth']
                
                # Only compare nodes where mathematical boundaries were successfully extracted
                if pd.notna(calc_min) and pd.notna(calc_max):
                    calc_min_adj = ajustar_angulo_lineal(ref_min, calc_min)
                    calc_max_adj = ajustar_angulo_lineal(ref_max, calc_max)
                    
                    ref_mins.append(float(ref_min))
                    calc_mins.append(calc_min_adj)
                    ref_maxs.append(float(ref_max))
                    calc_maxs.append(calc_max_adj)
                    nombres_val.append(clave)
                break

    # If matches were found, calculate statistical indicators and plot Parity correlation graphs
    if len(ref_mins) > 0:
        # Extract R^2 and Mean Absolute Error (MAE)
        r2_min = r2_score(ref_mins, calc_mins)
        mae_min = np.mean(np.abs(np.array(ref_mins) - np.array(calc_mins)))
        r2_max = r2_score(ref_maxs, calc_maxs)
        mae_max = np.mean(np.abs(np.array(ref_maxs) - np.array(calc_maxs)))

        # Setup side-by-side plot layout
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Subplot: Min Azimuth Performance
        ax1.scatter(calc_mins, ref_mins, color='#4A90E2', s=60, edgecolors='k', alpha=0.8)
        lims1 = [min(min(calc_mins), min(ref_mins)) - 20, max(max(calc_mins), max(ref_mins)) + 20]
        ax1.plot(lims1, lims1, 'k--', alpha=0.7)
        for i, txt in enumerate(nombres_val):
            ax1.annotate(txt, (calc_mins[i], ref_mins[i]), fontsize=8)
        ax1.add_artist(AnchoredText(f'$R^2$: {r2_min:.4f}\nMAE: {mae_min:.2f}°', loc='lower right'))
        ax1.set_title('Min Azimuth Validation')

        # Subplot: Max Azimuth Performance
        ax2.scatter(calc_maxs, ref_maxs, color='#E94E77', s=60, edgecolors='k', alpha=0.8)
        lims2 = [min(min(calc_maxs), min(ref_maxs)) - 20, max(max(calc_maxs), max(ref_maxs)) + 20]
        ax2.plot(lims2, lims2, 'k--', alpha=0.7)
        for i, txt in enumerate(nombres_val):
            ax2.annotate(txt, (calc_maxs[i], ref_maxs[i]), fontsize=8)
        ax2.add_artist(AnchoredText(f'$R^2$: {r2_max:.4f}\nMAE: {mae_max:.2f}°', loc='lower right'))
        ax2.set_title('Max Azimuth Validation')

        # Export Plot
        plt.tight_layout()
        plot_path = os.path.join(IMAGES_DIR, 'parity_plots_azimut.png')
        plt.savefig(plot_path, dpi=300)
        print(f"Gráfica guardada en {plot_path}.")

    # Finally, execute deep-dive demonstrations for specific focal nodes
    generate_gridded_safety_map(28.3922, -80.6077, "Cape Canaveral (USA)")