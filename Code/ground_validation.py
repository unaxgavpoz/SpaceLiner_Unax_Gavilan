"""
===============================================================================
Ground Transport Economic Validation Model (UAM & Multi-Modal)
===============================================================================
Author: Unax
Date: April 2026
Description: 
Main module for connecting transport logistics.
Integrates an intermodal mobility model based on literature:
- UAM/Helicopters for First Class
- Express Train/Premium Car for Business Class
- Conventional Transport for Economy Class
===============================================================================
"""

import pandas as pd
import numpy as np
import math
import os
import matplotlib.pyplot as plt
from scipy import stats
from pyproj import Geod

# ==========================================
# 1. MACROECONOMIC DATABASE LOADING
# ==========================================
def cargar_eco_index():
    """
    Loads the macroeconomic index data from the 'economic_index.csv' database.
    
    This function retrieves the economic index (I_eco) for various countries, 
    which acts as a multiplier to adjust transport costs based on local purchasing power.
    
    Returns:
        dict: A dictionary mapping country names (str) to their economic index (float).
    """
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATABASE_DIR = os.path.abspath(os.path.join(BASE_DIR, '..', 'Database'))
    DB_PATH = os.path.join(DATABASE_DIR, 'economic_index.csv')

    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"CRITICAL ERROR: Database file 'economic_index.csv' not found.\nExpected path: {DB_PATH}")

    try:
        eco = pd.read_csv(DB_PATH, sep=None, engine='python')
        eco.columns = eco.columns.str.strip()
        
        if 'Country' not in eco.columns or 'I_eco' not in eco.columns:
            raise ValueError(f"Columnas encontradas: {list(eco.columns)}. Se esperaban 'Country' e 'I_eco'.")
            
        return dict(zip(eco['Country'], eco['I_eco']))
    except Exception as e:
        raise RuntimeError(f"CRITICAL ERROR: Failed to parse '{DB_PATH}'. Ensure valid CSV. Details: {e}")

# ==========================================
# 2. DISTANCE CALCULATION (WGS84)
# ==========================================
def calcular_distancia(lat1, lon1, lat2, lon2):
    """
    Calculates the exact geodesic distance between two points using the WGS84 ellipsoid.
    
    Parameters:
        lat1 (float): Latitude of the origin point (degrees).
        lon1 (float): Longitude of the origin point (degrees).
        lat2 (float): Latitude of the destination point (degrees).
        lon2 (float): Longitude of the destination point (degrees).
        
    Returns:
        float: Geodesic distance between the two points (km).
    """
    geod = Geod(ellps='WGS84')
    _, _, dist_m = geod.inv(lon1, lat1, lon2, lat2)
    return dist_m / 1000.0

# ==========================================
# 3. MULTI-MODAL LOGISTICS MODEL (COST AND TIME)
# ==========================================
def simular_terrestre(distancia_km, pais, cabin_class, eco_index_dict):
    """
    Estimates the macroeconomic cost and travel time for ground/air connection transport.
    
    The model evaluates three multimodal passenger classes:
    - Economy: Standard taxi or rideshare using tortuous ground routes.
    - Business: Express train or premium car with higher speeds but ground infrastructure constraints.
    - First Class: Urban Air Mobility (UAM) or helicopter using straight-line geodesic flight paths.
    
    Parameters:
        distancia_km (float): Geodesic distance between origin and destination (km).
        pais (str): Country of operation, used to apply the local economic index.
        cabin_class (str): Passenger travel class ('Economy Class (Baseline)', 'Business Class', 'First Class (Premium)').
        eco_index_dict (dict): Dictionary containing the economic indices by country.
        
    Returns:
        tuple: A tuple containing:
            - coste_usd (float): Estimated transport cost (USD).
            - time_min (float): Estimated travel time (minutes).
    """
    if distancia_km <= 0:
        return 0.0, 0.0
        
    # Apply baseline economic index if country is not found
    i_eco = eco_index_dict.get(pais, 0.80)

    # EVALUATION BY OPERATIONAL CLASS
    if cabin_class == 'First Class (Premium)':
        # Vehicle: Helicopter / eVTOL (Urban Air Mobility)
        # Geometry: Straight-line flight path (tortuosity factor = 1.0)
        dist_eff = distancia_km
        
        # Cost: High base heliport fee + flight cost per km (~$5/km base), scaled by economic index
        coste_usd = (100.00 + (5.00 * dist_eff)) * i_eco
        
        # Time: 15 min boarding/takeoff overhead + flight time assuming ~240 km/h (4 km/min) cruise speed
        time_min = 15.0 + (dist_eff / 4.0)

    elif cabin_class == 'Business Class':
        # Vehicle: Express Train / Premium Black Car
        # Geometry: Ground infrastructure constraint (tortuosity factor = 1.3)
        dist_eff = distancia_km * 1.3
        
        # Cost: Medium base fare + elevated cost per km, scaled by economic index
        coste_usd = (20.00 + (2.50 * dist_eff)) * i_eco
        
        # Time: 10 min station access overhead + travel time assuming ~80 km/h (1.33 km/min) average speed
        time_min = 10.0 + (dist_eff / 1.333)

    else:
        # Vehicle: Standard Taxi / Rideshare
        # Geometry: Ground infrastructure constraint (tortuosity factor = 1.3)
        dist_eff = distancia_km * 1.3
        
        # Cost: Standard flag drop fare + standard cost per km, scaled by economic index
        coste_usd = (5.00 + (1.50 * dist_eff)) * i_eco
        
        # Time: 5 min waiting overhead + travel time assuming ~50 km/h (0.83 km/min) average urban/interurban speed
        time_min = 5.0 + (dist_eff / 0.833)

    return round(coste_usd, 2), round(time_min, 1)

# ==========================================
# 4. VALIDATION EXECUTION (TESTING SCRIPT)
# ==========================================
if __name__ == "__main__":
    print("Starting Ground Transport and UAM Validation Module...")
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    IMAGES_DIR = os.path.abspath(os.path.join(BASE_DIR, '..', 'Images'))
    os.makedirs(IMAGES_DIR, exist_ok=True)
    
    eco_index_dict = cargar_eco_index()

    # Calibrated test routes for different classes (including real helicopter segments)
    routes = [
        {"route": "Terrassa to BCN", "lat1": 41.5632, "lon1": 2.0089, "lat2": 41.2971, "lon2": 2.0785, "pais": "Spain", "class": "Economy Class (Baseline)", "market": 7.00},
        {"route": "Girona to BCN", "lat1": 41.9794, "lon1": 2.8214, "lat2": 41.2971, "lon2": 2.0785, "pais": "Spain", "class": "Economy Class (Baseline)", "market": 21.00},
        {"route": "Alcalá de Henares to MAD", "lat1": 40.4816, "lon1": -3.3643, "lat2": 40.4719, "lon2": -3.5626, "pais": "Spain", "class": "Economy Class (Baseline)", "market": 3.15},
        {"route": "Toledo to MAD", "lat1": 39.8628, "lon1": -4.0273, "lat2": 40.4719, "lon2": -3.5626, "pais": "Spain", "class": "Economy Class (Baseline)", "market": 22.00},
        {"route": "Reading to LHR", "lat1": 51.4543, "lon1": -0.9781, "lat2": 51.4700, "lon2": -0.4543, "pais": "United Kingdom", "class": "Economy Class (Baseline)", "market": 39.00},
        {"route": "Versailles to CDG", "lat1": 48.8014, "lon1": 2.1301, "lat2": 49.0097, "lon2": 2.5479, "pais": "France", "class": "Economy Class (Baseline)", "market": 18.50},
        {"route": "Newark (City) to JFK", "lat1": 40.7357, "lon1": -74.1724, "lat2": 40.6413, "lon2": -73.7781, "pais": "United States", "class": "Business Class", "market": 125.00},
        {"route": "Irvine to LAX", "lat1": 33.6846, "lon1": -117.8265, "lat2": 33.9416, "lon2": -118.4085, "pais": "United States", "class": "Business Class", "market": 81.00},
        {"route": "Sharjah to DXB", "lat1": 25.3463, "lon1": 55.4209, "lat2": 25.2532, "lon2": 55.3657, "pais": "United Arab Emirates", "class": "Economy Class (Baseline)", "market": 32.00},
        {"route": "Abu Dhabi (City) to DXB", "lat1": 24.4539, "lon1": 54.3773, "lat2": 25.2532, "lon2": 55.3657, "pais": "United Arab Emirates", "class": "First Class (Premium)", "market": 137.00},
        {"route": "Yokohama to HND", "lat1": 35.4437, "lon1": 139.6380, "lat2": 35.5494, "lon2": 139.7798, "pais": "Japan", "class": "Economy Class (Baseline)", "market": 2.14},
        {"route": "Johor Bahru to SIN", "lat1": 1.4927, "lon1": 103.7414, "lat2": 1.3644, "lon2": 103.9915, "pais": "Singapore", "class": "Economy Class (Baseline)", "market": 11.00},
        {"route": "Gurgaon to DEL", "lat1": 28.4595, "lon1": 77.0266, "lat2": 28.5562, "lon2": 77.1000, "pais": "India", "class": "Economy Class (Baseline)", "market": 1.50},
        {"route": "Campinas to GRU", "lat1": -22.9099, "lon1": -47.0626, "lat2": -23.4356, "lon2": -46.4731, "pais": "Brazil", "class": "Economy Class (Baseline)", "market": 11.00},
        {"route": "Pretoria to JNB", "lat1": -25.7479, "lon1": 28.2293, "lat2": -26.1392, "lon2": 28.2460, "pais": "South Africa", "class": "First Class (Premium)", "market": 53.00},
        {"route": "Chicago to ORD VIP", "lat1": 41.9058, "lon1": -87.6253, "lat2": 41.9742, "lon2": -87.9073, "pais": "United States", "class": "First Class (Premium)", "market": 140.00},
        {"route": "Beverly Hills to LAX VIP", "lat1": 34.0736, "lon1": -118.4004, "lat2": 33.9416, "lon2": -118.4085, "pais": "United States", "class": "First Class (Premium)", "market": 165.00},
        {"route": "Chicago Loop to ORD Taxi", "lat1": 41.8781, "lon1": -87.6298, "lat2": 41.9742, "lon2": -87.9073, "pais": "United States", "class": "Business Class", "market": 55.00},
        {"route": "Chicago Loop to ORD", "lat1": 41.8781, "lon1": -87.6298, "lat2": 41.9742, "lon2": -87.9073, "pais": "United States", "class": "Economy Class (Baseline)", "market": 5.00},
        {"route": "Barcelona City to BCN", "lat1": 41.3851, "lon1": 2.1734, "lat2": 41.2971, "lon2": 2.0785, "pais": "Spain", "class": "First Class (Premium)", "market": 110.00},
        {"route": "Munich City to MUC VIP", "lat1": 48.1351, "lon1": 11.5820, "lat2": 48.3538, "lon2": 11.7861, "pais": "Germany", "class": "First Class (Premium)", "market": 145.00},
        {"route": "Milan Center to MXP VIP", "lat1": 45.4642, "lon1": 9.1900, "lat2": 45.6301, "lon2": 8.7255, "pais": "Italy", "class": "First Class (Premium)", "market": 125.00},
        {"route": "Vienna City to VIE VIP", "lat1": 48.2082, "lon1": 16.3738, "lat2": 48.1103, "lon2": 16.5697, "pais": "Austria", "class": "First Class (Premium)", "market": 95.00},
        {"route": "Vienna Center to VIE", "lat1": 48.2082, "lon1": 16.3738, "lat2": 48.1103, "lon2": 16.5697, "pais": "Austria", "class": "Economy Class (Baseline)", "market": 16.30},
        {"route": "Lisbon Center to LIS", "lat1": 38.7223, "lon1": -9.1393, "lat2": 38.7742, "lon2": -9.1342, "pais": "Portugal", "class": "Economy Class (Baseline)", "market": 1.85},
        {"route": "Tokyo Center to NRT", "lat1": 35.6762, "lon1": 139.6503, "lat2": 35.7720, "lon2": 140.3929, "pais": "Japan", "class": "Economy Class (Baseline)", "market": 18.50},
        {"route": "Hong Kong Central to HKG", "lat1": 22.2847, "lon1": 114.1585, "lat2": 22.3080, "lon2": 113.9185, "pais": "Hong Kong", "class": "Economy Class (Baseline)", "market": 14.80},
        {"route": "Bangkok Center to BKK", "lat1": 13.7563, "lon1": 100.5018, "lat2": 13.6900, "lon2": 100.7501, "pais": "Thailand", "class": "Economy Class (Baseline)", "market": 1.35},
        {"route": "Mumbai (Bandra) to BOM", "lat1": 19.0596, "lon1": 72.8295, "lat2": 19.0896, "lon2": 72.8656, "pais": "India", "class": "Business Class", "market": 10.00},
        {"route": "Mexico City Center to MEX", "lat1": 19.4326, "lon1": -99.1332, "lat2": 19.4361, "lon2": -99.0719, "pais": "Mexico", "class": "Economy Class (Baseline)", "market": 0.30}
    ]

    results = []
    market_prices = []
    model_prices = []

    for r in routes:
        d = calcular_distancia(r['lat1'], r['lon1'], r['lat2'], r['lon2'])
        model_cost, time_est = simular_terrestre(d, r['pais'], r['class'], eco_index_dict)
        
        err_rel = ((model_cost - r['market']) / r['market']) * 100
        
        results.append({
            "Route": r['route'],
            "Mode": r['class'].split()[0],
            "Dist (km)": round(d, 1),
            "Time (min)": time_est,
            "Model ($)": model_cost,
            "Market ($)": r['market'],
            "Error (%)": round(err_rel, 1)
        })
        
        market_prices.append(r['market'])
        model_prices.append(model_cost)

    df = pd.DataFrame(results)
    print("\n" + "="*80)
    print(f"{'MULTI-MODAL LOGISTICS VALIDATION RESULTS':^80}")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80 + "\n")

    market_array = np.array(market_prices)
    model_array = np.array(model_prices)

    slope, intercept, r_value, p_value, std_err = stats.linregress(market_array, model_array)
    r_squared = r_value ** 2

    plt.figure(figsize=(8, 6))
    plt.scatter(market_array, model_array, color='blue', alpha=0.7, edgecolor='black', label='Validation Routes')
    max_val = max(np.max(market_array), np.max(model_array)) + 50
    plt.plot([0, max_val], [0, max_val], color='black', linestyle='--', linewidth=1.5, label='Ideal Parity (y = x)')
    trendline_x = np.linspace(0, max_val, 100)
    trendline_y = slope * trendline_x + intercept
    plt.plot(trendline_x, trendline_y, color='red', linestyle='-', linewidth=1.5, 
             label=f'Linear Fit ($R^2 = {r_squared:.2f}$)')

    plt.title('Multi-Modal Ground & Air Transport Model vs. Real Market Fares', fontsize=12)
    plt.xlabel('Real Market Fare (USD)', fontsize=11)
    plt.ylabel('Model Predicted Fare (USD)', fontsize=11)
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='upper left', fontsize=10)

    plot_output_path = os.path.join(IMAGES_DIR, 'ground_validation_plot.png')
    plt.tight_layout()
    plt.savefig(plot_output_path, dpi=300)
    print(f"Validation plot saved to: {plot_output_path}")
    print(f"Calculated R^2: {r_squared:.3f}")
