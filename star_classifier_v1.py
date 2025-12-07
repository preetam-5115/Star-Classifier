import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# --- Configuration ---
SOLAR_TEMP = 5800
STAR_MAP = {0: 'Red Dwarf', 1: 'Sun-like', 2: 'Supergiant'}
COLORS = {0: 'red', 1: 'gold', 2: 'blue'}

# Fallback data in case CSV is missing
BACKUP_DATA = {
    'Temperature_K': [3000, 2900, 3100, 2800, 3200, 5800, 5700, 5900, 5600, 6000, 30000, 32000, 28000, 31000, 2000],
    'Luminosity_L':  [0.01, 0.015, 0.02, 0.012, 0.03, 1.0, 0.95, 1.1, 0.9, 1.2, 10000, 12000, 9000, 11000, 10000],
    'Radius_R':      [0.2, 0.19, 0.21, 0.18, 0.25, 1.0, 0.98, 1.05, 0.95, 1.1, 15.0, 16.0, 14.5, 15.5, 15.0],
    'Star_Type':     [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
}

def get_star_data(filename='stars.csv'):
    """Loads star data from CSV or falls back to hardcoded dictionary."""
    try:
        return pd.read_csv(filename)
    except FileNotFoundError:
        print(f"{filename} not found. Loading backup data.")
        return pd.DataFrame(BACKUP_DATA)

def validate_physics(temp, lum, radius):
    """
    Checks if a star complies with Stefan-Boltzmann Law (L ~ R^2 * T^4).
    Returns False if the luminosity deviates significantly (>50x) from expected.
    """
    expected_lum = (radius**2) * ((temp / SOLAR_TEMP)**4)
    
    if expected_lum == 0: 
        return False

    ratio = lum / expected_lum
    
    # Allow for some observational error, but flag extreme outliers
    if ratio > 50 or ratio < 0.02:
        return False
    return True

def train_model(df):
    """Trains and returns a Decision Tree Classifier."""
    X = df[['Temperature_K', 'Luminosity_L', 'Radius_R']]
    y = df['Star_Type']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = DecisionTreeClassifier()
    clf.fit(X_train, y_train)
    return clf

def plot_hr_diagram(df):
    """Generates the Hertzsprung-Russell diagram with physics validation."""
    plt.figure(figsize=(10, 6))
    
    # Plot stars from dataframe
    for _, row in df.iterrows():
        # Physics Check
        is_valid = validate_physics(row['Temperature_K'], row['Luminosity_L'], row['Radius_R'])
        
        if is_valid:
            label = STAR_MAP.get(row['Star_Type'], 'Unknown')
            color = COLORS.get(row['Star_Type'], 'gray')
            marker = 'o'
            size = 100
        else:
            label = 'Physics Anomaly'
            color = 'black'
            marker = 'x'
            size = 200

        # Avoid duplicate labels in legend
        if label in plt.gca().get_legend_handles_labels()[1]:
            label = ""

        plt.scatter(row['Temperature_K'], row['Luminosity_L'], 
                   color=color, s=size, marker=marker, label=label)

    # Manual test point for visualization
    plt.scatter(1000, 10000, color='black', marker='x', s=200)

    # Formatting
    plt.yscale('log')
    plt.gca().invert_xaxis()
    plt.xlabel('Temperature (K)')
    plt.ylabel('Luminosity (Solar Units)')
    plt.title('H-R Diagram: AI vs. Physics')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    # 1. Load Data
    df = get_star_data()
    
    # 2. Train Model
    model = train_model(df)
    
    # 3. Quick Prediction Test
    test_star = [1000, 10000, 20] # The "Frankenstein" star
    pred = model.predict([test_star])[0]
    valid = validate_physics(*test_star)
    
    print(f"--- System Ready ---")
    print(f"Test Star (1000K, 10000L): AI predicts '{STAR_MAP[pred]}'")
    print(f"Physics Validation: {'PASSED' if valid else 'FAILED (Anomaly detected)'}")
    
    # 4. Visualize
    plot_hr_diagram(df)