
# VISUALIZATION PARAMETERS CONFIGURATION

VIS_PARAMS = {
   
    # AOI / Boundaries
    "roi": {"color": "red", "fillColor": "00000000", "width": 2},
    "gaul": {"color": "orange", "fillColor": "00000000", "width": 2},

   
    # Thematic Layers
    "precp": {
        "min": 100, 
        "max": 300, 
        "palette": ["#c7e9f1", "#89bedc", "#4a90c2", "#1f78b4", "#253494"]
    },
    "dem": {
        "min": 0, 
        "max": 500, 
        "palette": ["red", "orange", "yellow", "lightgreen", "green"]
    },
    


    # Sentinel-2
    
    "s2_rgb": {"min": 0.0, "max": 0.3, "bands": ["B4", "B3", "B2"], "gamma": 0.9},
    "s2_fcc": {"min": 0.0, "max": 0.3, "bands": ["B8", "B4", "B3"], "gamma": 0.9},

    


}

