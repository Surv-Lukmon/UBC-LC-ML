"""
authenticate.py
Encapsulates Earth Engine authentication and initialization.

Note:
    This module should be imported and called at the start of any script or 
    notebook interacting with Earth Engine.
"""

import ee
import geemap

def initialize_ee(project_name: str = ""):
    """
    Initialise Earth Engine with the given project name.
    Triggers authentication if necessary.

    Args:
        project_name (str): The Google Cloud project ID to use for Earth Engine.
    """
    try:
        ee.Initialize(project=project_name)
        print(f"Earth Engine initialized successfully with project: {project_name}")
    except Exception as e:
        print(f"Failed to initialize. Triggering authentication... ({str(e)})")
        ee.Authenticate()
        ee.Initialize(project=project_name)
        print(f"Earth Engine authenticated and initialized with project: {project_name}")
    
    # Ensure compatibility between newer earthengine-api and geemap
    if not hasattr(ee.data, "_credentials") or ee.data._credentials is None:
        ee.data._credentials = getattr(ee.data._get_state(), "credentials", None) or True

    # Initialize geemap
    try:
        geemap.ee_initialize()
    except Exception:
        pass

