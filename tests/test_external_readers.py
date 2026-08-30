import pytest
import numpy as np
import pandas as pd
import io
import zipfile

from src.disturbances.pv import generate_pv_profile, RealUKPowerNetworksPVReader
from src.disturbances.ev import generate_ev_profile, RealLowCarbonLondonEVReader

def create_mock_pv_zip():
    # Create a nested zip structure mimicking the real PV archive
    buf_inner = io.BytesIO()
    with zipfile.ZipFile(buf_inner, 'w') as z_inner:
        csv_content = "SerialNo,Substation,datetime,P_GEN\n1,TestSub,2013-10-01 12:00:00,1.5\n1,TestSub,2013-10-01 12:01:00,2.0\n"
        z_inner.writestr("EXPORT OneMinData - Customer Endpoints.csv", csv_content)
        
    buf_outer = io.BytesIO()
    with zipfile.ZipFile(buf_outer, 'w') as z_outer:
        z_outer.writestr("PV Data - csv files only.zip", buf_inner.getvalue())
        
    return buf_outer

def create_mock_ev_zip():
    # Create a nested zip structure mimicking the real EV archive
    buf_inner = io.BytesIO()
    with zipfile.ZipFile(buf_inner, 'w') as z_inner:
        csv_content = "SerialNo,ReadingDate,Active Power Total (Watts)\n123,01/01/2013 12:00:00,0.0\n123,01/01/2013 12:10:00,3.3\n123,01/01/2013 12:20:00,3.3\n"
        z_inner.writestr("test_trace.csv", csv_content)
        
    buf_outer = io.BytesIO()
    with zipfile.ZipFile(buf_outer, 'w') as z_outer:
        z_outer.writestr("EV Residential trials.zip", buf_inner.getvalue())
        
    return buf_outer

def test_pv_safety_guard():
    # Should raise ValueError if source_type isn't specified
    with pytest.raises(ValueError):
        generate_pv_profile(100, source_type="invalid_type")

def test_ev_safety_guard():
    with pytest.raises(ValueError):
        generate_ev_profile(100, source_type="invalid_type")

def test_real_pv_parsing(monkeypatch):
    mock_zip_buf = create_mock_pv_zip()
    
    # Mock the zipfile.ZipFile to read from our memory buffer
    original_zipfile = zipfile.ZipFile
    def mock_zip(*args, **kwargs):
        if 'PV_Data.zip' in args[0]:
            return original_zipfile(io.BytesIO(mock_zip_buf.getvalue()), 'r')
        return original_zipfile(*args, **kwargs)
        
    monkeypatch.setattr(zipfile, "ZipFile", mock_zip)
    
    reader = RealUKPowerNetworksPVReader()
    df = reader.load_data()
    
    assert len(df) == 2
    assert "P_GEN" in df.columns
    assert reader.get_metadata()["source_type"] == "real_uk_power_networks_pv"
    assert reader.get_metadata()["source_unit"] == "kW"

def test_real_ev_parsing(monkeypatch):
    mock_zip_buf = create_mock_ev_zip()
    
    original_zipfile = zipfile.ZipFile
    def mock_zip(*args, **kwargs):
        if 'EV_Load_Profiles.zip' in args[0]:
            return original_zipfile(io.BytesIO(mock_zip_buf.getvalue()), 'r')
        return original_zipfile(*args, **kwargs)
        
    monkeypatch.setattr(zipfile, "ZipFile", mock_zip)
    
    reader = RealLowCarbonLondonEVReader()
    df = reader.load_data()
    
    assert len(df) == 3
    assert "P_EV" in df.columns
    assert reader.get_metadata()["source_type"] == "real_low_carbon_london_ev"
    # 3.3 kW -> 3300.0 Watts
    assert np.isclose(df['P_EV'].iloc[1], 3300.0)

def test_pv_interpolation(monkeypatch):
    mock_zip_buf = create_mock_pv_zip()
    original_zipfile = zipfile.ZipFile
    def mock_zip(*args, **kwargs):
        if 'PV_Data.zip' in args[0]:
            return original_zipfile(io.BytesIO(mock_zip_buf.getvalue()), 'r')
        return original_zipfile(*args, **kwargs)
    monkeypatch.setattr(zipfile, "ZipFile", mock_zip)
    
    # Interpolate 1-minute to 6-second
    target_ts = pd.date_range("2013-10-01 12:00:00", periods=11, freq='6s')
    
    reader = RealUKPowerNetworksPVReader()
    # The actual random extraction will just slice something. 
    # To test exactly, we can monkeypatch randint to return 0.
    import numpy as np
    monkeypatch.setattr(np.random, "randint", lambda *args, **kwargs: 0)
    
    prof = reader.extract_profile(target_ts, rho=1.0)
    
    # Values should interpolate from 1.5 kW (1500 W) to 2.0 kW (2000 W)
    # over 60 seconds (10 intervals of 6s). So +50W per interval.
    assert len(prof) == 11
    assert np.isclose(prof[0], 1500.0)
    assert np.isclose(prof[10], 2000.0)

def test_ev_forward_fill(monkeypatch):
    mock_zip_buf = create_mock_ev_zip()
    original_zipfile = zipfile.ZipFile
    def mock_zip(*args, **kwargs):
        if 'EV_Load_Profiles.zip' in args[0]:
            return original_zipfile(io.BytesIO(mock_zip_buf.getvalue()), 'r')
        return original_zipfile(*args, **kwargs)
    monkeypatch.setattr(zipfile, "ZipFile", mock_zip)
    
    # 01/01/2013 12:10:00 is 3.3
    # 01/01/2013 12:20:00 is 3.3
    # We test a 6-second array inside 12:10 to 12:11
    target_ts = pd.date_range("2013-01-01 12:10:00", periods=11, freq='6s')
    
    reader = RealLowCarbonLondonEVReader()
    monkeypatch.setattr(np.random, "randint", lambda *args, **kwargs: 0)
    
    prof = reader.extract_profile(target_ts, ev_level=3300.0)
    
    # Should be constant 3300.0 (zero-order hold)
    assert len(prof) == 11
    assert np.allclose(prof, 3300.0)
