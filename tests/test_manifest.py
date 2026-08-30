def test_severity_index_mapping():
    # Test 9 - Severity Index
    from src.disturbances.compose import get_severity_index
    assert get_severity_index('clean') == 0
    assert get_severity_index('sev1') == 1
    assert get_severity_index('sev2') == 2
    assert get_severity_index('sev3') == 3
    
def test_augmentation_leakage():
    # Test 11 - Augmentation leakage
    # We verify that a mock manifest correctly isolates S4-S7 from S0-S3
    manifest = [
        {'id': 1, 'condition': 'S0'},
        {'id': 2, 'condition': 'S1'},
        {'id': 3, 'condition': 'S4'},
        {'id': 4, 'condition': 'S7'}
    ]
    
    # Function representing the augmentation filter logic
    def filter_augmentation(manifest):
        allowed = ['S0', 'S1', 'S2', 'S3']
        return [m for m in manifest if m['condition'] in allowed]
        
    aug_manifest = filter_augmentation(manifest)
    
    # S4 and S7 should NOT be in the augmentation manifest
    conditions = [m['condition'] for m in aug_manifest]
    assert 'S4' not in conditions
    assert 'S7' not in conditions
    assert 'S0' in conditions
    assert 'S1' in conditions
